"""把 `law` 表达式编译成定长字节码（2026-11-30）。

`scripts/ast_sandbox.py` 给她一条"改自己的更新律"的通道：表达式文本 → 白名单 AST →
逐 step 求值的闭包。那是 **CPU/Python 侧**的路。本模块把同一条表达式编译成
**定长字节码**，目标是交给 GPU 常驻内核执行，把 `law_expr` 从纪元步进里摘出去。

三件事按顺序发生，前一件不绿就不做下一件：

1. **编译**（本文件）：AST → RPN 字节码，做**静态类型检查**；凡内核表达不了的构造一律抛
   `UnsupportedError` —— 上层据此**回落 CPU**，不是猜、不是近似；
2. **主机对拍**（`scripts/law_parity.py`）：同一批输入下，字节码求值 vs
   `ast_sandbox.compile_expr` 的求值，要求逐位相同；
3. **进内核**（`research/sel/gpu/life_step.cu`）：字节码作为内核参数，定长小栈解释执行。

语言的真实边界（读 `ast_sandbox.py` 与 `m6_pools.py:990` 得到，不是猜的）：

- **atom 七个**：`v / cur / drive / z / t / theta / dt`。其中 `v`（更新后的膜电位）、
  `cur`（输入电流）、`z`（这一步的输入脉冲）是**逐神经元张量**；`drive` 就是 `cur` 的别名；
  `t` 是**逐步标量**；`theta = 0.5`、`dt = 1.0` 是**常数**（见 `ATOM_CONST`）；
- **函数九个**：`tanh abs relu sigmoid exp sign clip min max`；
- **运算**：`+ - * / ** %`、一元 `+ -`、比较六个、`and/or`、三元 `a if c else b`。

三条必须记住的语义陷阱（不是我们的选择，是 torch 的）：

1. **常量折叠必须在 float64 里做**。`v * (0.1*0.2)` 里 Python 先算 `0.1*0.2`（f64），
   再把结果转 f32 去乘；若我们把 `0.1`、`0.2` 各自转 f32 再乘，末位会差 1 ulp。
   所以**整棵纯常量子树**先按 Python 的 f64 算完，再一次性转 f32 进常量池；
2. **bool 与 bool 的四则运算在 torch 里是逻辑运算**（`True + True -> True`）。
   本模块因此做静态类型：比较结果只在布尔上下文（`and/or`、三元条件、表达式根）里放行；
   根上的 bool 收尾时按 `0/1` 转 f32（这正是参考侧 `nv + _le` 的行为）。越界的写法 → `UnsupportedError`；
3. **`if` 的条件必须是 Python 标量**。`_build` 的 IfExp 是 `yes if cond else no`，
   而 `cond` 是多元素 bool 张量时 torch 直接抛 "Boolean value of Tensor ... is ambiguous"。
   ⇒ **张量条件的三元在参考侧每一步都抛异常**（被 `except` 吃掉、`nv` 不变）。
   本模块因此只接受"标量条件"的三元，其余 `UnsupportedError` —— 回落 CPU 后行为一致。
"""

from __future__ import annotations

import ast
import math
import struct

from scripts.ast_sandbox import VARS_DEFAULT, compile_expr

# ── atom 表（下标即内核里的 atom id，**不许改顺序**） ─────────────────────────
ATOMS = ("v", "cur", "drive", "z", "t", "theta", "dt")
ATOM_ID = {k: i for i, k in enumerate(ATOMS)}

#: 逐神经元张量的 atom（其余是标量）
ATOM_TENSOR = frozenset(("v", "cur", "drive", "z"))

#: 参考侧**写死**的标量 atom 值。必须与 `scripts/m6_pools.py` 的 `run_spont`
#: 两个 `law_expr({...})` 调用点逐字一致；改那边就要改这里。
ATOM_CONST = {"theta": 0.5, "dt": 1.0}

# ── 函数表（下标即内核里的 func id，**不许改顺序**） ─────────────────────────
FUNCS = ("tanh", "abs", "relu", "sigmoid", "exp", "sign", "clip", "min", "max")
FUNC_ID = {k: i for i, k in enumerate(FUNCS)}
ARITY = {
    "tanh": 1,
    "abs": 1,
    "relu": 1,
    "sigmoid": 1,
    "exp": 1,
    "sign": 1,
    "clip": 3,
    "min": 2,
    "max": 2,
}

# ── 指令集（op 放低 8 位，arg 放高位；arg 必须 < 2**24） ─────────────────────
OP_PUSH_C = 0  # arg = 常量池下标
OP_PUSH_A = 1  # arg = atom id
OP_ADD = 2
OP_SUB = 3
OP_MUL = 4
OP_DIV = 5
OP_POW = 6
OP_MOD = 7
OP_NEG = 8
OP_EQ = 9
OP_NE = 10
OP_LT = 11
OP_LE = 12
OP_GT = 13
OP_GE = 14
OP_AND = 15
OP_OR = 16
OP_SEL = 17  # 栈序：cond, yes, no → yes if cond else no
OP_CALL = 18  # arg = (func_id << 8) | nargs
OP_B2F = 19  # bool → 0.0 / 1.0
OP_HALT = 20
OP_JZ = 21  # arg = 目标 pc（绝对）；弹出条件，假则跳。三元要**惰性**求值，所以用跳转
OP_JMP = 22  # arg = 目标 pc（绝对）
OP_PUSH_S = 23  # arg = 标量槽下标（纯标量子树，主机按 Python 语义先算好）
OP_POW_K = 24  # arg = 常量池下标（**常量指数**，要走 torch 的专用快路）

OP_NAME = {
    OP_PUSH_C: "PUSH_C",
    OP_PUSH_A: "PUSH_A",
    OP_ADD: "ADD",
    OP_SUB: "SUB",
    OP_MUL: "MUL",
    OP_DIV: "DIV",
    OP_POW: "POW",
    OP_MOD: "MOD",
    OP_NEG: "NEG",
    OP_EQ: "EQ",
    OP_NE: "NE",
    OP_LT: "LT",
    OP_LE: "LE",
    OP_GT: "GT",
    OP_GE: "GE",
    OP_AND: "AND",
    OP_OR: "OR",
    OP_SEL: "SEL",
    OP_CALL: "CALL",
    OP_B2F: "B2F",
    OP_HALT: "HALT",
    OP_JZ: "JZ",
    OP_JMP: "JMP",
    OP_PUSH_S: "PUSH_S",
    OP_POW_K: "POW_K",
}

#: 内核 v1 能逐位复现的指令。`POW`/`MOD` 先不开：torch 对 `x**2` 有专用快路
#: （直接 x*x），CUDA 的 `powf` 也不是正确舍入的，两者要分别对拍过才能放行。
KERNEL_OPS = frozenset(
    (
        OP_PUSH_C,
        OP_PUSH_A,
        OP_ADD,
        OP_SUB,
        OP_MUL,
        OP_DIV,
        OP_NEG,
        OP_EQ,
        OP_NE,
        OP_LT,
        OP_LE,
        OP_GT,
        OP_GE,
        OP_AND,
        OP_OR,
        OP_SEL,
        OP_CALL,
        OP_B2F,
        OP_HALT,
        OP_JZ,
        OP_JMP,
        OP_PUSH_S,
        OP_POW,
        OP_POW_K,
        OP_MOD,
    )
)

#: 内核小栈的深度上限（超了就不许进内核）
MAX_STACK = 16

#: 栈上静态类型
_T_S = "S"  # Python 标量（float）
_T_T = "T"  # float32 张量
_T_B = "B"  # bool 张量
_T_P = "P"  # Python bool


class UnsupportedError(ValueError):
    """表达式合法，但内核这条路还表达不了 —— 上层应当**回落 CPU**。"""


def _f32(x: float) -> float:
    """把 Python float 舍入到 float32（溢出给 ±inf，与 torch 转 f32 一致）。"""
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.inf if x > 0 else -math.inf


def _f32_bits(x: float) -> int:
    """float32 位型（内核常量池直接吃这个）。"""
    try:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        return 0x7F800000 if x > 0 else 0xFF800000


def _const_of(node) -> float | None:
    """纯常量子树 → 按 **Python（float64）** 算出的值；否则 None。

    这是陷阱①的落点：只有整棵子树都是常量才折叠，且折叠在 f64 里做，
    最后转 f32 进池。混了 atom 的表达式一律不折，逐 op 走 f32。
    """
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        return float(v)
    if isinstance(node, ast.Name):
        return ATOM_CONST.get(node.id)
    if isinstance(node, ast.UnaryOp):
        x = _const_of(node.operand)
        if x is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return x
        if isinstance(node.op, ast.USub):
            return -x
        return None
    if isinstance(node, ast.BinOp):
        a = _const_of(node.left)
        b = _const_of(node.right)
        if a is None or b is None:
            return None
        try:
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
            if isinstance(node.op, ast.Pow):
                r = a**b
                return float(r) if not isinstance(r, complex) else None
            if isinstance(node.op, ast.Mod):
                return a % b
        except (ZeroDivisionError, OverflowError, ValueError):
            return None
        return None
    return None


_CMP_PY = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
}


def _const_bool_of(node) -> bool | None:
    """**常量布尔**子树 → Python bool；含运行时量的返回 None。

    比较在 f64 里做，与参考侧一致（`theta > dt` 是 Python 的 0.5 > 1.0）。
    """
    if isinstance(node, ast.Compare):
        lefts = [node.left, *list(node.comparators[:-1])]
        lv = [_const_of(x) for x in lefts]
        rv = [_const_of(x) for x in node.comparators]
        if any(v is None for v in lv + rv):
            return None
        ok = True
        for op, a, b in zip(node.ops, lv, rv, strict=True):
            f = _CMP_PY.get(type(op))
            if f is None:
                return None
            ok = ok and bool(f(a, b))
        return ok
    if isinstance(node, ast.BoolOp):
        vals = [_const_bool_of(v) for v in node.values]
        if any(v is None for v in vals):
            return None
        return all(vals) if isinstance(node.op, ast.And) else any(vals)
    v = _const_of(node)
    return None if v is None else bool(v)


class _FoldIf(ast.NodeTransformer):
    """把**常量条件**的三元就地换成被选中的那一支。

    参考侧 `yes(env) if cond(env) else no(env)` 遇到 Python 标量条件时只算一支；
    不折叠的话，未选中的张量支会让整棵树被静态判成"含张量"，于是常量部分
    落不进 f64 的折叠里。
    """

    def visit_IfExp(self, node):
        self.generic_visit(node)
        c = _const_bool_of(node.test)
        if c is None:
            return node
        return node.body if c else node.orelse


def _has_tensor(node) -> bool:
    """子树里有没有逐神经元的量。没有 ⇒ 它是**每步标量**（只由 `t` 与常数决定）。"""
    if isinstance(node, ast.Name):
        return node.id in ATOM_TENSOR
    return any(_has_tensor(c) for c in ast.iter_child_nodes(node))


def _is_leaf(node) -> bool:
    return isinstance(node, (ast.Name, ast.Constant))


def _scalar_kind(node) -> str:
    """纯标量子树的静态类型：`P`（Python bool）还是 `S`（Python float）。"""
    if isinstance(node, (ast.Compare, ast.BoolOp)):
        return _T_P
    if isinstance(node, ast.IfExp):
        return _scalar_kind(node.body)
    return _T_S


_BINOP = {
    ast.Add: OP_ADD,
    ast.Sub: OP_SUB,
    ast.Mult: OP_MUL,
    ast.Div: OP_DIV,
    ast.Pow: OP_POW,
    ast.Mod: OP_MOD,
}
_CMPOP = {
    ast.Eq: OP_EQ,
    ast.NotEq: OP_NE,
    ast.Lt: OP_LT,
    ast.LtE: OP_LE,
    ast.Gt: OP_GT,
    ast.GtE: OP_GE,
}


class _Emitter:
    """AST → RPN。同时维护静态类型与栈深。"""

    def __init__(self) -> None:
        self.code: list[int] = []
        self.consts: list[float] = []
        self._cmap: dict[float, int] = {}
        self.scalar_srcs: list[str] = []
        self.scalar_kinds: list[str] = []
        self._smap: dict[str, int] = {}
        self.depth = 0
        self.max_depth = 0

    # -- 栈 ---------------------------------------------------------------
    def _ins(self, op: int, arg: int = 0) -> None:
        if arg < 0 or arg >= (1 << 24):
            raise UnsupportedError(f"操作数超出 24 位：{arg}")
        self.code.append(int(op) | (int(arg) << 8))

    def _push(self) -> None:
        self.depth += 1
        self.max_depth = max(self.max_depth, self.depth)

    def _pop(self, n: int = 1) -> None:
        self.depth -= n
        if self.depth < 0:  # pragma: no cover - 发射器自身 bug
            raise AssertionError("栈下溢：发射器算错了")

    def _patch(self, pc: int, target: int) -> None:
        """回填跳转目标（绝对 pc）。"""
        op = self.code[pc] & 0xFF
        if target >= (1 << 24):
            raise UnsupportedError(f"跳转目标超出 24 位：{target}")
        self.code[pc] = op | (target << 8)

    # -- 常量池 -----------------------------------------------------------
    def _intern(self, x: float) -> int:
        v = _f32(x)
        i = self._cmap.get(v)
        if i is None:
            i = len(self.consts)
            self.consts.append(v)
            self._cmap[v] = i
        return i

    def _const(self, x: float) -> str:
        self._ins(OP_PUSH_C, self._intern(x))
        self._push()
        return _T_S

    # -- 标量槽 -----------------------------------------------------------
    def _scalar(self, n) -> str:
        """纯标量子树 → 主机侧槽位。

        参考侧对只含 `t`/`theta`/`dt`/常数的子树做的是 **Python float64** 运算
        （`t / -0.4142` 是 f64 除法），而我们若先把常量压成 f32 再算，末位会差 1 ulp。
        这类子树**只依赖步号 `t`**，所以整棵交给主机按 Python 语义算，把结果
        （遇到张量时本来也要转 f32）作为一个槽送进字节码 —— 逐位就是对的。
        """
        kind = _scalar_kind(n)
        src = ast.unparse(n)
        i = self._smap.get(src)
        if i is None:
            i = len(self.scalar_srcs)
            self.scalar_srcs.append(src)
            self.scalar_kinds.append(kind)
            self._smap[src] = i
        self._ins(OP_PUSH_S, i)
        self._push()
        return _T_P if kind == _T_P else _T_S

    # -- 主递归 -----------------------------------------------------------
    def node(self, n) -> str:
        c = _const_of(n)
        if c is not None:
            return self._const(c)
        if not _has_tensor(n) and not _is_leaf(n):
            return self._scalar(n)

        if isinstance(n, ast.Name):
            if n.id not in ATOM_ID:
                raise UnsupportedError(f"不是 atom：{n.id}")
            self._ins(OP_PUSH_A, ATOM_ID[n.id])
            self._push()
            return _T_T if n.id in ATOM_TENSOR else _T_S

        if isinstance(n, ast.BinOp):
            if type(n.op) not in _BINOP:
                raise UnsupportedError(f"不支持的二元运算：{type(n.op).__name__}")
            # **常量指数**：torch 走 `pow_tensor_scalar` 的专用快路（`x**2` 就是 `x*x`），
            # 核心里必须对上，否则差 1 ulp。指数按 **f32** 比较（torch 先降型）。
            if isinstance(n.op, ast.Pow):
                _e = _const_of(n.right)
                if _e is not None:
                    t1 = self.node(n.left)
                    if t1 in (_T_B, _T_P):
                        raise UnsupportedError("布尔值参与四则运算")
                    self._ins(OP_POW_K, self._intern(_e))
                    return _T_T if t1 == _T_T else _T_S
            t1 = self.node(n.left)
            t2 = self.node(n.right)
            if t1 in (_T_B, _T_P) or t2 in (_T_B, _T_P):
                # torch 里 bool∘bool 是逻辑运算、bool∘标量会变 dtype ⇒ 不碰
                raise UnsupportedError("布尔值参与四则运算")
            self._ins(_BINOP[type(n.op)])
            self._pop(2)
            self._push()
            return _T_T if _T_T in (t1, t2) else _T_S

        if isinstance(n, ast.UnaryOp):
            if isinstance(n.op, ast.UAdd):
                return self.node(n.operand)
            if not isinstance(n.op, ast.USub):
                raise UnsupportedError(f"不支持的一元运算：{type(n.op).__name__}")
            t = self.node(n.operand)
            if t in (_T_B, _T_P):
                raise UnsupportedError("对布尔值取负")
            self._ins(OP_NEG)
            return _T_T if t == _T_T else _T_S

        if isinstance(n, ast.Compare):
            ops = list(n.ops)
            comps = list(n.comparators)
            lefts = [n.left, *comps[:-1]]
            all_scalar = True
            for lf, opn, rt in zip(lefts, ops, comps, strict=True):
                if type(opn) not in _CMPOP:
                    raise UnsupportedError(f"不支持的比较：{type(opn).__name__}")
                t1 = self.node(lf)
                t2 = self.node(rt)
                if _T_B in (t1, t2) and not (t1 == t2 == _T_P):
                    raise UnsupportedError("布尔张量参与比较")
                self._ins(_CMPOP[type(opn)])
                self._pop(2)
                self._push()
                if t1 != _T_S or t2 != _T_S:
                    all_scalar = False
            for _ in range(len(ops) - 1):
                self._ins(OP_AND)
                self._pop(1)
            return _T_P if all_scalar else _T_B

        if isinstance(n, ast.BoolOp):
            vals = list(n.values)
            ts = [self.node(v) for v in vals]
            if any(t not in (_T_B, _T_P) for t in ts):
                raise UnsupportedError("and/or 只接布尔")
            op = OP_AND if isinstance(n.op, ast.And) else OP_OR
            for _ in range(len(vals) - 1):
                self._ins(op)
                self._pop(1)
            return _T_B if _T_B in ts else _T_P

        if isinstance(n, ast.IfExp):
            if _has_tensor(n.body) != _has_tensor(n.orelse):
                # 参考侧会按运行时条件返回 **Python float** 或 **张量**；前者之后
                # 的四则运算是 f64，后者是 f32。内核只有一条 f32 栈，没法在两端之间
                # 随步切换 ⇒ 不放行。
                raise UnsupportedError("三元两支一支是标量、一支是张量（参考侧标量支走 f64）")
            ct = self.node(n.test)
            if ct != _T_P:
                raise UnsupportedError("三元条件必须是标量（张量条件在参考侧每步都抛异常）")
            # 参考侧是 `yes(env) if cond(env) else no(env)` —— **惰性**。
            # 必须用跳转，不能"两边都算再选"：死分支里有 `clip(标量, …)` 这类
            # 参考侧会抛异常的调用，两边都算就会把"参考侧什么都不做"变成"我们算出一个值"。
            self._ins(OP_JZ, 0)
            jz = len(self.code) - 1
            self._pop()  # JZ 吃掉条件
            d0 = self.depth
            ty = self.node(n.body)
            self._ins(OP_JMP, 0)
            jmp = len(self.code) - 1
            self._patch(jz, len(self.code))
            self.depth = d0  # 另一支从同一个深度开始
            tn = self.node(n.orelse)
            self._patch(jmp, len(self.code))
            if ty in (_T_B, _T_P) or tn in (_T_B, _T_P):
                raise UnsupportedError("三元分支必须是数值")
            return _T_T if _T_T in (ty, tn) else _T_S

        if isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Name) or n.func.id not in FUNC_ID:
                raise UnsupportedError("不是白名单函数")
            name = n.func.id
            args = list(n.args)
            if n.keywords or len(args) != ARITY[name]:
                raise UnsupportedError(f"{name} 的参数个数不对")
            if name == "clip":
                lo = _const_of(args[1])
                hi = _const_of(args[2])
                if lo is None or hi is None:
                    raise UnsupportedError("clip 的上下界必须是常量")
                if lo > hi:
                    # 参考侧 torch.clamp 会抛 RuntimeError ⇒ 每步都失败、nv 不变。
                    # 内核里没法"每步抛异常"，所以这里直接不放行。
                    raise UnsupportedError("clip 的下界大于上界（参考侧每步都抛异常）")
            ts = []
            for a in args:
                t = self.node(a)
                if t in (_T_B, _T_P):
                    raise UnsupportedError("函数参数必须是数值")
                ts.append(t)
            if name == "clip" and ts[0] != _T_T:
                # `torch.clamp(0.47, -1.0, 1.0)` 直接 TypeError ⇒ 参考侧这一步失败、nv 不变。
                # 内核里没有异常，所以标量输入不放行（回落 CPU 后行为一致）。
                raise UnsupportedError("clip 的第一个参数必须是张量（标量输入参考侧会抛异常）")
            self._ins(OP_CALL, (FUNC_ID[name] << 8) | len(args))
            self._pop(len(args))
            self._push()
            return _T_T

        raise UnsupportedError(f"不支持的节点：{type(n).__name__}")


def _slot_uses_t(src: str) -> bool:
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError:  # pragma: no cover
        return True
    return any(isinstance(n, ast.Name) and n.id == "t" for n in ast.walk(tree))


class Program:
    """一条编译好的 `law` 表达式。"""

    __slots__ = (
        "_fns",
        "code",
        "consts",
        "max_stack",
        "root_type",
        "scalar_kinds",
        "scalar_srcs",
        "text",
    )

    def __init__(
        self,
        text: str,
        code: list[int],
        consts: list[float],
        max_stack: int,
        root_type: str,
        scalar_srcs: list[str] | None = None,
        scalar_kinds: list[str] | None = None,
    ):
        self.text = text
        self.code = tuple(int(c) for c in code)
        self.consts = tuple(float(c) for c in consts)
        self.max_stack = int(max_stack)
        self.root_type = root_type
        self.scalar_srcs = tuple(scalar_srcs or ())
        self.scalar_kinds = tuple(scalar_kinds or ())
        self._fns = None

    # -- 标量槽 -----------------------------------------------------------
    def slots(self, env: dict) -> tuple:
        """按**参考侧同一条路**（`ast_sandbox.compile_expr`）算出每个槽的值。"""
        if self._fns is None:
            from scripts.ast_sandbox import compile_expr as _ce

            self._fns = tuple(_ce(s) for s in self.scalar_srcs)
        return tuple(f(env) for f in self._fns)

    def scalar_values(self, t: float) -> tuple[float, ...]:
        """给内核用：槽只依赖步号 `t`，所以每步在主机上算一遍即可。"""
        env = {"t": float(t), "theta": ATOM_CONST["theta"], "dt": ATOM_CONST["dt"]}
        out = []
        for v, kind in zip(self.slots(env), self.scalar_kinds, strict=True):
            if kind == _T_P:
                out.append(1.0 if v else 0.0)
            else:
                out.append(float(v))
        return tuple(out)

    # -- 元信息 -----------------------------------------------------------
    def uses_t(self) -> bool:
        """表达式是不是依赖**相位内步号** `t`。

        Rust 内核是分段跑的，`t` 每段从 0 起。不依赖 `t` 的律在相位内**时不变**，
        分段就无关紧要；依赖 `t` 的律要额外传相位内偏移，暂不放行进 Rust。
        """
        if any((c & 0xFF) == OP_PUSH_A and (c >> 8) == ATOM_ID["t"] for c in self.code):
            return True
        return any(_slot_uses_t(src) for src in self.scalar_srcs)

    def rust_ready(self) -> tuple[bool, str]:
        """能不能进 **Rust 内核**（`rust/step_kernel`）。比 `kernel_ready` 多一条：
        不许依赖 `t`（那一层没有相位内偏移）。"""
        ok, why = self.kernel_ready()
        if not ok:
            return False, why
        if self.uses_t():
            return False, "表达式依赖 t（Rust 内核分段跑，t 每段从 0 起）"
        return True, ""

    def ops_used(self) -> list[int]:
        return sorted({c & 0xFF for c in self.code})

    def kernel_ready(self) -> tuple[bool, str]:
        """能不能进内核。返回 (行不行, 原因)。"""
        if self.max_stack > MAX_STACK:
            return False, f"栈深 {self.max_stack} > {MAX_STACK}"
        bad = [op for op in self.ops_used() if op not in KERNEL_OPS]
        if bad:
            names = ", ".join(OP_NAME.get(o, str(o)) for o in bad)
            return False, f"内核还没开这几条指令：{names}"
        if len(self.consts) > 256:
            return False, f"常量池 {len(self.consts)} > 256"
        if len(self.scalar_srcs) > 16:
            return False, f"标量槽 {len(self.scalar_srcs)} > 16"
        if len(self.code) > 512:
            return False, f"字节码 {len(self.code)} 条 > 512"
        return True, ""

    def dis(self) -> str:
        """反汇编（调试用）。"""
        out = []
        for pc, c in enumerate(self.code):
            op = c & 0xFF
            arg = c >> 8
            if op == OP_PUSH_C:
                out.append(f"{pc:3d}  {OP_NAME[op]:7s} {arg:4d}   ; {self.consts[arg]!r}")
            elif op == OP_PUSH_A:
                out.append(f"{pc:3d}  {OP_NAME[op]:7s} {arg:4d}   ; {ATOMS[arg]}")
            elif op == OP_CALL:
                out.append(f"{pc:3d}  {OP_NAME[op]:7s} {arg:4d}   ; {FUNCS[arg >> 8]}/{arg & 0xFF}")
            elif op == OP_PUSH_S:
                out.append(f"{pc:3d}  {OP_NAME[op]:7s} {arg:4d}   ; {self.scalar_srcs[arg]}")
            else:
                out.append(f"{pc:3d}  {OP_NAME.get(op, str(op))}")
        return "\n".join(out)

    # -- 求值（torch 语义，与参考侧逐位可比） -----------------------------
    def eval(self, env: dict):
        st: list = []
        sl = self.slots(env) if self.scalar_srcs else ()
        code = self.code
        pc = 0
        while pc < len(code):
            c = code[pc]
            op = c & 0xFF
            arg = c >> 8
            pc += 1
            if op == OP_PUSH_C:
                st.append(self.consts[arg])
            elif op == OP_PUSH_A:
                st.append(env[ATOMS[arg]])
            elif op == OP_PUSH_S:
                st.append(sl[arg])
            elif op == OP_ADD:
                b = st.pop()
                a = st.pop()
                st.append(a + b)
            elif op == OP_SUB:
                b = st.pop()
                a = st.pop()
                st.append(a - b)
            elif op == OP_MUL:
                b = st.pop()
                a = st.pop()
                st.append(a * b)
            elif op == OP_DIV:
                b = st.pop()
                a = st.pop()
                st.append(a / b)
            elif op == OP_POW:
                b = st.pop()
                a = st.pop()
                st.append(a**b)
            elif op == OP_POW_K:
                st.append(st.pop() ** self.consts[arg])
            elif op == OP_MOD:
                b = st.pop()
                a = st.pop()
                st.append(a % b)
            elif op == OP_NEG:
                st.append(-st.pop())
            elif op == OP_EQ:
                b = st.pop()
                a = st.pop()
                st.append(a == b)
            elif op == OP_NE:
                b = st.pop()
                a = st.pop()
                st.append(a != b)
            elif op == OP_LT:
                b = st.pop()
                a = st.pop()
                st.append(a < b)
            elif op == OP_LE:
                b = st.pop()
                a = st.pop()
                st.append(a <= b)
            elif op == OP_GT:
                b = st.pop()
                a = st.pop()
                st.append(a > b)
            elif op == OP_GE:
                b = st.pop()
                a = st.pop()
                st.append(a >= b)
            elif op == OP_AND:
                b = st.pop()
                a = st.pop()
                st.append(a & b)
            elif op == OP_OR:
                b = st.pop()
                a = st.pop()
                st.append(a | b)
            elif op == OP_SEL:
                no = st.pop()
                yes = st.pop()
                cond = st.pop()
                st.append(yes if cond else no)
            elif op == OP_CALL:
                fid = arg >> 8
                na = arg & 0xFF
                args = st[len(st) - na :] if na else []
                del st[len(st) - na :]
                st.append(_call_torch(FUNCS[fid], args))
            elif op == OP_B2F:
                st.append(_to_f32(st.pop()))
            elif op == OP_JZ:
                if not st.pop():
                    pc = arg
            elif op == OP_JMP:
                pc = arg
            elif op == OP_HALT:
                break
            else:  # pragma: no cover
                raise AssertionError(f"坏指令 {op}")
        return st[-1]

    # -- 求值（numpy f32，预演内核数值） ----------------------------------
    def eval_np(self, env: dict, np=None):
        """用 numpy float32 求值。算术与内核应当**逐位相同**（都是 IEEE f32），
        超越函数允许几个 ulp 的差。这是进 CUDA 之前的第一道数值检查。"""
        if np is None:
            import numpy as np
        st: list = []
        z32 = np.float32(0.0)
        sl = ()
        if self.scalar_srcs:
            raw = self.slots(env)
            sl = tuple(
                (bool(v) if k == _T_P else np.float32(float(v)))
                for v, k in zip(raw, self.scalar_kinds, strict=True)
            )
        code = self.code
        pc = 0
        while pc < len(code):
            c = code[pc]
            op = c & 0xFF
            arg = c >> 8
            pc += 1
            if op == OP_PUSH_C:
                st.append(np.float32(self.consts[arg]))
            elif op == OP_PUSH_A:
                st.append(np.asarray(env[ATOMS[arg]], dtype=np.float32))
            elif op == OP_PUSH_S:
                st.append(sl[arg])
            elif op <= OP_MOD:
                b = st.pop()
                a = st.pop()
                if op == OP_ADD:
                    st.append(a + b)
                elif op == OP_SUB:
                    st.append(a - b)
                elif op == OP_MUL:
                    st.append(a * b)
                elif op == OP_DIV:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        st.append(a / b)
                elif op == OP_POW:
                    st.append(a**b)
                else:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        st.append(a % b)
            elif op == OP_POW_K:
                with np.errstate(divide="ignore", invalid="ignore"):
                    st.append(st.pop() ** np.float32(self.consts[arg]))
            elif op == OP_NEG:
                st.append(-st.pop())
            elif op <= OP_GE:
                b = st.pop()
                a = st.pop()
                if op == OP_EQ:
                    st.append(a == b)
                elif op == OP_NE:
                    st.append(a != b)
                elif op == OP_LT:
                    st.append(a < b)
                elif op == OP_LE:
                    st.append(a <= b)
                elif op == OP_GT:
                    st.append(a > b)
                else:
                    st.append(a >= b)
            elif op == OP_AND:
                b = st.pop()
                a = st.pop()
                st.append(np.logical_and(a, b))
            elif op == OP_OR:
                b = st.pop()
                a = st.pop()
                st.append(np.logical_or(a, b))
            elif op == OP_SEL:
                no = st.pop()
                yes = st.pop()
                cond = st.pop()
                st.append(np.where(cond, yes, no))
            elif op == OP_CALL:
                fid = arg >> 8
                na = arg & 0xFF
                args = st[len(st) - na :] if na else []
                del st[len(st) - na :]
                st.append(_call_np(FUNCS[fid], args, np, z32))
            elif op == OP_B2F:
                x = st.pop()
                st.append(np.asarray(x, dtype=np.float32))
            elif op == OP_JZ:
                if not bool(st.pop()):
                    pc = arg
            elif op == OP_JMP:
                pc = arg
            elif op == OP_HALT:
                break
        return st[-1]


def _to_f32(v):
    """bool 张量 / Python bool → float32（0.0/1.0），其余原样。"""
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    dt = getattr(v, "dtype", None)
    if dt is not None and not getattr(dt, "is_floating_point", True):
        return v.float()
    return v


def _call_torch(name: str, args: list):
    """与 `ast_sandbox.default_funcs()` **逐字同构**的实现。"""
    import torch

    if name == "tanh":
        # **跟着沙箱一起换成共用的多项式**（2026-12-02）：`default_funcs()["tanh"]`
        # 已经指向 `tanhf_poly`，这份"逐字同构"的副本必须同步——否则字节码与参考分叉。
        from scripts.m6_pools import tanhf_poly

        return tanhf_poly(args[0])
    if name == "abs":
        return torch.abs(args[0])
    if name == "relu":
        return torch.relu(args[0])
    if name == "sigmoid":
        return torch.sigmoid(args[0])
    if name == "exp":
        return torch.exp(args[0])
    if name == "sign":
        return torch.sign(args[0])
    if name == "clip":
        return torch.clamp(args[0], args[1], args[2])
    if name == "min":
        return torch.minimum(torch.as_tensor(args[0]), torch.as_tensor(args[1]))
    if name == "max":
        return torch.maximum(torch.as_tensor(args[0]), torch.as_tensor(args[1]))
    raise AssertionError(name)


def _call_np(name: str, args: list, np, z32):
    x = args[0]
    if name == "tanh":
        return np.tanh(x)
    if name == "abs":
        return np.abs(x)
    if name == "relu":
        return np.maximum(x, z32)
    if name == "sigmoid":
        return np.float32(1.0) / (np.float32(1.0) + np.exp(-x))
    if name == "exp":
        return np.exp(x)
    if name == "sign":
        return np.sign(x)
    if name == "clip":
        return np.clip(x, np.float32(args[1]), np.float32(args[2]))
    if name == "min":
        return np.minimum(x, args[1])
    if name == "max":
        return np.maximum(x, args[1])
    raise AssertionError(name)


def compile_law(text: str, *, vars: tuple = VARS_DEFAULT):
    """把 `law` 表达式编译成 `Program`。

    先用 `ast_sandbox.compile_expr` 过一遍白名单（**单一事实来源**：预算、
    名字、函数、节点都在那边判），再用同一个文本发射字节码。越界抛
    `SandboxError`；合法但内核表达不了抛 `UnsupportedError`。
    """
    compile_expr(text, vars=vars)  # 白名单 / 预算 / 语法：不通过就到此为止
    src = str(text).strip()
    tree = ast.parse(src, mode="eval")
    tree = _FoldIf().visit(tree)
    em = _Emitter()
    rt = em.node(tree.body)
    if rt in (_T_B, _T_P):
        em._ins(OP_B2F)  # 根上的 bool 按 0/1 进加法（参考侧 nv + _le 的行为）
    em._ins(OP_HALT)
    if em.depth != 1:
        raise AssertionError(f"栈不平衡：深度 {em.depth}")
    prog = Program(src, em.code, em.consts, em.max_depth, rt, em.scalar_srcs, em.scalar_kinds)
    # 标量槽在主机上每步都要算。算不出来（除零之类）说明参考侧那一步也抛异常——
    # 内核没法复现"这一步什么都不做"，所以直接不放行。
    for probe in (0.0, 1.0, 2.7, 7.0, 31.0):
        try:
            prog.scalar_values(probe)
        except UnsupportedError:
            raise
        except Exception as exc:
            raise UnsupportedError(f"标量槽在 t={probe} 上抛 {type(exc).__name__}：{exc}") from exc
    return prog


def kernel_ready(text: str) -> tuple[bool, str]:
    """一条表达式能不能进内核（给 `gpu_step._reject` 用）。"""
    try:
        p = compile_law(text)
    except Exception as exc:  # SandboxError / UnsupportedError / 语法
        return False, f"{type(exc).__name__}: {exc}"
    return p.kernel_ready()
