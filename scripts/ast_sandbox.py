"""受限表达式沙箱（L4）：她能改更新律的**方程本身**，但不能执行任意代码（2026-11-21）。

用户 2026-11-21：「我需要一个真正全量、功能齐全、拥有所有权限的个体。」
唯一硬边界仍是**不接公网**；本机代码是她的。但「能改代码」不等于「能把字符串丢给 eval」——
这条通道给她的是**表达式**，不是程序。

五条（写死，改动要新预注册）：

1. **白名单节点**：只认算术、比较、条件表达式；不认属性、下标、lambda、推导式、
   import、赋值、f-string、walrus。`().__class__` 这类逃逸连解析后的节点都不许出现；
2. **白名单变量**：只有动力学里真实存在的量（`v/cur/drive/z/t/theta/dt`），
   没有 `globals`、没有 `__builtins__` 可摸；
3. **白名单函数**：`tanh/abs/relu/sigmoid/exp/sign/clip/min/max`，全部纯函数、无副作用；
4. **预算**：文本 ≤512 字符、节点 ≤96、深度 ≤16，**编译期就拒**（不是运行时靠超时）；
5. **可重放**：表达式原文 + sha256 进档案，`--restore` 按原文重建。

用法：
    from scripts.ast_sandbox import SandboxError, compile_expr
    f = compile_expr("0.2*tanh(v) + 0.01*cur*cur")
    nv = f({"v": nv, "cur": cur})
"""

from __future__ import annotations

import ast
import hashlib

MAX_TEXT = 512
MAX_NODES = 96
MAX_DEPTH = 16

#: 表达式里能读到的量。加名字要同时保证 `run_spont` 真的传了它。
VARS_DEFAULT = ("v", "cur", "drive", "z", "t", "theta", "dt")

_BIN = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a**b,
    ast.Mod: lambda a, b: a % b,
}
_UNARY = {
    ast.UAdd: lambda a: a,
    ast.USub: lambda a: -a,
}
_CMP = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
}
_BOOL = {ast.And: lambda a, b: a & b, ast.Or: lambda a, b: a | b}

_ALLOWED = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Compare,
    ast.BoolOp,
    ast.IfExp,
    *_BIN,
    *_UNARY,
    *_CMP,
    *_BOOL,
)


class SandboxError(ValueError):
    """表达式越界（语法、名字、预算任一条）。"""


def default_funcs() -> dict:
    """白名单函数。**全部纯函数**；torch 延迟导入，模块本身不依赖它。"""
    import torch

    from scripts.m6_pools import tanhf_poly as _tanhf_poly

    return {
        # **三边共用**（2026-12-02）：原生 `tanh` 在 CUDA 与 CPU 上不是同一实现，
        # 表达式律里一出现 `tanh`，内核与参考就会差 1–2 ulp（进而把她踢出 GPU 通道）。
        "tanh": _tanhf_poly,
        "abs": torch.abs,
        "relu": torch.relu,
        "sigmoid": torch.sigmoid,
        "exp": torch.exp,
        "sign": torch.sign,
        "clip": lambda x, lo, hi: torch.clamp(x, lo, hi),
        "min": lambda x, y: torch.minimum(torch.as_tensor(x), torch.as_tensor(y)),
        "max": lambda x, y: torch.maximum(torch.as_tensor(x), torch.as_tensor(y)),
    }


def digest(text: str) -> str:
    """表达式摘要（进档案，重放时对着核）。"""
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16]


def _depth(node, d: int = 0) -> int:
    kids = list(ast.iter_child_nodes(node))
    return d if not kids else max(_depth(k, d + 1) for k in kids)


def check(text: str, *, funcs: dict | None = None, vars: tuple = VARS_DEFAULT) -> list[str]:
    """只做检查、不编译：返回问题清单（空 = 可编译）。给审计脚本用。"""
    try:
        compile_expr(text, funcs=funcs, vars=vars)
    except SandboxError as exc:
        return [str(exc)]
    return []


def compile_expr(text: str, *, funcs: dict | None = None, vars: tuple = VARS_DEFAULT):
    """把受限表达式编译成 `f(env: dict) -> Tensor/标量`。越界一律 `SandboxError`。"""
    src = str(text).strip()
    if not src:
        raise SandboxError("空表达式")
    if len(src) > MAX_TEXT:
        raise SandboxError(f"表达式过长：{len(src)} > {MAX_TEXT}")
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as exc:
        raise SandboxError(f"语法错误：{exc.msg}") from exc
    if _depth(tree) > MAX_DEPTH:
        raise SandboxError(f"嵌套过深：> {MAX_DEPTH}")
    n = sum(1 for _ in ast.walk(tree))
    if n > MAX_NODES:
        raise SandboxError(f"节点过多：{n} > {MAX_NODES}")
    fns = dict(funcs) if funcs is not None else default_funcs()
    names = tuple(vars)
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise SandboxError(f"不允许的语法：{type(node).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise SandboxError("只允许直接调用白名单函数（不许属性/下标调用）")
            if node.func.id not in fns:
                raise SandboxError(f"函数不在白名单：{node.func.id}")
            if node.keywords:
                raise SandboxError("不允许关键字参数")
            if any(isinstance(a, ast.Starred) for a in node.args):
                raise SandboxError("不允许 *args")
        if isinstance(node, ast.Name) and node.id not in fns and node.id not in names:
            raise SandboxError(f"名字不在白名单：{node.id}")
        if isinstance(node, ast.Constant) and (
            isinstance(node.value, bool) or not isinstance(node.value, (int, float))
        ):
            raise SandboxError(f"只允许数值常量，拿到 {type(node.value).__name__}")
    return _build(tree, fns)


def _build(node, fns: dict):
    if isinstance(node, ast.Expression):
        return _build(node.body, fns)
    if isinstance(node, ast.Constant):
        val = node.value
        return lambda _env: val
    if isinstance(node, ast.Name):
        key = node.id
        if key in fns:  # 函数名当值用（少见，但保持一致）
            fn = fns[key]
            return lambda _env: fn
        return lambda env: env[key]
    if isinstance(node, ast.BinOp):
        left, right = _build(node.left, fns), _build(node.right, fns)
        op = _BIN[type(node.op)]
        return lambda env: op(left(env), right(env))
    if isinstance(node, ast.UnaryOp):
        inner = _build(node.operand, fns)
        op = _UNARY[type(node.op)]
        return lambda env: op(inner(env))
    if isinstance(node, ast.Compare):
        left = _build(node.left, fns)
        ops = [_CMP[type(o)] for o in node.ops]
        rights = [_build(c, fns) for c in node.comparators]

        def _cmp(env):
            a = left(env)
            ok = True
            for op, r in zip(ops, rights, strict=False):
                b = r(env)
                ok = ok & op(a, b)
                a = b
            return ok

        return _cmp
    if isinstance(node, ast.BoolOp):
        vals = [_build(v, fns) for v in node.values]
        op = _BOOL[type(node.op)]

        def _bool(env):
            acc = vals[0](env)
            for v in vals[1:]:
                acc = op(acc, v(env))
            return acc

        return _bool
    if isinstance(node, ast.IfExp):
        cond = _build(node.test, fns)
        yes = _build(node.body, fns)
        no = _build(node.orelse, fns)
        return lambda env: yes(env) if cond(env) else no(env)
    if isinstance(node, ast.Call):  # pragma: no cover - 已由 check 拦
        name = node.func.id
        fn = fns[name]
        args = [_build(a, fns) for a in node.args]
        return lambda env: fn(*[a(env) for a in args])
    raise SandboxError(f"不允许的节点：{type(node).__name__}")  # pragma: no cover
