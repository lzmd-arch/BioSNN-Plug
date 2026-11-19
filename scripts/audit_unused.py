"""扫出**做了但没用上**的东西

用户 2026-11-18：「特别是之前做了但可能没用上的也得捡回来。」

今天一天里已经捡回来三根**没接线的旋钮**：

| 旋钮 | 它当时的样子 |
| :--- | :--- |
| 启动子 | 写了、有测试、恒为 0.25 ⇒ 不是调控元件，是常数缩放 |
| `telomerase` | `Telomere.wear(telomerase=...)` 早就有，调用处永远传 0 |
| `f_target` | 只进成本项，从没当过控制目标 ⇒ 她没有恒温器 |

三根的共同点：**名字在、参数在、文档在、测试也在，但信息不流动。**
肉眼看代码看不出来——因为代码读起来是对的。

⇒ 这个脚本只做机械检查，专门找那种"读起来对"的地方：

1. **命令行参数**：`add_argument("--x")` 但 `args.x` 从未出现；
2. **模块级函数**：定义了但在整个 `scripts/` 里从未被调用；
3. **函数参数**：签名里有，函数体里从未使用。

**它只报事实，不判严重性。** 有些未用是有意的（调试钩子、未来接口）；
判断要人做——但**不知道有哪些**才是最坏的。
"""

from __future__ import annotations

import ast
import pathlib as _pathlib

ROOT = _pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
TESTS = ROOT / "tests"


def _all_sources() -> dict[str, str]:
    out = {}
    for p in list(SCRIPTS.rglob("*.py")) + list(TESTS.rglob("*.py")):
        try:
            # **必须用 `/` 分隔**：`str(relative_to)` 在 Windows 上给反斜杠，
            # 而下面的 `rel.startswith("scripts/")` 会因此**一个文件都不扫**。
            # 2026-11-19 发现：这个审计在本机一直是空转，四类检查全报 0。
            out[p.relative_to(ROOT).as_posix()] = p.read_text(encoding="utf-8")
        except Exception:
            pass
    return out


def audit_args(path: _pathlib.Path, src: str, tree: ast.AST) -> list[str]:
    """命令行参数：声明了但 `args.<name>` 从未出现。"""
    declared: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if not (isinstance(fn, ast.Attribute) and fn.attr == "add_argument"):
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant):
            continue
        flag = str(node.args[0].value)
        if not flag.startswith("--"):
            continue
        declared.append((node.lineno, flag[2:].replace("-", "_")))
    # **解析结果不一定叫 `args`**：`a = ap.parse_args()` 的那些脚本
    # 会被全部误报（2026-11-19 修：sweep_grid 的五个参数都"没读"过）。
    ns = "args"
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        v = node.value
        if (
            isinstance(v, ast.Call)
            and isinstance(v.func, ast.Attribute)
            and v.func.attr == "parse_args"
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            ns = node.targets[0].id
    used = src  # 粗暴但有效：只要 `<ns>.x` 这个字符串出现过就算用到
    bad = []
    for ln, name in declared:
        if f"{ns}.{name}" not in used and f'"{name}"' not in used:
            bad.append(f"{path.name}:{ln}  --{name.replace('_', '-')}")
    return bad


def audit_funcs(tree: ast.AST, all_src: str, rel: str) -> list[str]:
    """模块级函数：定义了但全仓从未被引用。"""
    bad = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name.startswith("_"):
            continue
        # 引用次数：排除定义本身（定义处只出现一次）
        if all_src.count(node.name) <= 1:
            bad.append(f"{rel}:{node.lineno}  def {node.name}")
    return bad


def audit_params(tree: ast.AST, rel: str) -> list[str]:
    """函数参数：签名里有，函数体里从未出现。"""
    bad = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        args = [a.arg for a in node.args.args + node.args.kwonlyargs]
        if not args:
            continue
        body = ast.dump(node)
        for a in args:
            if a in ("self", "cls"):
                continue
            # 只在本节点体内找这个名字
            used = any(
                isinstance(n, ast.Name)
                and n.id == a
                or isinstance(n, ast.Attribute)
                and getattr(n.value, "id", None) == a
                for n in ast.walk(node)
            )
            if not used:
                bad.append(f"{rel}:{node.lineno}  {node.name}(… {a} …)")
        del body
    return bad


def audit_never_passed(tree: ast.AST, rel: str, all_src: str) -> list[str]:
    """**带默认值的参数，全仓没有任何调用显式传过** ← 今天那三根的形状。

    `Telomere.wear(dtheta, telomerase=0.0)`：参数在、函数体里也用、有文档，
    **但没有任何调用传它** ⇒ 它永远是 0，等于不存在。

    这是本审计里最值钱的一条：前三类（未用的参数/函数/命令）肉眼看代码能发现，
    这一类**读起来完全正确**。
    """
    bad = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        kw = [a.arg for a in node.args.kwonlyargs]
        pos_default = [
            a.arg for a in node.args.args[len(node.args.args) - len(node.args.defaults) :]
        ]
        for a in kw + pos_default:
            if a in ("self", "cls"):
                continue
            # 全仓里有没有 `a=` 这种写法（关键字传参）
            if f"{a}=" not in all_src:
                bad.append(f"{rel}:{node.lineno}  {node.name}(… {a}=默认 …) **从未被传过**")
    return bad


def audit_gated_reads(tree: ast.AST, rel: str) -> list[str]:
    """**只在另一个开关打开时才被读的参数** ← 2026-11-19 的 PI 扫描无效事故。

    那天 `--homeostat-integral` 只写在 `if args.homeostat:` 里面，
    而扫描器没传 `--homeostat` ⇒ 九个格子全在跑"恒温器关着"的同一组数。

    前三类审计都查不到它：参数**被解析了**、`args.x` **出现了**、函数里**用上了**。
    唯一不对的是**它所在的分支从未打开**。

    判法：如果 `args.x` 的每一处**运行时**读取都落在某个 `if args.y`（y ≠ x）之内，
    就报出来。写进 `result.json` 这种序列化读取不算（那不进动力学）。

    这是**事实报告，不是错误**：有些参数本来就只在某个模式下有意义。
    但扫它之前必须知道这件事。
    """
    parents: dict[int, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[id(child)] = node

    def flags_of(test: ast.AST, truth: bool) -> list[tuple[str, bool]]:
        """条件表达式里提到的 `args.<名字>`（处理 `not` 翻转极性）。"""
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return flags_of(test.operand, not truth)
        out: list[tuple[str, bool]] = []
        if isinstance(test, ast.BoolOp):
            for v in test.values:
                out += flags_of(v, truth)
            return out
        if isinstance(test, ast.Compare):
            out += flags_of(test.left, truth)
            for c in test.comparators:
                out += flags_of(c, truth)
            return out
        if (
            isinstance(test, ast.Attribute)
            and isinstance(test.value, ast.Name)
            and test.value.id == "args"
        ):
            return [(test.attr, truth)]
        return out

    def serialized(node: ast.AST) -> bool:
        """读取只出现在字面量字典里 ⇒ 它在记账，不在动力学。"""
        cur = parents.get(id(node))
        stop = (
            ast.If,
            ast.For,
            ast.While,
            ast.FunctionDef,
            ast.AsyncFunctionDef,
            ast.Lambda,
            ast.Return,
            ast.comprehension,
        )
        while cur is not None:
            if isinstance(cur, ast.Dict):
                return True
            if isinstance(cur, stop):
                return False
            cur = parents.get(id(cur))
        return False

    reads: dict[str, list[tuple[int, tuple[tuple[str, bool], ...], bool]]] = {}

    def visit(node: ast.AST, guards: tuple[tuple[str, bool], ...]) -> None:
        if isinstance(node, ast.If):
            visit(node.test, guards)
            on = guards + tuple(flags_of(node.test, True))
            off = guards + tuple(flags_of(node.test, False))
            for c in node.body:
                visit(c, on)
            for c in node.orelse:
                visit(c, off)
            return
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "args"
        ):
            reads.setdefault(node.attr, []).append((node.lineno, guards, serialized(node)))
        for child in ast.iter_child_nodes(node):
            visit(child, guards)

    visit(tree, ())

    bad: list[str] = []
    for name, rs in reads.items():
        runtime = [(ln, g) for ln, g, ser in rs if not ser]
        if not runtime:
            continue
        gates: set[tuple[str, bool]] = set()
        gated = True
        for _ln, g in runtime:
            mine = {(f, t) for f, t in g if f != name}
            if not mine:
                gated = False
                break
            gates |= mine
        if not gated:
            continue
        cond = "、".join(
            "--" + f.replace("_", "-") + ("" if t else "（关）") for f, t in sorted(gates)
        )
        bad.append(rel + ":  --" + name.replace("_", "-") + " 只在 " + cond + " 时被读")
    return bad


def main() -> int:
    srcs = _all_sources()
    all_src = "\n".join(srcs.values())
    a_bad: list[str] = []
    f_bad: list[str] = []
    p_bad: list[str] = []
    n_bad: list[str] = []
    g_bad: list[str] = []
    for rel, src in sorted(srcs.items()):
        if not rel.startswith("scripts/"):
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError as exc:
            print(f"**解析失败** {rel}: {exc}")
            continue
        p = ROOT / rel
        a_bad += audit_args(p, src, tree)
        f_bad += audit_funcs(tree, all_src, rel)
        p_bad += audit_params(tree, rel)
        n_bad += audit_never_passed(tree, rel, all_src)
        g_bad += audit_gated_reads(tree, rel)

    scanned = sum(1 for rel in srcs if rel.startswith("scripts/"))
    if scanned == 0:
        # **空扫描不是"没问题"**：它就是本机跑了一整年的那种假绿。
        print("**一个文件都没扫到** ⇒ 路径口径错了，不要把这当成 0 发现。")
        return 2
    print("扫描", scanned, "个脚本。")
    print()

    def show(title: str, rows: list[str], note: str) -> None:
        print(f"\n## {title}（{len(rows)}）")
        print(f"> {note}")
        for r in rows[:40]:
            print("  " + r)
        if len(rows) > 40:
            print(f"  … 还有 {len(rows) - 40} 条")

    show(
        "命令行参数：声明了但从未读",
        a_bad,
        "未用可能是调试钩子或未来接口——但要知道它在",
    )
    show(
        "模块级函数：全仓从未被引用",
        f_bad,
        "可能是死代码，也可能是**做好了没接上的机制**",
    )
    show(
        "**只在另一个开关打开时才被读的参数**",
        g_bad,
        "扫它之前先知道：开关不打开，这个参数不进动力学（2026-11-19 的 PI 扫描）",
    )
    show(
        "**带默认值的参数，全仓从未被显式传过**",
        n_bad,
        "今天那三根旋钮的形状：读起来完全正确，但信息不流动",
    )
    show(
        "函数参数：签名里有、体内从未用",
        p_bad,
        "最像今天那三根：名字在、参数在、信息不流动",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
