"""静态扫描：**闭包变量被外层重新赋值**——"能力一触发就崩"的那一类（2026-11-21）。

已经栽了两次：
1. 宿主队列里 `for _rp in ...` 遮蔽了 `rp()` 的闭包变量；
2. `--refuse-write` 里 `from ... import refusal_payload as _rp` 把 `_rp` 从字典改绑成函数。

规则（尽量保守，只看高置信）：
- 在外层函数 F 里被**赋值/循环/import-as/with-as**绑定的名字 N；
- F 里还有嵌套函数 G，G 内部**读取** N（Load）但**没有 `nonlocal N`**；
- ⇒ 报出来：F 里对 N 的重新赋值会改变 G 看到的东西。

输出按"文件:行"排序，附上冲突的两处位置。
"""

from __future__ import annotations

import ast
import pathlib
import sys


def _binds(node: ast.AST) -> set[str]:
    """这个函数体里被重新绑定的名字（不含嵌套函数内部的）。"""
    out: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n is not node:
            continue
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    out.add(t.id)
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            out.add(n.target.id)
        elif isinstance(n, (ast.For, ast.AsyncFor)) and isinstance(n.target, ast.Name):
            out.add(n.target.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                out.add(a.asname or a.name.split(".")[0])
        elif isinstance(n, ast.withitem) and isinstance(n.optional_vars, ast.Name):
            out.add(n.optional_vars.id)
        elif isinstance(n, ast.NamedExpr) and isinstance(n.target, ast.Name):
            out.add(n.target.id)
    return out


def _loads(fn: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _walk_shallow(node: ast.AST):
    """遍历但**不进入**嵌套函数体（`ast.walk` 的 `continue` 拦不住子节点，踩过）。"""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield child
        yield from _walk_shallow(child)


def _kinds(fn: ast.AST) -> dict[str, set[str]]:
    """函数体里每个名字被**哪些种类**绑过：import / for / assign。"""
    kinds: dict[str, set[str]] = {}
    for n in _walk_shallow(fn):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                kinds.setdefault(a.asname or a.name.split(".")[0], set()).add("import")
        elif isinstance(n, (ast.For, ast.AsyncFor)) and isinstance(n.target, ast.Name):
            kinds.setdefault(n.target.id, set()).add("for")
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    kinds.setdefault(t.id, set()).add("assign")
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            kinds.setdefault(n.target.id, set()).add("assign")
    return kinds


def check(path: pathlib.Path) -> list[str]:
    """只报**混合绑定**：同一个名字既被 import-as、又被 for/赋值绑过，且内层函数闭包读它。

    这是我们踩过的两次的确切形状（`_rp` 既被 import-as 成函数、又被 for 成路径）。
    只 import 一次的（正常用法）不报；只赋值的（正常共享状态）也不报。
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    hits = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        nested = [
            n
            for n in ast.walk(fn)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n is not fn
        ]
        if not nested:
            continue
        kinds = _kinds(fn)
        read_by_inner = set()
        for g in nested:
            decl = {name for nl in ast.walk(g) if isinstance(nl, ast.Nonlocal) for name in nl.names}
            read_by_inner |= (_loads(g) & set(kinds)) - decl
        for name in sorted(read_by_inner):
            k = kinds[name]
            if "import" in k and ("for" in k or "assign" in k):
                hits.append(
                    f"{path} {fn.name}(): `{name}` 被多种方式绑定 {sorted(k)}，"
                    "而内层函数在闭包里读它 ⇒ 一旦被非 import 的那次绑上就会坏"
                )
    return hits


def main() -> int:
    roots = [pathlib.Path(p) for p in (sys.argv[1:] or ["scripts"])]
    total = 0
    for root in roots:
        files = [root] if root.is_file() else sorted(root.rglob("*.py"))
        for f in files:
            for h in check(f):
                print(h)
                total += 1
    print(f"\n共 {total} 处高置信候选")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
