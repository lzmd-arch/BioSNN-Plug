"""定律性审计：**运行层里的每一个数字，都必须说清它是谁的**

## 为什么需要这个

用户 2026-11-17 把命题改写对了：

> 要证的不是"她的行为不受代码影响"（恒假），
> 而是**代码只是物理定律和数学公式，不是"告诉一个系统怎么做"**。

那是可判的。判据有四条，其中两条能**静态**查出来：

| 判据 | 怎么查 |
| :--- | :--- |
| **常数归属** | 每一个数字要么来自**基因组**、要么来自**测量**、要么是**仪器**——不许有裸常数 |
| 全域性 | 不存在以个体身份为键的分支（`grep if individual` 类） |
| 无目标 | 不出现 loss / reward / target / fitness / 期望结果 |
| 不可绕过 | 定律不能被"遵守"，只能被经历（这条要跑消融，见 `night_run.py`） |

## 四类归属

| 标注 | 含义 | 判 |
| :--- | :--- | :--- |
| `law=genome` | 值来自基因组（`C_*` 或 SiG 器） | ✅ 她的 |
| `law=measured:<出处>` | 有实验出处，注释里要写哪个 sweep | ✅ 测出来的 |
| `law=instrument` | 记录窗口 / 输出格式 / CLI 默认值，**不参与动力学** | ✅ 不是定律的一部分 |
| `law=rate` | **我们设的速率常数，没有测量出处** | ⚠️ **必须计数上报**——这才是"我们拍的数" |

`law=rate` 不是罪。**罪是把 `rate` 伪装成 `genome`。**
本审计的目标不是消灭 `rate`，是**让它无处藏身**。

## 用法

```
python scripts/audit_lawfulness.py            # 只报
python scripts/audit_lawfulness.py --fix      # 给未标注的行补上 `# law=rate`
```

`--fix` 只加行尾注释，**不改任何语义**。
"""

from __future__ import annotations

import ast
import pathlib as _pathlib
import re

#: 运行层：所有决定"她怎么活"的文件
LAYER = (
    "scripts/life_run.py",
    "scripts/selfmodel.py",
    "scripts/genome_history.py",
    "scripts/silicon_genome.py",
)
#: 引擎层单列——它已经基本是参数化的定律，但系数也要有归属
ENGINE = ("scripts/m6_pools.py",)

TAG = re.compile(r"#\s*law=(genome|measured:[^\s]+|instrument|rate)")
#: 结构性字面量：不承载任何选择，无需归属
STRUCTURAL = {0, 1, 2, -1, 0.5, 100}


def _numeric(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    )


def offenders(path: _pathlib.Path) -> list[tuple[int, int, str, str]]:
    """返回 `(行号, 列, 值, 源码行)`；只看有归属问题的数字。"""
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines()
    tree = ast.parse(src)
    # **`if __name__ == "__main__"` 里的数是实验驱动，不是她的定律** ⇒ 整块排除
    driver: list[tuple[int, int]] = []
    for node in tree.body:
        if isinstance(node, ast.If) and "__main__" in ast.dump(node.test):
            driver.append((node.lineno, getattr(node, "end_lineno", node.lineno)))
    # **切片下标不是常数**（2026-11-28）：`mn[:-4]`、`seq[32:]` 里的 4/32 是
    # **结构位**（第几个字符），不是物理常数；它们不进动力学，也没有"归属"可言。
    # 不排除它们，审计报出来的大部分是这一类的噪声（life_run 一处就有 240 个），
    # 真正该看的未测量常数会被淹掉。
    slice_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            for part in (node.slice.lower, node.slice.upper, node.slice.step):
                if part is not None:
                    slice_ids.update(id(m) for m in ast.walk(part))
    out = []
    seen = set()
    for node in ast.walk(tree):
        if id(node) in slice_ids:
            continue
        if not _numeric(node) or node.value in STRUCTURAL:
            continue
        if any(a <= node.lineno <= b for a, b in driver):
            continue
        # 字符串/文档里的数不会出现在 AST 的 Constant 数字节点里，天然排除
        ln = node.lineno
        if ln in seen:
            continue
        window = "\n".join(lines[max(0, ln - 4) : ln])
        if TAG.search(window):
            seen.add(ln)
            continue
        seen.add(ln)
        out.append((ln, node.col_offset, repr(node.value), lines[ln - 1].strip()))
    return sorted(out)


def tag_of(path: _pathlib.Path, line_no: int) -> str | None:
    lines = path.read_text(encoding="utf-8").splitlines()
    window = "\n".join(lines[max(0, line_no - 4) : line_no])
    m = TAG.search(window)
    return m.group(1) if m else None


def report(paths: tuple[str, ...]) -> int:
    total_bad = 0
    for rel in paths:
        path = _pathlib.Path(rel)
        if not path.exists():
            continue
        rows = offenders(path)
        total_bad += len(rows)
        print(f"\n=== {rel}：{len(rows)} 处未归属数字 ===", flush=True)
        for ln, _col, val, text in rows:
            print(f"  L{ln:>4}  {val:>10}   {text[:96]}", flush=True)
    print(f"\n合计未归属 {total_bad} 处", flush=True)
    return total_bad


def fix(paths: tuple[str, ...]) -> int:
    """给每一处未归属的数字所在行尾补 `# law=rate`。**只加注释，不改语义。**"""
    changed = 0
    for rel in paths:
        path = _pathlib.Path(rel)
        if not path.exists():
            continue
        rows = offenders(path)
        if not rows:
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        for ln, _c, _v, _t in rows:
            if lines[ln - 1].rstrip().endswith("# law=rate"):
                continue
            lines[ln - 1] = lines[ln - 1].rstrip() + "  # law=rate"
            changed += 1
        path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"补了 {changed} 处标注（全部记为 law=rate，待人工改判）")
    return 0


def main(argv: list[str]) -> int:
    # **只对运行层做 --fix**：引擎层（`m6_pools`）是长期资产，一次性加 45 条注释是噪声。
    # 它进 `--report-all`，不进守卫。
    paths = LAYER if "--fix" in argv else LAYER + ENGINE
    if "--fix" in argv:
        fix(paths)
        print("\n改判提示：`law=genome` / `law=measured:<sweep>` / `law=instrument` 请手工改；")
        print("剩下的 `law=rate` 就是**我们拍的数**，它们会被计数上报。")
        return 0
    bad = report(paths)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))


def summary(paths: tuple[str, ...]) -> dict[str, int]:
    """按**数字本身**计数：每个数字最近的那个标注，才算它的归属。"""
    import collections

    cnt: collections.Counter = collections.Counter()
    for rel in paths:
        path = _pathlib.Path(rel)
        if not path.exists():
            continue
        src = path.read_text(encoding="utf-8")
        lines = src.splitlines()
        tree = ast.parse(src)
        driver = []
        for node in tree.body:
            if isinstance(node, ast.If) and "__main__" in ast.dump(node.test):
                driver.append((node.lineno, getattr(node, "end_lineno", node.lineno)))
        seen = set()
        for node in ast.walk(tree):
            if not _numeric(node) or node.value in STRUCTURAL or node.lineno in seen:
                continue
            if any(a <= node.lineno <= b for a, b in driver):
                continue
            seen.add(node.lineno)
            m = TAG.search("\n".join(lines[max(0, node.lineno - 4) : node.lineno]))
            cnt[m.group(1).split(":")[0] if m else "**未归属**"] += 1
    return dict(cnt)
