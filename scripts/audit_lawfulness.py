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
python scripts/audit_lawfulness.py --rebaseline   # 重录存量基线（方案 C）
```

`--fix` 只加行尾注释，**不改任何语义**。

## 标注须知（2026-11-30，A 批次踩出来的三条）

1. **归属是「最近 4 行里第一个 `# law=`」**（`summary()` 扫 `lines[n-4:n]` 取首个匹配）。
   所以**给第 N 行加标注，可能把第 N+1 行上原本靠上一行 `law=genome` 认领的数字抢过来**。
   每批标注之后必须比对归属有没有变（台账 v109/v110 里有比对脚本的写法）。
2. **标注会把行推过 100 列**（ruff 的 `line-length`），`ruff format` 随后把行拆开、
   标注和数字分到两行，标注就白加了。**只给「加完仍 ≤100 列」的行加**，
   然后跑 `ruff format --check`，把它还想拆的那几行的标注摘掉。
3. **顺序是「先 format，再标注，再 `--rebaseline`」**。基线键含行文本，
   重排会让键变、把已有的存量误判成"新增"。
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


#: **存量基线**（方案 C，2026-11-30）。守卫从「未归属 = 0」改成**增量棘轮**：
#: 历史存量按**内容键**记账（不含行号 ⇒ 加空行、改行号都不算新增），
#: **新增**的未归属常数必须显式 `--rebaseline` 重录（那是一次有 diff 的记录）。
#:
#: 为什么改：542 个未归属逐个标注会把 `rate` 从 77 推到 250–350（预算的 3–5 倍），
#: 因为 73 这个预算量的一直是**标注覆盖率**而不是常数个数（台账 v108）。
#: 棘轮能今天就绿、并且守住真问题（不许再涨）；存量由 A 批次分批清偿。
BASELINE_PATH = _pathlib.Path(__file__).with_name("lawfulness_baseline.json")


def unowned_keys(path: _pathlib.Path) -> dict[str, int]:
    """未归属常数的**内容键 → 出现次数**。键 = `文件<TAB>规范化后的源码行`。

    刻意不含行号：加空行、调整顺序都不该判成"新增"。而**改了一个未归属的数字**
    会改变那一行的文本 ⇒ 记成新键 ⇒ 守卫会红，这正是我们要的"新增必须声明"。
    """
    rel = path.as_posix()
    out: dict[str, int] = {}
    for _ln, _c, _v, text in offenders(path):
        k = f"{rel}\t{' '.join(text.split())}"
        out[k] = out.get(k, 0) + 1
    return out


def current_baseline(paths: tuple[str, ...] = LAYER) -> dict[str, int]:
    agg: dict[str, int] = {}
    for rel in paths:
        path = _pathlib.Path(rel)
        if not path.exists():
            continue
        for k, n in unowned_keys(path).items():
            agg[k] = agg.get(k, 0) + n
    return agg


def load_baseline() -> dict[str, int]:
    if not BASELINE_PATH.exists():
        return {}
    import json

    return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))["keys"]


def write_baseline() -> int:
    """把当前存量重录为基线。**返回值是记录下来的条数。**"""
    import json

    keys = current_baseline()
    data = {
        "_comment": (
            "定律性守卫的存量基线（方案 C）。只有 A 批次清偿存量时才允许写小；"
            "新增未归属常数要显式重录一次，diff 就是声明。生成："
            "`python scripts/audit_lawfulness.py --rebaseline`"
        ),
        "keys": keys,
    }
    BASELINE_PATH.write_text(
        json.dumps(data, ensure_ascii=False, indent=0, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return sum(keys.values())


def new_unowned() -> dict[str, int]:
    """相对基线**新增**的未归属常数：`键 → 多出来的条数`。"""
    base = load_baseline()
    now = current_baseline()
    return {k: n - base.get(k, 0) for k, n in now.items() if n > base.get(k, 0)}


def main(argv: list[str]) -> int:
    # **只对运行层做 --fix**：引擎层（`m6_pools`）是长期资产，一次性加 45 条注释是噪声。
    # 它进 `--report-all`，不进守卫。
    paths = LAYER if "--fix" in argv else LAYER + ENGINE
    if "--rebaseline" in argv:
        got = write_baseline()
        print(f"已重录存量基线：{got} 条（{BASELINE_PATH.name}）")
        return 0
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
