"""器审计：哪些器是**接线的**，哪些是**死旋钮**（2026-11-20）。

背景：P0（绝对授权）在纪元 29 改了器 34（`break_strength`），被自己的验证回退。
查下来 `break_strength` 在生命环/引擎里**没有任何读取点**——她改的是死旋钮，
回退不是"她的后果检验在保护她"，是"D 不可能动"。

这个脚本把同一件事对所有器做一遍：
- 名字在 `life_run.py` / `m6_pools.py` / `sleeve.py` 里出现 ⇒ 接线；
- 器 42–49（`anat_*_dn/up`）是**动态字段名**（`anat_{o}_up`）⇒ 接线；
- 其余 ⇒ **死旋钮**。

输出：`sweep_results/organs/STATUS.md`；并把 Python 字面量打出来，供 `INERT_ORGANS` 对齐。
"""

from __future__ import annotations

import contextlib
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

from scripts import silicon_genome as sg

ROOT = _pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "sweep_results" / "organs"
SRC_FILES = ("scripts/life_run.py", "scripts/m6_pools.py", "scripts/sleeve.py")
#: **被同名器遮蔽的器官**（名字在 src 里出现，但读的不是它）：
#: SHAPE 的 `basin_count`/`basin_depth`（器 29/30）被 SiG6 器 113 遮蔽——
#: 生命环用的是 `sig6["basin_count"]` 推出的 `basins_n/basin_depth`，不是引擎参数里这两个。
SHADOWED = {29: "被 SiG6 器 113 的 basin_count 遮蔽", 30: "由 SiG6 器 113 推出，不读本体"}


def _layers() -> list[tuple[int, str, tuple]]:
    out = []
    for name in dir(sg):
        if not name.endswith("_MAP"):
            continue
        base = getattr(sg, name[:-4] + "_BASE", None)
        if base is None:
            continue
        out.append((int(base), name, getattr(sg, name)))
    return sorted(out)


def main() -> int:
    src = ""
    for f in SRC_FILES:
        with contextlib.suppress(Exception):
            src += (ROOT / f).read_text(encoding="utf-8")
    rows = []
    for base, mname, m in _layers():
        for j, (name, _lo, _hi) in enumerate(m):
            idx = base + j
            dynamic = 42 <= idx <= 49  # anat_{o}_up / _dn：名字是拼出来的
            wired = (dynamic or (name in src)) and idx not in SHADOWED
            rows.append((idx, mname, name, wired))
    inert = [r for r in rows if not r[3]]
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 器审计：接线 vs 死旋钮",
        "",
        f"共 {len(rows)} 个器；**死旋钮 {len(inert)} 个**。",
        "",
    ]
    lines += ["| 器 | 层 | 名字 | 状态 |", "| ---: | :--- | :--- | :--- |"]
    for idx, mname, name, wired in rows:
        note = f"（{SHADOWED[idx]}）" if idx in SHADOWED else ""
        lines.append(
            f"| {idx} | {mname} | `{name}` | {'✅ 接线' if wired else '💀 死旋钮'}{note} |"
        )
    lines += ["", "**死旋钮字面量**（供 `life_run.INERT_ORGANS` 对齐）：", "", "```python"]
    lines.append("INERT_ORGANS = frozenset({" + ", ".join(str(r[0]) for r in inert) + "})")
    lines += ["```", ""]
    (OUT / "STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(rows)} 个器 · 死旋钮 {len(inert)}：{[r[0] for r in inert]}")
    print(f"→ {OUT / 'STATUS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
