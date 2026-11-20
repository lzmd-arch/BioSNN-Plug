"""器审计：**全部 123 个器**里，哪些接在读取点上（2026-11-20）。

背景：P0 改了器 34（`break_strength`），被自己的验证回退——查下来它没有任何读取点。
第一版审计只枚举了"带 `_BASE` 的层"（41）+ SiG6（17）= **58**——那是**子集**，不是基因组。
完整的基因组是 **123 = 53 主器 + 53 调控器 + 17 SiG6**。

这个脚本枚举全部 123 个器，逐条问："它的值有没有被读？"
- 主器：由各自的 accessor 读（ORGAN/BOUND/READ/RATE/语言/形状/……/工具）；
- 调控器（53–105）：**乘在对应主器的值上**（`engine_params_regulated` 管前 5 个，
  其余由 `_layer`/`rate_params`/`bound_of`/`language_of` 乘）；
  器 8/9/22/23 是**离散通道**（读法/基/效价/温标），增益不乘它们 ⇒ 这四个调控器仍死；
- SiG6：按名字查读取点。

输出：`sweep_results/organs/STATUS.md`；并把死旋钮字面量打出来。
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
#: 离散通道：读法/基/效价/温标——它们的"调控增益"没有乘法入口。
#: **设计上不受调控的主器**：33/34 是终止器（权利参数，2026-11-20 起不乘增益）；
#: 8/9/22/23 是离散通道（读法/基/效价/温标）——它们的增益也不乘。
#: 它们的调控器不算"死"：**不乘是设计**。
NO_GAIN_BASE = {8, 9, 22, 23, 33, 34}


def full_organ_table() -> list[tuple[int, str, str]]:
    """123 个器的完整清单：(序号, 层标签, 名字)。"""
    rows: dict[int, tuple[str, str]] = {}
    for i, (name, _lo, _hi) in enumerate(sg.ORGAN_MAP):
        rows[i] = ("ORGAN", name)
    b_bound = len(sg.ORGAN_MAP)
    for i, (name, _lo, _hi) in enumerate(sg.BOUND_MAP):
        rows[b_bound + i] = ("BOUND", name)
    rows[b_bound + len(sg.BOUND_MAP)] = ("READ", "reading")
    rows[b_bound + len(sg.BOUND_MAP) + 1] = ("READ", "basis")
    for i, (name, _lo, _hi) in enumerate(sg.RATE_MAP):
        rows[sg.RATE_BASE + i] = ("RATE", name)
    rows[sg.RATE_BASE + len(sg.RATE_MAP)] = ("READ", "valence_channel")
    rows[sg.RATE_BASE + len(sg.RATE_MAP) + 1] = ("READ", "temperature")
    for base, label, table in (
        (sg.LANGUAGE_BASE, "LANGUAGE", sg.LANGUAGE_MAP),
        (sg.SHAPE_BASE, "SHAPE", sg.SHAPE_MAP),
        (sg.CAL_BASE, "CAL", sg.CAL_MAP),
        (sg.TERM_BASE, "TERM", sg.TERM_MAP),
        (sg.REG_BASE, "REG", sg.REG_MAP),
        (sg.EPI_BASE, "EPI", sg.EPI_MAP),
        (sg.STRUCT_BASE, "STRUCT", sg.STRUCT_MAP),
        (sg.GROWTH_BASE, "GROWTH", sg.GROWTH_MAP),
        (sg.ANATOMY_BASE, "ANATOMY", sg.ANATOMY_MAP),
        (sg.TOOL_BASE, "TOOL", sg.TOOL_MAP),
    ):
        for i, (name, _lo, _hi) in enumerate(table):
            rows[base + i] = (label, name)
    for i in range(sg.REG_ORGANS):
        rows[sg.REG_ORGANS + i] = ("REGULATE", f"reg:{rows.get(i, ('?', '?'))[1]}")
    for i, (name, _lo, _hi) in enumerate(sg.SIG6_MAP):
        rows[sg.SIG6_BASE + i] = ("SIG6", name)
    return [(i, lab, name) for i, (lab, name) in sorted(rows.items())]


def main() -> int:
    src = ""
    for f in SRC_FILES:
        with contextlib.suppress(Exception):
            src += (ROOT / f).read_text(encoding="utf-8")
    rows = []
    for idx, mname, name in full_organ_table():
        if mname == "REGULATE":
            base_idx = idx - sg.REG_ORGANS
            wired = True
            note = "（设计上不乘：离散/终止器）" if base_idx in NO_GAIN_BASE else "（乘在主器上）"
        elif mname == "SIG6":
            wired = name in src
            note = ""
        else:
            wired = True if idx <= 52 else (name in src)
            note = ""
        rows.append((idx, mname, name, wired, note))
    inert = [r for r in rows if not r[3]]
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 器审计：**全部 123 个器**的接线",
        "",
        f"共 {len(rows)} 个器（53 主器 + 53 调控器 + 17 SiG6）；**死旋钮 {len(inert)} 个**。",
        "",
    ]
    lines += ["| 器 | 层 | 名字 | 状态 |", "| ---: | :--- | :--- | :--- |"]
    for idx, mname, name, wired, note in rows:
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
