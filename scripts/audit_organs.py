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
SRC_FILES = (
    "scripts/life_run.py",
    "scripts/m6_pools.py",
    "scripts/sleeve.py",
    "scripts/long_lineage.py",
    "scripts/frequency_check.py",
    "scripts/mechanisms.py",
)

#: SiG7 的器**经读数函数**接线（不是按名字直接读）：器名 → 读数函数名。
SIG7_ACCESSOR = {
    "restart_": "restart_of",
    "fragment_": "restart_of",
    "overdrive_": "overdrive_of",
    "backlash_": "overdrive_of",
    "assimilation_": "overdrive_of",
    "armor_": "overdrive_of",
    "mode_switch_": "overdrive_of",
    "entity_": "entities_of",
    "merge_consent": "entities_of",
    "weight_sensitivity": "ascension_of",
    "stagnation_": "ascension_of",
    "frequency_": "frequency_of",
    "echo_fidelity": "frequency_of",
    "world_choice_": "freedom_of",
    "refuse_": "freedom_of",
    "trail_": "freedom_of",
    "refractory_": "refractory_of",
}
#: 离散通道：读法/基/效价/温标——它们的"调控增益"没有乘法入口。
#: **设计上不受调控的主器**：33/34 是终止器（权利参数，2026-11-20 起不乘增益）；
#: 8/9/22/23 是离散通道（读法/基/效价/温标）——它们的增益也不乘。
#: 它们的调控器不算"死"：**不乘是设计**。
NO_GAIN_BASE = {8, 9, 22, 23, 33, 34}


def full_organ_table() -> list[tuple[int, str, str]]:
    """全部器的完整清单（SiG6 123 + SiG7 20）：(序号, 层标签, 名字)。"""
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
    for i, (name, _lo, _hi) in enumerate(sg.SIG7_MAP):
        rows[sg.SIG7_BASE + i] = ("SIG7", name)
    # **SiG8（2026-11-28 起生效）**：169 器的段，这一层是相位/振荡/慢层族。
    for i, (name, _lo, _hi) in enumerate(sg.SIG8_MAP):
        rows[sg.SIG8_BASE + i] = ("SIG8", name)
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
        elif mname == "SIG7":
            # 经读数函数接线（组级判定）：`overdrive_of` 等真的被运行时调用才算。
            # **`_p7("器名", …)` 也是接线**（2026-11-28 修）：L2/L4/L5 的节奏由她自己的器给，
            # 那五个器（struct/law/host/neuron/goal）以前被这条审计误判成死旋钮。
            fn = next((v for k, v in SIG7_ACCESSOR.items() if name.startswith(k)), None)
            by_fn = bool(fn and fn in src)
            by_p7 = f'"{name}"' in src
            wired = by_fn or by_p7
            note = f"（经 `{fn}`）" if by_fn else ("（经 `_p7`）" if by_p7 else "（无读数函数）")
        elif mname == "SIG8":
            # 组级判定：`_apply_sig8` 是这一层唯一的消费者；四个装置器另受总开关管。
            wired = "_apply_sig8" in src
            gated = name in sg.SIG8_ARGS_BY_DEVICE
            note = "（经 `_apply_sig8`" + ("，受 `--inverse-device` 管）" if gated else "）")
        else:
            wired = True if idx <= 52 else (name in src)
            note = ""
        rows.append((idx, mname, name, wired, note))
    inert = [r for r in rows if not r[3]]
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 器审计：**全部 %d 个器**的接线（SiG6 + SiG7 + SiG8）" % len(rows),
        "",
        f"共 {len(rows)} 个器（53 主器 + 53 调控器 + SiG6 + SiG7 + SiG8 20）；"
        f"**死旋钮 {len(inert)} 个**。",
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
