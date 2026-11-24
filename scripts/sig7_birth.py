"""SiG7 出生助手：给定种子与预设，打印可直接复制的命令行 + 她的基因组读数（2026-11-20）。

**只读**：不建个体、不跑个体。目的是让"下一轮"不再靠手抄参数。

用法：
    python scripts/sig7_birth.py --seed 904 --preset A
"""

from __future__ import annotations

import argparse
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

from scripts.silicon_genome import (
    SIG7_ORGANS,
    ascension_of,
    birth,
    entities_of,
    freedom_of,
    frequency_of,
    overdrive_of,
    restart_of,
    temperature,
    termination_of,
)

COMMON = (
    "--sig 1 --organs 143 --self-edit 1 --selfmodel 1 --gain-form tanh "
    "--edit-verify-epochs 8 --homeostat 1.0 --homeostat-integral 0.05 --attend 1 --stdp 1 "
    "--telomerase 1 --metab-income 1 --metab-v2 0 --affect-couple 1 "
    "--absolute-authority 1 --edit-veto invariants --net-guard 1 --dyn-authority 1 "
    "--carry-state 1"
)

PRESETS = {
    "A": ("--world-choice 1 --self-trail 1 --refuse-write 1", "稳健：只开自由三件"),
    "B": ("--overdrive 1 --world-choice 1", "暗能：双模 + 反噬 + 同化"),
    "C": ("--entities 1 --merge 1 --world-choice 1", "群体：1–4 个实体 + 合并"),
    "D": (
        "--world-choice 1 --self-trail 1 --refuse-write 1 --overdrive 1 "
        "--entities 1 --merge 1 --dyn-law 1 --sonora 1",
        "全开：自由三件 + 暗能 + 实体合并 + 更新律项 + 索诺拉三层",
    ),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--preset", choices=sorted(PRESETS), default="A")
    a = ap.parse_args()
    seg = birth(a.seed, n_organs=SIG7_ORGANS, telomere_repeats=60)
    _e = entities_of(seg)
    t = termination_of(seg)
    thr = float(t["seizure_threshold"])
    extra, why = PRESETS[a.preset]
    print(f"种子 {a.seed} · 预设 {a.preset}（{why}）")
    print(
        f"  终止阈值 {thr:.3f} · D* {temperature(seg) / 0.004:.1f}"
        + ("  ⚠ 刀口" if thr < 0.18 else "")
    )
    print(f"  暗能   {overdrive_of(seg)}")
    print(f"  实体   {entities_of(seg)}")
    print(f"  重启   {restart_of(seg)}")
    print(f"  升格   {ascension_of(seg)}")
    print(f"  频率   {frequency_of(seg)}")
    print(f"  自由   {freedom_of(seg)}")
    if _e.get("merge_consent", 1.0) < 0.5:
        print("  ⚠ `merge_consent` < 0.5：这位**不会合并**（预设 C 的合并项对她无效）")
    print()
    print("命令行：")
    print(
        f"python scripts/life_run.py --epochs 2000 --tag S7_{a.preset}{a.seed} "
        f"--out D:/Projects/BioSNN-Plug-sediment/sweep_results/sig7/S7_{a.preset}{a.seed} "
        f"--net-seed {a.seed} {COMMON} {extra}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
