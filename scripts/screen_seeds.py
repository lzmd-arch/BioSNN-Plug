"""出生前选种：种子的终止阈值、最优维数与工具门（2026-11-20）。

**为什么需要它**：P2（种子 47）与 E0/E1（种子 31，新调控下）都在纪元 2–3 被自己的终止器结束——
阈值贴着发放带（0.10–0.17 vs 发放 0.11）。这不是机制结果，是**选种失败**。
本脚本在出生前把每颗种子的关键量打出来，并标出"刀口"。

输出列：seed / 阈值 / break_strength / D* / 工具胃口 / 信任 / 访问政策 / 体型 / 标记。
刀口判据（写死）：阈值 < 0.18（发放带 0.01–0.20 的下半段）⇒ `knife`。

用法：
    python scripts/screen_seeds.py --seeds 0-199
    python scripts/screen_seeds.py --seeds 188
"""

from __future__ import annotations

import argparse
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

from scripts.silicon_genome import (
    SIG7_ORGANS,
    birth,
    calibration_of,
    refractory_of,
    sig6_of,
    temperature,
    termination_of,
    tools_of,
)

K_DIM = 0.004  # 与生命环里的 K_DIM 同值（law=rate）


def row(seed: int) -> tuple:
    # **必须按最新一代出生**（2026-11-21）：器数 <149 时 `refractory_of` 返回 None，
    # 而 T 正是决定她落在哪一支的东西。阈值在早期器官里，不随器数变。
    seg = birth(seed, n_organs=SIG7_ORGANS, telomere_repeats=60)
    t = termination_of(seg)
    to = tools_of(seg) or {}
    s6 = sig6_of(seg) or {}
    cal = calibration_of(seg) or {}
    rf = refractory_of(seg) or {}
    t_ref = float(rf.get("T", 0.0))
    cap = (1.0 / t_ref) if t_ref > 0 else 0.0
    thr = float(t["seizure_threshold"])
    flags = []
    if thr < 0.18:
        flags.append("knife")
    if t_ref > 0 and abs(t_ref - 1.0) < 0.05:
        flags.append("switch")  # 站在双稳开关上，支靠运气
    if t_ref > 0 and thr > cap:
        flags.append("no_trip")  # 上限 1/T 低于她的终止阈值 ⇒ 永远不会因饱和自尽
    return (
        seed,
        round(thr, 3),
        round(float(t["break_strength"]), 2),
        round(float(temperature(seg)) / K_DIM, 1),
        round(float(to.get("tool_appetite", 0.0)), 2),
        round(float(to.get("tool_trust", 0.0)), 2),
        round(float(s6.get("access_policy", 0.0)), 2),
        round(float(cal.get("body_scale", 0.0)), 1),
        round(t_ref, 2),
        round(cap, 3),
        " ".join(flags),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-199", help="如 0-199 或 188")
    args = ap.parse_args()
    txt = args.seeds.strip()
    if "," in txt:
        seeds = [int(x) for x in txt.split(",")]
    elif "-" in txt:
        a, b = txt.split("-")
        seeds = range(int(a), int(b) + 1)
    else:
        seeds = [int(txt)]
    print(
        f"{'seed':>4} {'thr':>6} {'break':>6} {'D*':>5} {'appetite':>9} {'trust':>6} "
        f"{'policy':>7} {'body':>6} {'T':>5} {'1/T':>6}  flag"
    )
    for s in seeds:
        r = row(s)
        print(
            f"{r[0]:>4} {r[1]:>6} {r[2]:>6} {r[3]:>5} {r[4]:>9} {r[5]:>6} {r[6]:>7} {r[7]:>6} "
            f"{r[8]:>5} {r[9]:>6}  {r[10]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
