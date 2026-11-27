"""ζ 零点当驱动 · v3（2026-11-24）：两个新方向。

v1/v2 都是**幅度叠加**的宽带驱动，结论两次为负（v2 在正确展开下仍是 0.74–0.85，方向相反）。
v3 换两条路，各自与对照比：

**A. 稀疏事件序列**（让间隔统计真正进动力学，而不是被 64 个正弦平均掉）：
   impulses at event times derived from unfolded zero gaps vs Poisson gaps vs uniform grid.

**B. 相位结构（PSK）**：单个载波，**相位**在零点给出的事件时刻翻转，幅度不变——
   这是"相位携带结构"的最小实现（不需要复值引擎）。

判据（写死，跑完不改）：在任一读出（D / 谱熵 / 自相关寿命）上，
`zeros` 同时 ≥ 两个对照的 1.2 倍，且 3 个种子里 ≥2 个成立 ⇒ 记"该方向有影响"；
相反方向（≤0.8 倍）成立 ⇒ 记"反向影响"；都不成立 ⇒ "无可测影响"。

用法：python scripts/zeta_drive_v3.py --seeds 3 --amp 0.35
"""

from __future__ import annotations

import argparse
import math
import pathlib
import statistics as st
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import torch

from scripts.m6_pools import run_spont
from scripts.zeta_drive_v2 import _acf_life, _gue_gaps, _pr, _spec_ent, _zeros


def event_times(gaps, n):
    """把间隙累积并缩放到 [0, n)；返回整数时刻（去重）。"""
    acc, out = 0.0, []
    for g in gaps:
        acc += g
        out.append(acc)
    span = out[-1] if out else 1.0
    return sorted({max(0, min(n - 1, int(t / span * (n - 1)))) for t in out})


def impulse_signal(times, n, amp):
    s = torch.zeros(n, dtype=torch.float64)
    for t in times:
        s[t] += amp
    return s.float()


def psk_signal(times, n, amp, f0=0.05):
    tt = torch.arange(n, dtype=torch.float64)
    ph = torch.zeros(n, dtype=torch.float64)
    cur = 0.0
    ts = set(times)
    for t in range(n):
        if t in ts:
            cur += math.pi
        ph[t] = cur
    return (amp * torch.sin(2 * math.pi * f0 * tt + ph)).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--amp", type=float, default=0.35)
    ap.add_argument("--t-hist", type=int, default=256)
    ap.add_argument("--t-spont", type=int, default=512)
    ap.add_argument("--families", default="sparse,psk")
    ap.add_argument("--win-ratio", type=float, default=1.2)
    ap.add_argument("--min-wins", type=int, default=2)
    a = ap.parse_args()
    zs = _zeros(65)
    gaps_z = _gue_gaps(zs)
    n = a.t_hist + a.t_spont
    base = {
        "alpha": 0.5,
        "hist_seed": 0,
        "scale": 1.0,
        "p": 0.02,
        "dev": "cpu",
        "t_hist": a.t_hist,
        "t_spont": a.t_spont,
        "record_len": 128,
    }
    res = {}
    for s in range(a.seeds):
        rng = torch.Generator().manual_seed(3000 + s)
        gaps_p = (-torch.log(1.0 - torch.rand(len(gaps_z), generator=rng))).tolist()
        gaps_u = [sum(gaps_z) / len(gaps_z)] * len(gaps_z)
        t_z, t_p, t_u = (event_times(g, n) for g in (gaps_z, gaps_p, gaps_u))
        for fam, mk in (
            (f, impulse_signal if f == "sparse" else psk_signal)
            for f in [x.strip() for x in a.families.split(",") if x.strip()]
        ):
            for name, times in (("zeros", t_z), ("poisson", t_p), ("uniform", t_u)):
                sig = mk(times, n, a.amp)
                _r, snaps, _ = run_spont(21 + s, drive_signal=sig, **base)
                res.setdefault((fam, name), []).append(
                    (round(_pr(snaps), 3), round(_spec_ent(snaps), 3), round(_acf_life(snaps), 1))
                )
    print("族 臂  D / 谱熵 / 自相关寿命（中位）")
    fams = [f.strip() for f in a.families.split(",") if f.strip()]
    for fam in fams:
        for name in ("zeros", "poisson", "uniform"):
            v = res[(fam, name)]
            print(
                f"  {fam:6s} {name:8s} D={st.median(x[0] for x in v):.3f} "
                f"H={st.median(x[1] for x in v):.3f} L={st.median(x[2] for x in v):.1f}"
            )
    print("\n判据核对")
    for fam in fams:
        for idx, label in enumerate(("D", "H", "L")):
            z = [x[idx] for x in res[(fam, "zeros")]]
            p_ = [x[idx] for x in res[(fam, "poisson")]]
            u = [x[idx] for x in res[(fam, "uniform")]]
            wins = sum(1 for i in range(len(z)) if z[i] >= a.win_ratio * max(p_[i], u[i], 1e-9))
            rev = sum(
                1 for i in range(len(z)) if z[i] <= (2.0 - a.win_ratio) * min(p_[i], u[i], 1e-9)
            )
            print(
                f"  {fam:6s} {label}: zeros/poisson={st.median(z) / max(st.median(p_), 1e-9):.2f} "
                f"/uniform={st.median(z) / max(st.median(u), 1e-9):.2f}  胜 {wins}/{len(z)}（门槛 {a.win_ratio}×，需 ≥{a.min_wins}） 反向 {rev}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
