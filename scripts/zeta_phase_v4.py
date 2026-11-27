"""ζ 线重开条件之一：**用复值引擎的场相位做相位敏感读出**（2026-11-24）。

前面的四次构造全部用标量读出（D/谱熵/自相关寿命），而这条线预注册的重开条件
就是"换相位敏感读出"。这里用最直接的一个：**spike–field 相位锁定强度（向量强度 R）**——
把驱动写成一个相位序列 θ_t，数每个脉冲落在 θ_t 上的相量平均长度。

三臂只差**相位事件的时刻**：ζ 零点展开间隙 / 泊松 / 等距；事件数、幅度、载波全同。

判据（写死）：任一臂上 zeta 的 R ≥ 两个对照的 1.2 倍，且 3 个种子里 ≥2 个成立 ⇒ 有影响；
反向（≤0.8 倍）⇒ 反向影响；都不成立 ⇒ 无可测影响，ζ 线维持关闭。

用法：python scripts/zeta_phase_v4.py --seeds 3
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
from scripts.zeta_drive_v2 import _gue_gaps, _zeros


def phase_seq(times, n):
    """相位在每个事件时刻前进 π；返回 (1, n) 的相位序列。"""
    ph = torch.zeros(n, dtype=torch.float64)
    cur = 0.0
    ts = set(times)
    for t in range(n):
        if t in ts:
            cur += math.pi
        ph[t] = cur
    return ph.unsqueeze(0).float()


def vector_strength(snaps, ph):
    """s = (B,N,T) 脉冲；ph = (1,T') 相位。**只取记录窗口的最后 T 个相位**对齐。"""
    s = snaps.float()
    ph = ph[:, -s.shape[-1] :]
    c = (torch.cos(ph) * s).sum(-1)
    q = (torch.sin(ph) * s).sum(-1)
    tot = s.sum(-1).clamp(min=1e-9)
    r = torch.sqrt(c**2 + q**2) / tot
    return float(r.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--t-hist", type=int, default=256)
    ap.add_argument("--t-spont", type=int, default=512)
    a = ap.parse_args()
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
    _r, snaps0, _ = run_spont(1, **base)
    N = snaps0.shape[1]
    omega = torch.full((N,), 0.05)
    gaps_z = _gue_gaps(_zeros(65))

    def ev(gaps):
        acc, out = 0.0, []
        for g in gaps:
            acc += g
            out.append(acc)
        span = out[-1]
        return sorted({max(0, min(n - 1, int(t / span * (n - 1)))) for t in out})

    res = {}
    for s in range(a.seeds):
        rng = torch.Generator().manual_seed(4000 + s)
        gp = (-torch.log(1.0 - torch.rand(len(gaps_z), generator=rng))).tolist()
        gu = [sum(gaps_z) / len(gaps_z)] * len(gaps_z)
        for name, g in (("zeros", gaps_z), ("poisson", gp), ("uniform", gu)):
            ph = phase_seq(ev(g), n)
            _r2, snaps, _ = run_spont(31 + s, omega=omega, input_phase=ph, **base)
            res.setdefault(name, []).append(round(vector_strength(snaps, ph), 4))
    for k in ("zeros", "poisson", "uniform"):
        print(f"  {k:8s} 向量强度 {res[k]} 中位 {st.median(res[k]):.4f}")
    z = res["zeros"]
    p_ = res["poisson"]
    u = res["uniform"]
    wins = sum(1 for i in range(len(z)) if z[i] >= 1.2 * max(p_[i], u[i], 1e-12))
    rev = sum(1 for i in range(len(z)) if z[i] <= 0.8 * min(p_[i], u[i], 1e-12))
    print(
        f"判据：zeros/poisson={st.median(z) / max(st.median(p_), 1e-12):.2f} "
        f"/uniform={st.median(z) / max(st.median(u), 1e-12):.2f}  胜 {wins}/{len(z)} 反向 {rev}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
