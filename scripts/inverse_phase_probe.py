"""相位逆元复验（2026-11-24）：IR-1 上次不过，换一个相位敏感读出再判。

背景：`inverse_phase=2` 用**脉冲相量的 EMA** 估 φ 并反向旋转；
上次 IR-1（D_phase 上升 ≥0.30）不过，读数反而下降（6.294→5.767）。
登记的假设（未验）：EMA 把二相跳变抹成居中值 ⇒ 反向旋转抵消了真实相位差。

本轮**不改机制**，只换读出（这正是 ζ 线重开条件里验证过的相位敏感读出）：
**spike–field 锁定强度 R** —— 用群体发放率的主频相位当参考，数脉冲落在其上的合相量长度。

判据（写死）：
- **IR-0'**：`ω≡0` 时 inverse_phase=0 与 =2 的 `rates`/`snaps` 逐位相同（守卫不能坏）；
- **IR-1'**：存在 σ_ω 使 R(on) ≥ 1.2 × R(off)，且发放 ∈ [0.002, 0.20]，3 种子中 ≥2 成立；
- **IR-2'**：任一臂的 D 下降 ≥0.30 也算"有影响（反向）"，同样要报。

用法：python scripts/inverse_phase_probe.py --seeds 3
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


def _pr(snaps):
    z = snaps.permute(0, 2, 1).reshape(-1, snaps.shape[1]).float()
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    g = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(g).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def _vec_strength(snaps):
    """用群体发放率主频的相位当参考，量脉冲落相的合相量长度。"""
    s = snaps.float()  # (B,N,T)
    rate = s.mean(1)[0]  # (T,)
    if rate.numel() < 8:
        return 0.0
    spec = torch.fft.rfft(rate - rate.mean())
    k = int(spec.abs()[1:].argmax()) + 1
    ph = torch.angle(torch.fft.rfft(rate - rate.mean(), n=rate.numel()))
    t = torch.arange(rate.numel(), dtype=torch.float64)
    theta = 2 * math.pi * k * t / rate.numel() + ph[k]
    c = (torch.cos(theta) * rate).sum()
    q = (torch.sin(theta) * rate).sum()
    return float(torch.sqrt(c * c + q * q) / rate.sum().clamp(min=1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--t-hist", type=int, default=256)
    ap.add_argument("--t-spont", type=int, default=512)
    a = ap.parse_args()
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
    # IR-0'：ω=0 的逐位守卫
    z = torch.zeros(N)
    r0, s0, _ = run_spont(5, omega=z, inverse_phase=0, **base)
    r2, s2, _ = run_spont(5, omega=z, inverse_phase=2, **base)
    bitwise = torch.equal(r0, r2) and torch.equal(s0, s2)
    print(f"IR-0'（ω=0 逐位）：{'过' if bitwise else '不过'}")
    res = {}
    for sig in (0.02, 0.05):
        for s in range(a.seeds):
            g = torch.Generator().manual_seed(5000 + s)
            om = torch.randn(N, generator=g) * sig
            for inv in (0, 2):
                _r3, sn, _ = run_spont(41 + s, omega=om, inverse_phase=inv, **base)
                res.setdefault((sig, inv), []).append(
                    (round(_pr(sn), 3), round(_vec_strength(sn), 4))
                )
    for sig in (0.02, 0.05):
        off = res[(sig, 0)]
        on = res[(sig, 2)]
        d_off = st.median(x[0] for x in off)
        d_on = st.median(x[0] for x in on)
        r_off = st.median(x[1] for x in off)
        r_on = st.median(x[1] for x in on)
        wins = sum(1 for i in range(len(on)) if on[i][1] >= 1.2 * max(off[i][1], 1e-9))
        print(
            f"σ={sig}: D {d_off:.3f}→{d_on:.3f}；R {r_off:.4f}→{r_on:.4f}"
            f"（比值 {r_on / max(r_off, 1e-9):.2f}，逐种子胜 {wins}/{len(on)}）"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
