"""空间相关的 ω：`ω_i = σ_ω·(α·smooth(ξ)_i + √(1−α²)·ξ_i)`（W-1..W-4）。

α=0 ⇒ 现状（独立噪声，相位不相干）；α=1 ⇒ 只留平滑成分（可能退化为可规范掉的全局相位）。

用法：
    python scripts/omega_corr.py
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F  # noqa: N812

from scripts.hist_families import make_family_hist
from scripts.m6_pools import L, N, build_pools, run_spont


def make_omega(seed: int, sigma: float, alpha: float, passes: int) -> torch.Tensor:
    """构造空间相关的 ω。平滑成分先归一化到单位方差，α 才真的是"混合比例"。"""
    g = torch.Generator().manual_seed(seed + 60601)
    xi = torch.randn(N, generator=g).reshape(1, 1, L, L)
    k = torch.ones(1, 1, 3, 3) / 9.0
    f = xi
    for _ in range(passes):
        f = F.conv2d(F.pad(f, (1, 1, 1, 1), mode="circular"), k)
    f = (f - f.mean()) / f.std().clamp(min=1e-9)
    xi = (xi - xi.mean()) / xi.std().clamp(min=1e-9)
    mix = alpha * f + (1.0 - alpha**2) ** 0.5 * xi
    return (mix.reshape(-1) * sigma).to("cpu")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=613)
    ap.add_argument("--omega-sigma", type=float, default=0.02)
    ap.add_argument("--theta", type=float, default=0.02)
    ap.add_argument("--g-local", type=float, default=1.0)
    ap.add_argument("--passes", type=int, default=10)
    ap.add_argument("--alphas", type=str, default="0,0.3,0.6,0.85,0.95,1.0")
    ap.add_argument("--families", type=int, default=4)
    a = ap.parse_args()
    dev = "cpu"
    net = build_pools(a.seed, dev, 4, 0.0)
    idx = torch.arange(N)
    x, y = idx % L, idx // L
    right = (x + 1) % L + y * L
    down = x + ((y + 1) % L) * L

    def wrap(d):
        return (d + torch.pi) % (2 * torch.pi) - torch.pi

    print(f"{'α':>5} {'发放':>8} {'1-|空间平均相量|':>16} {'右邻差方差':>10} {'下邻':>8}")
    for al in [float(t) for t in a.alphas.split(",") if t.strip()]:
        om = make_omega(a.seed, a.omega_sigma, al, a.passes)
        hist = make_family_hist(0, 1000, 512, a.families, dev, conc=0.7)
        ps: list = []
        rates, _, _ = run_spont(
            a.seed,
            0.5,
            0,
            1.0,
            0.02,
            dev,
            4,
            t_hist=512,
            t_spont=512,
            record_len=64,
            hist_in=hist,
            net=net,
            omega=om,
            theta=a.theta,
            g_local=a.g_local,
            g_field=1.0,
            field_radius=8.0,
            inh_frac=0.0,
            hetero_tau=0.0,
            stdp=0.0,
            field_modes=1,
            field_mode_gain=1.0,
            slow_frac=0.0,
            eta_gain=-1.0,
            phasor_snaps=ps,
        )
        p = torch.stack(ps, 2).mean(0)  # (N,T)
        amp = p.abs()
        unit = p / amp.clamp(min=1e-9)
        spatial = float(1.0 - unit.mean(0).abs().mean())
        ph = torch.angle(p)
        ok = amp > 1e-3
        okr = ok & ok[right]
        okd = ok & ok[down]
        vr = float((wrap(ph[right] - ph) ** 2 * okr).sum() / okr.sum().clamp(min=1))
        vd = float((wrap(ph[down] - ph) ** 2 * okd).sum() / okd.sum().clamp(min=1))
        print(
            f"{al:>5} {float(rates.mean()):>8.4f} {spatial:>16.4f} {vr:>10.4f} {vd:>8.4f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
