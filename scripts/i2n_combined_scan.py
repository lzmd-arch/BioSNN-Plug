"""I-2n 在组合引擎上的参数扫描（预注册：research/sel/prereg-i2n-combined.md）。

在探针里跑 14 个"虚拟纪元"（同 i2_arms 的口径，但带 omega），
再按四类读出中的发放类（单窗/多抽头）+ 三分类器测能力。

用法：python scripts/i2n_combined_scan.py --seed 613 --omega-sigma 0.02
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.capability_multi import loo_centroid, loo_kernel_acc, tap_rates
from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools, run_spont

torch.set_num_threads(1)

K = 4
N_FAM = 8


def train(net, seed: int, omega, eta_n: float, epochs: int, beta: float) -> float:
    """14 个虚拟纪元；返回权重相对变化的均值。"""
    w0 = net[2].clone()
    for ep in range(epochs):
        hist = make_family_hist(ep % N_FAM, 2000 + ep, 32, 4, "cpu", conc=0.7)
        run_spont(
            seed,
            0.5,
            0,
            1.0,
            0.02,
            "cpu",
            K,
            t_hist=32,
            t_spont=512,
            record_len=128,
            hist_in=hist,
            net=net,
            omega=omega,
            inverse_beta=beta,
            inverse_modes=4,
            inv_eta_n=eta_n,
        )
    return float((net[2] - w0).abs().mean() / net[2].abs().mean().clamp(min=1e-12))


def measure(net, seed: int, omega, trials: int, theta: float, taps: int = 4) -> dict:
    xs, ys = [], []
    for fam in range(N_FAM):
        for k in range(trials):
            hist = make_family_hist(fam, 5000 + fam * 1000 + k, 32, 4, "cpu", conc=0.7)
            _, snaps, _ = run_spont(
                seed,
                0.5,
                0,
                1.0,
                0.02,
                "cpu",
                K,
                t_hist=32,
                t_spont=512,
                record_len=128,
                hist_in=hist,
                net=net,
                theta=theta,
                omega=omega,
            )
            xs.append(tap_rates(snaps, taps))
            ys.append(fam)
    X = torch.stack(xs)
    y = torch.tensor(ys)
    Z = (X - X.mean(0)) / X.std(0).clamp(min=1e-6)
    Klin = Z @ Z.T
    d_lin = torch.diagonal(Klin).mean()
    d2 = torch.cdist(Z, Z) ** 2
    med = torch.median(d2[d2 > 0])
    Krbf = torch.exp(-d2 / med)
    return {
        "centroid": loo_centroid(Z, y),
        "ridge": loo_kernel_acc(Klin / d_lin, y, 0.1),
        "krr": loo_kernel_acc(Krbf, y, 1e-2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=613)
    ap.add_argument("--omega-sigma", type=float, default=0.02)
    ap.add_argument("--theta", type=float, default=0.08)
    ap.add_argument("--trials", type=int, default=6)
    ap.add_argument("--taps", type=int, default=4, help="与基线同口径（默认 4）")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--etas", default="0,2e-6,2e-5,2e-4,2e-3")
    a = ap.parse_args()
    g = torch.Generator().manual_seed(int(a.seed) + 60601)
    omega = torch.randn(1024, generator=g) * float(a.omega_sigma) if a.omega_sigma > 0 else None
    print("η_n       dw/w     centroid  ridge   krr")
    for eta in [float(x) for x in a.etas.split(",")]:
        net = build_pools(a.seed, "cpu", K, 0.0)
        dw = train(net, a.seed, omega, eta, a.epochs, 0.8)
        r = measure(net, a.seed, omega, a.trials, a.theta, a.taps)
        print(
            f"{eta:8.1e}  {dw:6.3f}   {r['centroid']:.3f}    {r['ridge']:.3f}   {r['krr']:.3f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
