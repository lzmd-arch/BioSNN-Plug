"""d′ 秩：把"响不响"从"分不分得开"里剥掉（AMEND-34）。

每个条件跑 K 次（换历史种子）→ 逐神经元白化 → 有效秩。
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import N, build_pools, run_spont


def _eff(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("complex", "real2n"), default="complex")
    ap.add_argument("--seed", type=int, default=613)
    ap.add_argument("--K", type=int, default=6, help="每个条件的重复次数")
    ap.add_argument("--f", type=float, default=0.0, help="ω=0 的比例（组合臂）")
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--t", type=int, default=384)
    ap.add_argument(
        "--bootstrap", type=int, default=0, help="DP-0：自助重采样次数（估 d′-秩 的 SD）"
    )
    a = ap.parse_args()
    dev = "cpu"
    net = build_pools(a.seed, dev, 4, 0.0)
    T = a.t
    tt = torch.arange(T, dtype=torch.float32)
    v = torch.randn(N, generator=torch.Generator().manual_seed(a.seed + 4242)) / (N**0.5)
    om = torch.randn(N, generator=torch.Generator().manual_seed(a.seed + 60601)) * 0.02
    if a.f > 0:
        perm = torch.randperm(N, generator=torch.Generator().manual_seed(a.seed + 777))
        om = om.clone()
        om[perm[: int(round(a.f * N))]] = 0.0

    mus, sds, REPS = [], [], []
    for k in range(4):
        reps = []
        for r in range(a.K):
            th = 2 * math.pi * 0.04 * tt + k * math.pi / 2
            hist = make_family_hist(0, 5000 + 137 * r, T, 4, dev, conc=0.7)
            if a.arm == "complex":
                rr, _, _ = run_spont(
                    a.seed,
                    0.5,
                    0,
                    1.0,
                    0.02,
                    dev,
                    4,
                    t_hist=T,
                    t_spont=T,
                    record_len=64,
                    hist_in=hist,
                    net=net,
                    theta=a.theta,
                    g_local=0.0,
                    g_field=1.0,
                    field_radius=8.0,
                    inh_frac=0.0,
                    hetero_tau=0.0,
                    stdp=0.0,
                    field_modes=1,
                    field_mode_gain=1.0,
                    slow_frac=0.0,
                    eta_gain=-1.0,
                    omega=om,
                    input_phase=th.unsqueeze(0).expand(4, T).contiguous(),
                )
            else:
                half = N // 2
                seq = torch.zeros((4, N, T), dtype=torch.float32)
                seq[:, :half, :] = torch.outer(v[:half], torch.cos(th)).unsqueeze(0)
                seq[:, half:, :] = torch.outer(v[half:], torch.sin(th)).unsqueeze(0)
                rr, _, _ = run_spont(
                    a.seed,
                    0.5,
                    0,
                    0.0,
                    0.02,
                    dev,
                    4,
                    t_hist=T,
                    t_spont=T,
                    record_len=64,
                    hist_in=hist,
                    net=net,
                    theta=a.theta,
                    g_local=0.0,
                    g_field=1.0,
                    field_radius=8.0,
                    inh_frac=0.0,
                    hetero_tau=0.0,
                    stdp=0.0,
                    field_modes=1,
                    field_mode_gain=1.0,
                    slow_frac=0.0,
                    eta_gain=-1.0,
                    cur_add_seq=seq,
                )
            reps.append(rr.mean(0))
        R = torch.stack(reps)
        REPS.append(R)
        mus.append(R.mean(0))
        sds.append(R.std(0))
    M = torch.stack(mus)  # (4, N)
    S = torch.stack(sds)  # (4, N)
    sig = torch.sqrt((S * S).mean(0)).clamp(min=1e-6)
    Z = (M - M.mean(0, keepdim=True)) / sig.unsqueeze(0)
    print(
        f"{a.arm:>8} f={a.f:.2f} seed={a.seed} K={a.K} theta={a.theta}  "
        f"d′-秩 {_eff(Z):.2f} ｜ 平均发放 {float(torch.stack(mus).mean()):.4f}"
    )
    if a.bootstrap > 0:
        g = torch.Generator().manual_seed(12345)
        vals = []
        for _ in range(a.bootstrap):
            mus_b, sds_b = [], []
            for R in REPS:
                idx = torch.randint(0, R.shape[0], (R.shape[0],), generator=g)
                Rb = R[idx]
                mus_b.append(Rb.mean(0))
                sds_b.append(Rb.std(0))
            Mb, Sb = torch.stack(mus_b), torch.stack(sds_b)
            sb = torch.sqrt((Sb * Sb).mean(0)).clamp(min=1e-6)
            Zb = (Mb - Mb.mean(0, keepdim=True)) / sb.unsqueeze(0)
            vals.append(_eff(Zb))
        v = torch.tensor(vals)
        print(
            f"  DP-0 自助：均值 {float(v.mean()):.2f}  SD {float(v.std()):.2f}  "
            f"5–95% [{float(v.quantile(0.05)):.2f}, {float(v.quantile(0.95)):.2f}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
