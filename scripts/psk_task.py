"""真 PSK 任务（AMEND-29）：标签是相位扇区；实值基线给正交第二通道。

用法：
    SIG_LATTICE=32 python scripts/psk_task.py --arm complex
    SIG_LATTICE=44 python scripts/psk_task.py --arm real2n
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.m6_pools import N, T_SPONT, build_pools, run_spont


def _eff(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev ** 2).sum()), 1e-24))


def _par(snaps: torch.Tensor) -> torch.Tensor:
    z = snaps.float()
    return torch.cat([z[:, :, 0::2].mean(-1).mean(0), z[:, :, 1::2].mean(-1).mean(0)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("complex", "real2n"), required=True)
    ap.add_argument("--seed", type=int, default=613)
    ap.add_argument("--f", type=float, default=0.04)
    ap.add_argument("--t", type=int, default=512)
    ap.add_argument("--g-local", type=float, default=0.0)
    ap.add_argument("--theta", type=float, default=0.5)
    a = ap.parse_args()
    dev = "cpu"
    net = build_pools(a.seed, dev, 4, 0.0)
    T = a.t
    tt = torch.arange(T, dtype=torch.float32)
    g = torch.Generator().manual_seed(a.seed + 4242)
    v = torch.randn(N, generator=g) / (N**0.5)
    om = torch.randn(N, generator=torch.Generator().manual_seed(a.seed + 60601)) * 0.02

    feats, fires = [], []
    for k in range(4):
        phi = k * math.pi / 2
        th = 2 * math.pi * a.f * tt + phi           # (T,)
        if a.arm == "complex":
            ph = th.unsqueeze(0).expand(4, T).contiguous()
            hist = torch.zeros((4, T), dtype=torch.long)   # 令牌恒为 0
            r, s, _ = run_spont(
                a.seed, 0.5, 0, 1.0, 0.02, dev, 4,
                t_hist=T, t_spont=T, record_len=128, hist_in=hist, net=net,
                theta=a.theta, g_local=a.g_local, g_field=1.0, field_radius=8.0,
                inh_frac=0.0, hetero_tau=0.0, stdp=0.0, field_modes=1,
                field_mode_gain=1.0, slow_frac=0.0, eta_gain=-1.0, input_phase=ph, omega=om,
            )
        else:
            half = N // 2
            seq = torch.zeros((4, N, T), dtype=torch.float32)
            seq[:, :half, :] = torch.outer(v[:half], torch.cos(th)).unsqueeze(0)
            seq[:, half:, :] = torch.outer(v[half:], torch.sin(th)).unsqueeze(0)
            hist = torch.zeros((4, T), dtype=torch.long)
            r, s, _ = run_spont(
                a.seed, 0.5, 0, 0.0, 0.02, dev, 4,      # scale=0：w_in 通道关掉
                t_hist=T, t_spont=T, record_len=128, hist_in=hist, net=net,
                theta=a.theta, g_local=a.g_local, g_field=1.0, field_radius=8.0,
                inh_frac=0.0, hetero_tau=0.0, stdp=0.0, field_modes=1,
                field_mode_gain=1.0, slow_frac=0.0, eta_gain=-1.0, cur_add_seq=seq,
            )
        feats.append(_par(s))
        fires.append(float(r.mean()))
    print(
        f"{a.arm:>8}  N={N}  φ-秩 {_eff(torch.stack(feats)):.2f}  "
        f"发放 {min(fires):.4f}–{max(fires):.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
