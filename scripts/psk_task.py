"""真 PSK 任务（AMEND-29/31）：标签是相位扇区；实值基线给正交第二通道。

用法：
    SIG_LATTICE=32 python scripts/psk_task.py --arm complex  [--target-fire 0.10]
    SIG_LATTICE=45 python scripts/psk_task.py --arm real2n   [--target-fire 0.10]
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.m6_pools import N, build_pools, run_spont


def _eff(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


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
    ap.add_argument("--target-fire", type=float, default=None, help="二分 θ 把平均发放钉到它")
    ap.add_argument("--tol", type=float, default=0.005)
    ap.add_argument("--phasor-norm", type=int, default=0, help="0=|z|（现行）；1=|x|（AMEND-34）")
    ap.add_argument(
        "--omega-zero-frac",
        type=float,
        default=0.0,
        help="组合引擎：这个比例的神经元 ω=0（AMEND-33）",
    )
    ap.add_argument(
        "--drive-gain",
        type=float,
        default=None,
        help="给定则用它当驱动幅度（双臂通用；与 --target-fire 连用时二分它）",
    )
    a = ap.parse_args()
    dev = "cpu"
    net = build_pools(a.seed, dev, 4, 0.0)
    T = a.t
    tt = torch.arange(T, dtype=torch.float32)
    v = torch.randn(N, generator=torch.Generator().manual_seed(a.seed + 4242)) / (N**0.5)
    om = torch.randn(N, generator=torch.Generator().manual_seed(a.seed + 60601)) * 0.02
    if a.omega_zero_frac > 0.0:
        perm = torch.randperm(N, generator=torch.Generator().manual_seed(a.seed + 777))
        k = int(round(a.omega_zero_frac * N))
        om = om.clone()
        om[perm[:k]] = 0.0

    def run_all(theta_val: float, dg: float = 1.0):
        feats, fires = [], []
        for k in range(4):
            th = 2 * math.pi * a.f * tt + k * math.pi / 2
            if a.arm == "complex":
                hist = torch.zeros((4, T), dtype=torch.long)
                r, s, _ = run_spont(
                    a.seed,
                    0.5,
                    0,
                    dg,
                    0.02,
                    dev,
                    4,
                    t_hist=T,
                    t_spont=T,
                    record_len=128,
                    hist_in=hist,
                    net=net,
                    theta=theta_val,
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
                    omega=om,
                    input_phase=th.unsqueeze(0).expand(4, T).contiguous(),
                    phasor_norm=int(a.phasor_norm),
                )
            else:
                half = N // 2
                seq = torch.zeros((4, N, T), dtype=torch.float32)
                seq[:, :half, :] = torch.outer(v[:half] * dg, torch.cos(th)).unsqueeze(0)
                seq[:, half:, :] = torch.outer(v[half:] * dg, torch.sin(th)).unsqueeze(0)
                hist = torch.zeros((4, T), dtype=torch.long)
                r, s, _ = run_spont(
                    a.seed,
                    0.5,
                    0,
                    0.0,
                    0.02,
                    dev,
                    4,
                    t_hist=T,
                    t_spont=T,
                    record_len=128,
                    hist_in=hist,
                    net=net,
                    theta=theta_val,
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
                    cur_add_seq=seq,
                )
            feats.append(_par(s))
            fires.append(float(r.mean()))
        return feats, fires

    if a.target_fire is None:
        feats, fires = run_all(a.theta, a.drive_gain or 1.0)
        th_used = a.theta
        dg_used = a.drive_gain or 1.0
    else:
        # **AMEND-32**：给 --drive-gain 时二分它（驱动幅度），否则二分 θ
        lo, hi = 0.05, 8.0
        cur_v = a.drive_gain if a.drive_gain is not None else 1.0
        best = None
        for _ in range(9):
            if a.drive_gain is not None:
                feats, fires = run_all(a.theta, cur_v)
            else:
                feats, fires = run_all(cur_v, 1.0)
            mf = sum(fires) / len(fires)
            cand = (mf, cur_v, feats, fires)
            if best is None or abs(mf - a.target_fire) < abs(best[0] - a.target_fire):
                best = cand
            if abs(mf - a.target_fire) <= a.tol:
                break
            if mf < a.target_fire:
                lo = cur_v
            else:
                hi = cur_v
            cur_v = 0.5 * (lo + hi)
        _, cur_v, feats, fires = best
        th_used, dg_used = (a.theta, cur_v) if a.drive_gain is not None else (cur_v, 1.0)

    print(
        f"{a.arm:>8}  pn={a.phasor_norm} f={a.omega_zero_frac:.2f}  N={N}  θ={th_used:.3f} dg={dg_used:.3f}  φ-秩 {_eff(torch.stack(feats)):.2f}  "
        f"发放 {min(fires):.4f}-{max(fires):.4f}（均 {sum(fires) / len(fires):.4f}）"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
