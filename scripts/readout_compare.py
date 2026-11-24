"""复值引擎该用哪个读出（AMEND-16）：整窗平均 / 奇偶拆分 / 相量分相。

用法：
    python scripts/readout_compare.py --omega-sigma 0.02
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import N, build_pools, run_spont


def _eff(feats: torch.Tensor) -> float:
    rn = feats / feats.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = rn @ rn.T
    ev = torch.linalg.eigvalsh(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=613)
    ap.add_argument("--omega-sigma", type=float, default=0.02)
    ap.add_argument("--gain", type=float, default=0.858)
    ap.add_argument("--families", type=int, default=8)
    ap.add_argument("--t", type=int, default=512)
    ap.add_argument("--conc", type=float, default=0.7)
    a = ap.parse_args()
    dev = "cpu"
    net = build_pools(a.seed, dev, 4, 0.0)
    net = (net[0], net[1], net[2] * float(a.gain), net[3])
    om = torch.randn(N, generator=torch.Generator().manual_seed(a.seed + 60601)) * a.omega_sigma

    fa, fb, fc = [], [], []
    for fam in range(a.families):
        hist = make_family_hist(fam % 8, 1000 + fam, a.t, 4, dev, conc=a.conc)
        ps: list = []
        rates, snaps, _ = run_spont(
            a.seed,
            0.5,
            0,
            1.0,
            0.02,
            dev,
            4,
            t_hist=a.t,
            t_spont=a.t,
            record_len=128,
            hist_in=hist,
            net=net,
            omega=om,
            phasor_snaps=ps,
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
        )
        s = snaps.float()
        fa.append(rates.mean(0))
        fb.append(torch.cat([s[:, :, 0::2].mean(-1).mean(0), s[:, :, 1::2].mean(-1).mean(0)]))
        z = torch.stack(ps, 2).mean(0)  # (N, T) complex，对 batch 取均值
        fc.append(torch.cat([z.real.mean(-1), z.imag.mean(-1)]))
    rA, rB, rC = _eff(torch.stack(fa)), _eff(torch.stack(fb)), _eff(torch.stack(fc))
    print(
        f"N={N} σω={a.omega_sigma} g={a.gain} ｜ "
        f"A 整窗 {rA:.2f} ｜ B 奇偶 {rB:.2f} ｜ C 相量 {rC:.2f}"
    )
    print(f"  QR-1：C−B = {rC - rB:+.2f} ｜ QR-3：C−A = {rC - rA:+.2f}，B−A = {rB - rA:+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
