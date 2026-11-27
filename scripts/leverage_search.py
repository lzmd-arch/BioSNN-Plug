"""找输入主导的工作点（AMEND-26）：扫 wrec 缩放，量 A-秩 / B-秩 / 发放。

用法：python scripts/leverage_search.py
"""

from __future__ import annotations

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
    ap.add_argument("--seed", type=int, default=613)
    ap.add_argument("--omega-sigma", type=float, default=0.02)
    ap.add_argument("--theta", type=float, default=0.02)
    ap.add_argument("--g-local", type=float, default=1.0)
    ap.add_argument("--scales", type=str, default="1,2,4,8,16,32,64")
    ap.add_argument("--mode", type=str, default="scale", choices=("scale", "wrec"))
    ap.add_argument("--t", type=int, default=512)
    a = ap.parse_args()
    dev = "cpu"
    base = build_pools(a.seed, dev, 4, 0.0)
    om = torch.randn(N, generator=torch.Generator().manual_seed(a.seed + 60601)) * a.omega_sigma
    kw = {
        "t_hist": a.t,
        "t_spont": a.t,
        "record_len": 64,
        "net": None,
        "omega": om,
        "theta": a.theta,
        "g_local": a.g_local,
        "g_field": 1.0,
        "field_radius": 8.0,
        "inh_frac": 0.0,
        "hetero_tau": 0.0,
        "stdp": 0.0,
        "field_modes": 1,
        "field_mode_gain": 1.0,
        "slow_frac": 0.0,
        "eta_gain": -1.0,
    }
    print(f"{'r':>6} {'发放':>8} {'A-秩':>6} {'B-秩':>6}  判定")
    for r in [float(x) for x in a.scales.split(",") if x.strip()]:
        if a.mode == "wrec":
            kw["net"] = (base[0], base[1], base[2] * r, base[3])
            _sc = 1.0
        else:
            kw["net"] = base
            _sc = float(r)  # **AMEND-27**：放大 w_in（引擎里 w_in = w_in * scale）
        # A-秩：8 个输入族，相位固定 0
        fa = []
        for fam in range(8):
            hist = make_family_hist(fam % 8, 1000 + fam, a.t, 4, dev, conc=0.7)
            rr, _, _ = run_spont(a.seed, 0.5, 0, _sc, 0.02, dev, 4, hist_in=hist, **kw)
            fa.append(rr.mean(0))
        fire = float(torch.stack(fa).mean())
        rA = _eff(torch.stack(fa))
        # B-秩：同一个输入族，8 个相位
        hist = make_family_hist(0, 1000, a.t, 4, dev, conc=0.7)
        fb = []
        for k in range(8):
            ph = torch.full(hist.shape, k * math.pi / 4, dtype=torch.float32)
            rr, _, _ = run_spont(
                a.seed, 0.5, 0, _sc, 0.02, dev, 4, hist_in=hist, input_phase=ph, **kw
            )
            fb.append(rr.mean(0))
        rB = _eff(torch.stack(fb))
        ok = (0.002 <= fire <= 0.20) and rA >= 2.0 and rB >= 2.0
        print(
            f"{r:>6} {fire:>8.4f} {rA:>6.2f} {rB:>6.2f}  {'✅ 输入主导' if ok else ''}", flush=True
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
