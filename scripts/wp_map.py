"""二维映射：D_phase 作为 (发放 × σ_ω) 的函数（AMEND-20）。

用法：
    python scripts/wp_map.py --scales 0.2,0.4,0.7,1.0,1.6
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import json
import pathlib
import sys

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
    ap.add_argument("--sigmas", type=str, default="0,0.002,0.005,0.01,0.02")
    ap.add_argument("--scales", type=str, default="0.2,0.4,0.7,1.0,1.6")
    ap.add_argument("--families", type=int, default=8)
    ap.add_argument("--t", type=int, default=512)
    ap.add_argument("--conc", type=float, default=0.7)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    a = ap.parse_args()
    dev = "cpu"
    sigmas = [float(x) for x in a.sigmas.split(",") if x.strip()]
    scales = [float(x) for x in a.scales.split(",") if x.strip()]

    net = build_pools(a.seed, dev, 4, 0.0)
    rows = []
    for s in sigmas:
        om = torch.randn(N, generator=torch.Generator().manual_seed(a.seed + 60601)) * s
        for sc in scales:
            fa, fb = [], []
            for fam in range(a.families):
                hist = make_family_hist(fam % 8, 1000 + fam, a.t, 4, dev, conc=a.conc)
                rates, snaps, _ = run_spont(
                    a.seed,
                    0.5,
                    0,
                    float(sc),
                    0.02,
                    dev,
                    4,
                    t_hist=a.t,
                    t_spont=a.t,
                    record_len=128,
                    hist_in=hist,
                    net=net,
                    omega=om,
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
                z = snaps.float()
                fa.append(rates.mean(0))
                fb.append(
                    torch.cat([z[:, :, 0::2].mean(-1).mean(0), z[:, :, 1::2].mean(-1).mean(0)])
                )
            rows.append(
                {
                    "sigma": s,
                    "scale": sc,
                    "fire": float(torch.stack(fa).mean()),
                    "A": _eff(torch.stack(fa)),
                    "B": _eff(torch.stack(fb)),
                }
            )
            r = rows[-1]
            print(
                f"σ={s:<6} scale={sc:<5} 发放 {r['fire']:.4f}  A {r['A']:.2f}  B {r['B']:.2f}",
                flush=True,
            )

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(
            json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
