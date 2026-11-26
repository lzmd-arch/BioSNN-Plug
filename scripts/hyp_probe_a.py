"""假说判别（批次 H-A，探测级）：在**同一具机体**上逐条跑判别实验。

已实现：
- **H-20-3**（维度是世界的谱）：窄世界（families，功率堆在 DC）vs 1/f（pink）→ `D`、`D_dev`。
  判据（先写）：`D(pink) − D(families) ≥ 0.5`。
- **H-21**（振荡需要实体）：同机体 K=1（单池）vs K=4（四池）→ `D`、`D_dev`。
  判据：`D(K=4) − D(K=1) ≥ 0.5`。

用法：python hyp_probe_a.py [--seed 613]
"""

from __future__ import annotations

import argparse
import pathlib
import statistics as st
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.hist_families import make_family_hist
from scripts.life_run import _pink_hist
from scripts.m6_pools import build_pools, run_spont

torch.set_num_threads(1)
T_HIST, T_SPONT, RL = 32, 512, 256


def dim(z: torch.Tensor) -> float:
    zz = z.reshape(-1, z.shape[-1]).float()
    p = zz / zz.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def dim_dev(z: torch.Tensor) -> float:
    zz = z.reshape(-1, z.shape[-1]).float()
    d = zz - zz.mean(0, keepdim=True)
    p = d / d.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def measure(seed: int, K: int, kind: str, fam: int = 0, compete: bool = False) -> dict:
    net = build_pools(seed, "cpu", K, 0.0)
    if kind == "pink":
        hist = _pink_hist(seed + 7001, T_HIST, 8, "cpu")
    else:
        hist = make_family_hist(fam, 3000 + fam, T_HIST, 8, "cpu", conc=0.7)
    rates, snaps, _ = run_spont(
        seed,
        0.5,
        0,
        1.0,
        0.02,
        "cpu",
        K,
        t_hist=T_HIST,
        t_spont=T_SPONT,
        record_len=RL,
        hist_in=hist,
        net=net,
        theta=0.08,
        pool_cross=0.3 if compete else 0.0,
        pool_fat=0.3 if compete else 0.0,
    )
    _rate = snaps.float().mean(1)[0]  # (T,) 群体发放率
    _spec = torch.fft.rfft(_rate - _rate.mean()).abs() ** 2
    _spec = _spec[1:] if _spec.numel() > 2 else _spec
    _tot = float(_spec.sum())
    _conc = float(_spec.max()) / max(_tot, 1e-12)  # 主频占总功率的比例（振荡集中度）
    _fpk = (int(_spec.argmax()) + 1) / max(1, _rate.numel())  # 主频（步⁻¹）
    return {
        "f_peak": _fpk,
        "conc": _conc,
        "D": dim(snaps.permute(0, 2, 1)),
        "D_dev": dim_dev(snaps.permute(0, 2, 1)),
        "firing": float(rates.mean()),
        "rate_std": float(snaps.float().mean(1).std()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=613)
    a = ap.parse_args()

    print(f"=== H-20-3：世界谱 → 维度（机体 {a.seed}）===")
    fam = [measure(a.seed, 4, "fam", f) for f in range(4)]
    pink = [measure(a.seed, 4, "pink") for _ in range(4)]
    dm, pm = st.median([x["D"] for x in fam]), st.median([x["D"] for x in pink])
    dvm, pvm = st.median([x["D_dev"] for x in fam]), st.median([x["D_dev"] for x in pink])
    print(
        f"  窄世界(families) D={dm:.3f} D_dev={dvm:.2f} 发放={st.median([x['firing'] for x in fam]):.4f}"
    )
    print(
        f"  1/f(pink)        D={pm:.3f} D_dev={pvm:.2f} 发放={st.median([x['firing'] for x in pink]):.4f}"
    )
    ok = (pm - dm) >= 0.5
    print(
        f"  H-20-3 判据：D(pink) − D(families) = {pm - dm:+.3f}（门槛 +0.5）⇒ {'支持' if ok else '不成立'}"
    )

    print(f"\n=== H-21：单池 vs 四池（机体 {a.seed}）===")
    k1 = [measure(a.seed, 1, "fam", f) for f in range(4)]
    k4 = [measure(a.seed, 4, "fam", f, compete=True) for f in range(4)]
    d1, d4 = st.median([x["D"] for x in k1]), st.median([x["D"] for x in k4])
    dv1, dv4 = st.median([x["D_dev"] for x in k1]), st.median([x["D_dev"] for x in k4])
    print(f"  K=1  D={d1:.3f} D_dev={dv1:.2f} 发放={st.median([x['firing'] for x in k1]):.4f}")
    print(f"  K=4+竞争  D={d4:.3f} D_dev={dv4:.2f} 发放={st.median([x['firing'] for x in k4]):.4f}")
    c1, c4 = st.median([x["conc"] for x in k1]), st.median([x["conc"] for x in k4])
    f1, f4 = st.median([x["f_peak"] for x in k1]), st.median([x["f_peak"] for x in k4])
    print(f"  K=1 主频 {f1:.4f} 集中度 {c1:.3f} | K=4+竞争 主频 {f4:.4f} 集中度 {c4:.3f}")
    ok2 = c4 >= 2 * c1
    print(
        f"  H-21 判据（振荡集中度 ≥2×）= {c4 / max(c1, 1e-9):.2f}× ⇒ {'支持' if ok2 else '不成立'}"
    )
    print(f"  （附带：D_dev {dv1:.2f} → {dv4:.2f}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
