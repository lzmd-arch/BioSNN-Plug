"""M6bp：**按 D 搜，不按 PR 搜** —— 找一个状态空间真正 ≥3 维的工作点

## 为什么

`m6bm` 出数：`p_long=0.75` 档 **PR 44.56，但 D 只有 1.001**。
⇒ **PR↑ 不等于状态空间变宽。** 我们此前所有结论都建立在 **D ≈ 1** 的配置上。

用户 2026-11-17：
> 「我们需要状态空间真正意义的高维且至少应该是 3 维，之前的一些东西也需要重测。」

## 判据

- **S-0** 存在配置使 **D ≥ 3**（状态系综至少张成 3 个方向）；
- **S-1** 该配置发放在可用区间（0.005–0.25，**不用 0.03 那条已证明不匹配的下沿**）；
- **S-2** 报该配置的可读性（**只报数**——那是我们的代价）。

**D = 系综密度矩阵的参与比**；`D = 1` 表示所有样本的状态向量共线。
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, _pathlib.Path(__file__).resolve().parents[1].as_posix())

import torch

from scripts.hist_families import make_family_hist, spatial_bins
from scripts.instrument import majority_baseline, mlp_probe
from scripts.m6_pools import build_pools, run_spont
from scripts.m6v_dimension import pr_of

OUT = _pathlib.Path("sweep_results/m6bp_dsearch")
K = 4
T_HIST, T_SPONT = 1024, 2048
FAMS = list(range(8))
GRID = [
    # (g_field, g_local, field_radius, p_long)
    (1.0, 0.0, 32, 0.5),
    (0.0, 0.0, 32, 0.5),
    (0.0, 0.0, 32, 0.75),
    (0.0, 2.0, 2, 0.75),
    (0.0, 0.0, 32, 0.95),
    (0.0, 0.5, 8, 0.75),
    (0.0, 0.0, 4, 0.75),
    (0.25, 0.0, 32, 0.9),
]


def expand_dim(psi: torch.Tensor) -> float:
    G = psi @ psi.T / psi.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--per-fam", type=int, default=8)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    res: dict = {"cells": []}
    for gf, gl, fr, pl in GRID:
        Ds, PRs, FR, MLP, FLOOR = [], [], [], [], []
        for sd in range(args.seeds):
            net = build_pools(sd, dev, K, 0.0, p_long=pl)
            R, B = [], []
            for fam in FAMS:
                toks = make_family_hist(fam, sd * 809 + fam * 43 + 21, T_HIST, args.per_fam, dev)
                rates = run_spont(
                    sd,
                    0.5,
                    0,
                    0.7,
                    0.02,
                    dev,
                    K,
                    0.0,
                    0.0,
                    -1.0,
                    hist_in=toks,
                    t_spont=T_SPONT,
                    net=net,
                    field_radius=fr,
                    g_field=gf,
                    g_local=gl,
                )[0]
                R.append(rates.cpu())
                B.append(spatial_bins(rates.cpu().contiguous()))
            Rt = torch.cat(R)
            Y = torch.cat([torch.full((r.shape[0],), f) for f, r in enumerate(R)])
            psi = Rt / Rt.norm(dim=1, keepdim=True).clamp(min=1e-24)
            Ds.append(expand_dim(psi))
            PRs.append(pr_of(Rt))
            FR.append(float(Rt.mean()))
            perm = torch.randperm(Y.shape[0], generator=torch.Generator().manual_seed(51 + sd))
            cut = int(Y.shape[0] * 0.75)
            MLP.append(mlp_probe(torch.cat(B)[perm], Y[perm], cut, len(FAMS))[0])
            FLOOR.append(majority_baseline(Y[perm][:cut], Y[perm][cut:], len(FAMS)))
        row = {
            "cfg": {"g_field": gf, "g_local": gl, "field_radius": fr, "p_long": pl},
            "D": sum(Ds) / len(Ds),
            "PR": sum(PRs) / len(PRs),
            "firing": sum(FR) / len(FR),
            "mlp": sum(MLP) / len(MLP),
            "floor": sum(FLOOR) / len(FLOOR),
        }
        res["cells"].append(row)
        print(
            f"  gf={gf:<5g} gl={gl:<4g} fr={fr:<3d} p_long={pl:<5g} | "
            f"**D {row['D']:6.3f}**  PR {row['PR']:7.2f}  发放 {row['firing']:.4f}"
            f"  可读 {row['mlp']:.3f}",
            flush=True,
        )
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1, default=float),
            encoding="utf-8",
            newline=chr(10),
        )

    print("")
    cells = res["cells"]
    usable = [c for c in cells if 0.005 <= c["firing"] <= 0.25]
    hi = [c for c in usable if c["D"] >= 3.0]
    print(f"  S-1 可用发放（0.005–0.25）的配置：{len(usable)}/{len(cells)}")
    print(f"  S-0 **D ≥ 3 的配置：{len(hi)}**")
    if hi:
        best = max(hi, key=lambda c: c["D"])
        print(f"    最佳：{best['cfg']}  D {best['D']:.3f}  可读 {best['mlp']:.3f}")
    else:
        best = max(usable, key=lambda c: c["D"]) if usable else max(cells, key=lambda c: c["D"])
        print(f"    最高 D：{best['D']:.3f} @ {best['cfg']} —— **仍未到 3**")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
