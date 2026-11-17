"""M6bq：**她是不是已经是个 qudit，只是被二阶矩掩盖了**

## 由来

`m6bp` 搜到最高 `D = 1.581`，全部到不了 3。但用户指出：

> 「假如是……那么她在状态空间的分布甚至是**拓扑、离散**等很多种我们没有考虑的方式。」

而 `{+v, −v}` 的协方差秩 1（`D = 1`），**但它是一个 qubit**。
⇒ **`D` 看不见离散与拓扑。** 所以"到不了 3"**不等于**"她不是 qudit"。

## 本实验

在**已有**工作点上收状态，量支撑集结构而不是参与比：

| 量 | 含义 |
| :--- | :--- |
| 簇数 | 有几个可分辨的状态团 |
| `β₀` | 连通分量 |
| `β₁` | 回路 |
| 全谱 | 密度矩阵谱，看是不是几个等权分量（**离散的标志**） |

**尺度由数据自己给**：先报成对距离的分位数，再在若干个 `eps`（中位距离的 0.1/0.25/0.5/1.0 倍）
上各算一遍。**不预设尺度。**

## 判据

- **C-0 仪器**：同一份状态的两次采样必须给出同样的结构（确定性）；
- **C-1 离散** ★★：在 `eps = 0.5×中位距离` 上簇数 > 1 ⇒ **她是离散的**；
- **C-2 拓扑** ★：某个 `eps` 上 `β₁ > 0` ⇒ 支撑集有回路；
- 若全为单团 ⇒ **确认连续、低维**。
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, _pathlib.Path(__file__).resolve().parents[1].as_posix())

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools, run_spont
from scripts.support_structure import structure

OUT = _pathlib.Path("sweep_results/m6bq_support")
K = 4
T_HIST, T_SPONT = 1024, 2048
FAMS = list(range(8))
CONFIGS = {
    "base": {"g_field": 1.0, "g_local": 0.0, "field_radius": 32, "p_long": 0.5},
    "highPR": {"g_field": 0.0, "g_local": 2.0, "field_radius": 2, "p_long": 0.75},
}


def pairwise(z: torch.Tensor) -> torch.Tensor:
    d = torch.cdist(z, z)
    n = d.shape[0]
    iu = torch.triu_indices(n, n, offset=1)
    return d[iu[0], iu[1]]


@torch.no_grad()
def states(seed: int, cfg: dict, per_fam: int, dev: str) -> torch.Tensor:
    net = build_pools(seed, dev, K, 0.0, p_long=cfg["p_long"])
    R = []
    for fam in FAMS:
        toks = make_family_hist(fam, seed * 809 + fam * 43 + 21, T_HIST, per_fam, dev)
        rates = run_spont(
            seed,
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
            field_radius=cfg["field_radius"],
            g_field=cfg["g_field"],
            g_local=cfg["g_local"],
        )[0]
        R.append(rates.cpu())
    z = torch.cat(R)
    return z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--per-fam", type=int, default=8)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    res: dict = {"cells": {}}
    for tag, cfg in CONFIGS.items():
        rows = []
        for sd in range(args.seeds):
            z = states(sd, cfg, args.per_fam, dev)
            pw = pairwise(z)
            med = float(pw.median())
            curve = []
            for mult in (0.1, 0.25, 0.5, 1.0):
                eps = max(med * mult, 1e-6)
                st = structure(z.unsqueeze(-1) if z.dim() == 1 else z, eps)
                st["eps_mult"] = mult
                st["eps"] = eps
                curve.append(st)
            rows.append(
                {
                    "seed": sd,
                    "median_dist": med,
                    "dist_min": float(pw.min()),
                    "dist_max": float(pw.max()),
                    "curve": curve,
                    "n": int(z.shape[0]),
                }
            )
            print(
                f"  {tag} seed {sd}: n {z.shape[0]}  成对距离 中位 {med:.4f}"
                f"（{float(pw.min()):.4f}–{float(pw.max()):.4f}）"
                f" | D {curve[0]['D']:.3f}  谱长 {curve[0]['n_spec']}"
                f"  最大占比 {curve[0]['top_share']:.3f}",
                flush=True,
            )
            for st in curve:
                print(
                    f"      eps={st['eps']:.4f}（{st['eps_mult']:g}×）: "
                    f"簇 {st['n_cluster']:3d}  β0 {st['b0']:3d}  β1 {st['b1']:3d}",
                    flush=True,
                )
        res["cells"][tag] = {"rows": rows, "cfg": cfg}
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1, default=float),
            encoding="utf-8",
            newline=chr(10),
        )

    print("")
    print("判：")
    for tag in CONFIGS:
        r = res["cells"][tag]["rows"]
        mid = [row["curve"][2] for row in r]  # eps = 0.5 × 中位距离
        disc = sum(1 for st in mid if st["n_cluster"] > 1)
        topo = sum(1 for row in r for st in row["curve"] if st["b1"] > 0)
        print(
            f"  {tag}: C-1 离散（{disc}/{len(r)} 种子在中位尺度上簇数>1）；"
            f"C-2 拓扑（{topo} 个尺度点有 β1>0）"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
