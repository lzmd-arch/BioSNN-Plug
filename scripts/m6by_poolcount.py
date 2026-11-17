"""M6by：**D 是被池数 K 决定的吗？** —— 决定 "D≥3" 是不是建筑学的

## 问题

`m6bu` 用 `g_inh`（相对自激 / WTA）把 `D` 推过了 3。但 `g_inh` **不在基因组里**
（`genome_vault.CONSTANTS` 没有这一项），所以这条**接不上第一环**。

而 `K_pools = 4` **在基因组里**（`C_K_pools`，调控区）。

## 假说（可杀掉）

> **K 个离散吸引子 ⇒ 未中心化 `D = K`，中心化 `D = K − 1`。**
> 四个单纯形顶点的系综协方差是 `I/4`（四个等特征值 ⇒ `D = 4`），
> 减掉均值后在 3 维里（⇒ `D = 3`）。

若成立，**`D ≥ 3` 不是"三维流形"，是"四个吸引子"**，而吸引子数由 `K_pools` 给定 ——
`K_pools` 是基因组字段 ⇒ **基因组→状态空间维数的第一环真的通了**，
但通的是**离散计数**，不是流形维数。

## 判据

- **PC-1 计数律** ★★：`D_uncentered − K` 在 K ∈ {1,2,4,8} 上应保持在 ±0.6 内；
  且 `D_centered − (K−1)` 同样成立。
- **PC-2 反证**：若 `D` 不随 K 变（例如一直 ≈1–2），则 `D≥3` 另有来源，
  计数律不成立，`m6bu` 需要重新解释。
- **PC-3 离散检验**：每个 K 上 `b0` 应 ≈ K、`max_share` 应 ≈1。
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
from scripts.m6_pools import build_pools, pool_rates, run_spont
from scripts.support_structure import structure

OUT = _pathlib.Path("sweep_results/m6by_poolcount")
T_HIST, T_SPONT = 1024, 2048
FAMS = list(range(8))


def expand_dim(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


@torch.no_grad()
def cell(sd: int, n_pool: int, g_inh: float, g_field: float, per_fam: int, dev: str) -> dict:
    net = build_pools(sd, dev, n_pool, 0.0, p_long=0.5)
    P = []
    for fam in FAMS:
        toks = make_family_hist(fam, sd * 809 + fam * 43 + 21, T_HIST, per_fam, dev)
        rates = run_spont(
            sd,
            0.5,
            0,
            0.7,
            0.02,
            dev,
            n_pool,
            0.0,
            g_inh,
            -1.0,
            hist_in=toks,
            t_spont=T_SPONT,
            net=net,
            field_radius=32,
            g_field=g_field,
            g_local=0.0,
        )[0]
        P.append(pool_rates(rates, net[3], n_pool).cpu())
    pr = torch.cat(P)
    share = pr / pr.sum(1, keepdim=True).clamp(min=1e-24)
    # **eps 必须按数据自校准**：`support_structure._normalize` 用的是整个矩阵的
    # Frobenius 范数，所以点间距随样本数 B 缩放（B=32 时单纯形顶点间距 0.25）。
    # 绝对 eps 会随 B 变化含义 —— 2026-11-17 实测踩过：4 个顶点被判成 1 簇。
    pn = pr / pr.norm().clamp(min=1e-24)
    med = float(torch.cdist(pn, pn).median())
    eps = 1.0 * med
    st = structure(pr, eps) if n_pool > 1 else {"b0": 1, "n_cluster": 1}
    return {
        "K": n_pool,
        "g_inh": g_inh,
        "g_field": g_field,
        "D_uncentered": expand_dim(pr),
        "D_centered": expand_dim(pr - pr.mean(0, keepdim=True)),
        "max_share": float(share.max(1).values.median()),
        "b0": st["b0"],
        "eps": eps,
        "med_dist": med,
        "n_cluster": st["n_cluster"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--per-fam", type=int, default=4)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    res: dict = {"cells": []}
    for k in (1, 2, 4, 8):
        rows = [cell(sd, k, 8.0, 0.5, args.per_fam, dev) for sd in range(args.seeds)]
        agg = {
            "K": k,
            "D_uncentered": float(torch.tensor([r["D_uncentered"] for r in rows]).median()),
            "D_centered": float(torch.tensor([r["D_centered"] for r in rows]).median()),
            "max_share": float(torch.tensor([r["max_share"] for r in rows]).median()),
            "b0": [r["b0"] for r in rows],
            "n_cluster": [r["n_cluster"] for r in rows],
            "rows": rows,
        }
        res["cells"].append(agg)
        print(
            f"  K={k:2d}: D 未中心 {agg['D_uncentered']:.3f}（预测 {k}）"
            f"  D 中心 {agg['D_centered']:.3f}（预测 {k - 1}）"
            f"  份额 {agg['max_share']:.2f}  b0 {agg['b0']}  簇 {agg['n_cluster']}",
            flush=True,
        )

    (args.out / "result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    print("\n判：")
    errs = [abs(c["D_uncentered"] - c["K"]) for c in res["cells"]]
    errs_c = [abs(c["D_centered"] - (c["K"] - 1)) for c in res["cells"]]
    print(f"  PC-1 |D未中心 − K| 最大 {max(errs):.3f}   |D中心 − (K−1)| 最大 {max(errs_c):.3f}")
    if max(errs) <= 0.6 and max(errs_c) <= 0.6:
        print("    ⇒ **计数律成立**：D 就是吸引子数 K，不是流形维数。")
        print("    ⇒ 但 K_pools 在基因组里 ⇒ **基因组→状态空间离散数** 的第一环成立。")
    else:
        print("    ⇒ PC-2：计数律不成立，D 另有来源。")
    for c in res["cells"]:
        print(
            f"    K={c['K']}: 份额中位 {c['max_share']:.2f} ⇒ "
            + ("离散角" if c["max_share"] > 0.8 else "单纯形内部")
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
