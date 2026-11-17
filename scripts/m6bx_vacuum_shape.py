"""M6bx：**D ≥ 3 是连续流形，还是离散真空？**

## 为什么必须做这一臂

`m6bu` 把 `D` 推过了 3（最高 3.515 @ g_inh=32）。**但 `D` 对离散是盲的**——
这是本仓已经写过两次的仪器缺陷（`support_structure.py` 的开头就写着：

> 两个反演对称的纯态 `{+v, −v}` 中心化后协方差秩 1 ⇒ `D = 1`，**但那是一个 qubit**。

这一臂里存在同一个陷阱的**高维版本**：K=4 个池各自成一个簇，
四个单纯形顶点 `{e₁,e₂,e₃,e₄}` 的未中心化系综协方差是 `I/4`，四个特征值全等
⇒ **`D_pool = 4` 精确成立**。所以 `D_pool = 3.5` 与"四个离散真空"**完全一致**，
它并不证明存在连通的三维流形。

## 判据（写死）

- **X-1 拓扑**：对池率系综做 `structure()`。
  - `b0 == 1` ⇒ 支撑集**连通** ⇒ 连续流形候选（配合 D≥3 才算 S³ 证据）；
  - `b0 == n_pools`（且 `n_cluster == n_pools`）⇒ **离散真空**，`π₀ = n_pools`，
    **不是流形**。此时 `D ≥ 3` 必须改述为「展布维数」，不是「流形维数」。
- **X-2 自发 vs 输入决定** ★★：每个家族的 4 个样本是否落到**同一个**池。
  - 若家族→池是确定性映射（一致率 ≈ 1.0）⇒ **真空选择由输入决定**，
    这只是一个四分类器，**不是自发破缺**；
  - 若同一家族内部分裂到不同池 ⇒ 选择不由输入决定 ⇒ **自发**。
- **X-3 形状**：`D` 只给展布宽度。四个单纯形**顶点**与单纯形**内部**的均匀分布
  可以给出相近的 `D`，但两者的**最大池份额**完全不同：顶点上每个样本的
  `max_share ≈ 1`，内部则分散。故报 `max_share` 的中位与"份额 >0.8 的样本比例"。
  - `max_share` 中位 >0.8 ⇒ **四个角**（离散真空的连续化残影）；
  - `max_share` 中位 <0.5 ⇒ 样本真的在单纯形内部铺开。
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

OUT = _pathlib.Path("sweep_results/m6bx_vacuum_shape")
K = 4
T_HIST, T_SPONT = 1024, 2048
FAMS = list(range(8))
EPS_MULT = (0.5, 1.0, 1.5, 3.0)  # × 中位两两距离（自校准，见 m6bq）


def expand_dim(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


@torch.no_grad()
def cell(sd: int, g_inh: float, g_field: float, per_fam: int, dev: str) -> dict:
    net = build_pools(sd, dev, K, 0.0, p_long=0.5)
    P, R, fam_of = [], [], []
    for fam in FAMS:
        toks = make_family_hist(fam, sd * 809 + fam * 43 + 21, T_HIST, per_fam, dev)
        rates = run_spont(
            sd,
            0.5,
            0,
            0.7,
            0.02,
            dev,
            K,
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
        P.append(pool_rates(rates, net[3], K).cpu())
        R.append(rates.cpu())
        fam_of += [fam] * rates.shape[0]

    pr = torch.cat(P)
    r = torch.cat(R)
    am = pr.argmax(1)

    # X-1 拓扑（池率系综）—— eps 按中位两两距离自校准。
    # `support_structure._normalize` 用整个矩阵的 Frobenius 范数 ⇒ 点间距随 B 缩放，
    # 绝对 eps 会随样本数改变含义（2026-11-17：4 个单纯形顶点被判成 1 簇）。
    pn = pr / pr.norm().clamp(min=1e-24)
    med = float(torch.cdist(pn, pn).median())
    topo_low = {f"m{m}": structure(pr, m * med) for m in EPS_MULT}
    rn = r / r.norm().clamp(min=1e-24)
    med_full = float(torch.cdist(rn, rn).median())
    topo_full = {f"m{m}": structure(r, m * med_full) for m in EPS_MULT}

    # X-2 家族→池一致性
    consist = {}
    for fam in FAMS:
        idx = [i for i, f in enumerate(fam_of) if f == fam]
        votes = am[idx]
        maj = int(torch.bincount(votes, minlength=K).argmax())
        consist[fam] = float((votes == maj).float().mean())
    # 每个家族的多数池是否互不相同
    majs = []
    for fam in FAMS:
        idx = [i for i, f in enumerate(fam_of) if f == fam]
        majs.append(int(torch.bincount(am[idx], minlength=K).argmax()))
    n_distinct_fam_vac = len(set(majs))

    # X-3 形状：最大池份额
    share = pr / pr.sum(1, keepdim=True).clamp(min=1e-24)
    max_share = share.max(1).values
    # 中心化后的维数（四个单纯形顶点 ⇒ 精确 3；4 维满铺 ⇒ 4）
    prc = pr - pr.mean(0, keepdim=True)
    d_centered = expand_dim(prc)

    return {
        "g_field": g_field,
        "g_inh": g_inh,
        "D_pool": expand_dim(pr),
        "D_rate": expand_dim(r),
        "D_pool_centered": d_centered,
        "max_share_median": float(max_share.median()),
        "frac_corner": float((max_share > 0.8).float().mean()),
        "firing": float(r.mean()),
        "b0_pool": topo_low["m1.0"]["b0"],
        "n_cluster_pool": topo_low["m1.0"]["n_cluster"],
        "med_dist": med,
        "topo_pool": topo_low,
        "topo_full": topo_full,
        "pool_entropy": float(
            -(lambda pp: pp * pp.log())(torch.bincount(am, minlength=K).float() / max(len(am), 1))
            .clamp(min=1e-24)
            .sum()
        ),
        "family_consistency": consist,
        "min_family_consistency": min(consist.values()),
        "mean_family_consistency": sum(consist.values()) / len(consist),
        "n_distinct_family_vacua": n_distinct_fam_vac,
        "family_majority_pool": majs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--per-fam", type=int, default=4)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    grid = [(0.5, 1.0), (0.5, 8.0)]
    res: dict = {"cells": []}
    for gf, gi in grid:
        rows = []
        for sd in range(args.seeds):
            v = cell(sd, gi, gf, args.per_fam, dev)
            rows.append(v)
            print(
                f"  gf={gf:g} gi={gi:g} seed{sd}: D_pool {v['D_pool']:.3f} "
                f"D率 {v['D_rate']:.3f} D中 {v['D_pool_centered']:.3f} "
                f"份额 {v['max_share_median']:.2f} 角 {v['frac_corner']:.2f} "
                f"b0 {v['b0_pool']} 簇 {v['n_cluster_pool']} "
                f"家族一致 {v['mean_family_consistency']:.2f}"
                f"(最低 {v['min_family_consistency']:.2f}) "
                f"用池 {v['n_distinct_family_vacua']}"
            )
        agg = {
            "g_field": gf,
            "g_inh": gi,
            "D_pool_median": float(torch.tensor([r_["D_pool"] for r_ in rows]).median()),
            "D_rate_median": float(torch.tensor([r_["D_rate"] for r_ in rows]).median()),
            "D_pool_centered_median": float(
                torch.tensor([r_["D_pool_centered"] for r_ in rows]).median()
            ),
            "max_share_median": float(
                torch.tensor([r_["max_share_median"] for r_ in rows]).median()
            ),
            "frac_corner": [r_["frac_corner"] for r_ in rows],
            "b0_pool": [r_["b0_pool"] for r_ in rows],
            "n_cluster_pool": [r_["n_cluster_pool"] for r_ in rows],
            "mean_family_consistency": [r_["mean_family_consistency"] for r_ in rows],
            "n_distinct_family_vacua": [r_["n_distinct_family_vacua"] for r_ in rows],
            "pool_entropy": [r_["pool_entropy"] for r_ in rows],
            "rows": rows,
        }
        res["cells"].append(agg)

    (args.out / "result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    print("\n判：")
    for c in res["cells"]:
        b0s = c["b0_pool"]
        ncl = c["n_cluster_pool"]
        print(
            f"  gf={c['g_field']:g} gi={c['g_inh']:g}  D_pool {c['D_pool_median']:.3f} "
            f"D中 {c['D_pool_centered_median']:.3f}  b0 {b0s}  簇 {ncl}"
        )
        if all(b == 1 for b in b0s):
            print("    X-1 ⇒ 支撑集**连通**（连续流形候选）")
        elif all(b >= 2 for b in b0s):
            print(f"    X-1 ⇒ **离散真空**：π₀ 中位 {sorted(b0s)[len(b0s) // 2]} 个 —— 不是流形")
        else:
            print("    X-1 ⇒ **跨种子不稳定**（连通/离散都出现）—— 不可判")
        mc = c["mean_family_consistency"]
        print(
            f"    X-2 家族→池一致率 中位 {sorted(mc)[len(mc) // 2]:.3f}"
            f"  ⇒ "
            + (
                "**输入决定**（四分类器，非自发破缺）"
                if sorted(mc)[len(mc) // 2] > 0.95
                else "**同家族内分裂** ⇒ 选择不由输入决定 ⇒ 自发"
            )
        )
        ms = c["max_share_median"]
        print(
            f"    X-3 max_share 中位 {ms:.2f}（角比例 {c['frac_corner']}）⇒ "
            + ("**四个角**（离散真空的连续化残影）" if ms > 0.8 else "样本在单纯形内部铺开")
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
