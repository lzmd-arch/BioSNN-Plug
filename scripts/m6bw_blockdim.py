"""M6bw：**块自己的内在维数** —— 真空流形是 Π S^{d_i}，不是 (S¹)^M

## 用户 2026-11-17

> 「块本身就可能是**不同维度的高维**。」

## 为什么这条改读数

`m6bv` 用「块率均值」把每块压成**一个标量**，等于**假设每块都是 S¹**。
但若块 `i` 的真空流形是 `S^{d_i}`，总维数是 `Σ d_i`——

**不需要很多块，只需要几个块各自 2–3 维，总和就能过 3。**

## 量什么

对每个块（互不重叠的神经元子集），在该块**自己的状态向量**上算参与比：

```
d_i = PR( 块 i 的 (B, n_i) 状态矩阵 )
```

报**分布**（中位、最大、有多少块 ≥2、有多少块 ≥3），而不是一个总数。

## 判据

- **BD-0 仪器**：全局场档（`g_field=1, g_local=0`）各块的 `d_i` 应 ≈1（单一共同模）；
- **BD-1 块内高维** ★★：存在配置使 **≥3 个块的 d_i ≥ 2**（总维数 ≥3 的一个充分条件）；
- **BD-2 维度异质** ★：`d_i` 的**方差**应显著非零（不同块维度不同）。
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

OUT = _pathlib.Path("sweep_results/m6bw_blockdim")
K = 4
T_HIST, T_SPONT = 1024, 2048
FAMS = list(range(8))


def pr(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


@torch.no_grad()
def cell(sd: int, cfg: dict, n_block: int, per_fam: int, dev: str) -> dict:
    net = build_pools(sd, dev, K, 0.0, p_long=cfg["p_long"])
    R = []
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
    per = 1024 // n_block
    ds = [pr(z[:, i * per : (i + 1) * per]) for i in range(n_block)]
    t = torch.tensor(ds)
    return {
        "D_total": pr(z),
        "d_median": float(t.median()),
        "d_max": float(t.max()),
        "d_std": float(t.std()),
        "n_ge2": int((t >= 2).sum()),
        "n_ge3": int((t >= 3).sum()),
        "sum_d": float(t.sum()),
        "firing": float(z.mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--per-fam", type=int, default=8)
    ap.add_argument("--n-block", type=int, default=16)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    grid = [
        ("global", {"g_field": 1.0, "g_local": 0.0, "field_radius": 32, "p_long": 0.5}),
        ("local_plong0.5", {"g_field": 0.25, "g_local": 2.0, "field_radius": 4, "p_long": 0.5}),
        ("local_plong0", {"g_field": 0.25, "g_local": 2.0, "field_radius": 4, "p_long": 0.0}),
        ("local_plong0_strong", {"g_field": 0.0, "g_local": 8.0, "field_radius": 2, "p_long": 0.0}),
    ]
    res: dict = {"cells": {}}
    for tag, cfg in grid:
        rows = [cell(sd, cfg, args.n_block, args.per_fam, dev) for sd in range(args.seeds)]
        v = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
        res["cells"][tag] = {"cfg": cfg, **v, "rows": rows}
        print(
            f"  {tag:20s} | D_total {v['D_total']:6.3f} | 块 d 中位 {v['d_median']:.3f}"
            f" 最大 {v['d_max']:.3f} 标准差 {v['d_std']:.3f}"
            f" | **≥2 的块 {v['n_ge2']:.0f}/{args.n_block}**  ≥3 的块 {v['n_ge3']:.0f}"
            f" | Σd {v['sum_d']:.1f}  发放 {v['firing']:.4f}",
            flush=True,
        )
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1, default=float),
            encoding="utf-8",
            newline=chr(10),
        )

    print("")
    c = res["cells"]
    print(f"  BD-0 仪器（全局场各块 d≈1）：{c['global']['d_median']:.3f}")
    hi = [k for k, v in c.items() if v["n_ge2"] >= 3]
    print(f"  BD-1 **≥3 个块 d≥2 的配置：{hi or '无'}**")
    for k, v in c.items():
        print(f"     {k}: Σd {v['sum_d']:.1f}（块维数之和）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
