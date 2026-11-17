"""M6cc：`D = 6.8` 是**图样形成的流形**，还是**混沌放大**？

## 为什么这一臂是判决性的

`m6bz` 在 `p_long=0, g_local=2, field_radius=12` 上量到 `D = 6.8`、7 个有效方向。
`within/between = 0.85` 说明状态对输入的**细微**差别极其敏感。

**但"敏感"有两种来源，`D` 分不开**：

| 来源 | 机制 | `D` 的表现 |
| :--- | :--- | :--- |
| **流形** | 不同输入落到不同的稳定图样 | 64 个可分辨的吸引子 ⇒ `D` 高 |
| **混沌** | 同一吸引子上的轨道指数发散 | 64 条轨道铺满吸引子 ⇒ `D` 也高 |

## 判别器：`v0`（初值）

引擎支持直接给初值（`run_spont(v0=...)`，注释写着"吸引子计数用"），且**无随机项**
（`stoch_hold=0` 时逐位确定）。三种跑法：

| 标记 | 输入 | 初值 | 若收敛到不动点 | 若混沌 |
| :--- | :--- | :--- | :--- | :--- |
| `base` | 家族 f | 默认 | — | — |
| `eps` | 家族 f | `base + 1e-3·噪声` | **与 `base` 几乎相同** | **与 `base` 完全不同** |
| `far` | 家族 f | 大幅不同的初值 | 与 `base` 相同 ⇒ 唯一吸引子 | 与 `base` 不同 |

## 判据（写死）

- **C-0 仪器**：`ctrl_p0.5`（`D=1.003`）在 `eps` 下应几乎不变（`rel < 0.1`）；
- **C-1 非混沌** ★★：`r=12` 的 `rel(base, eps)` 中位 **< 0.1** ⇒ 微扰不放大；
- **C-2 唯一吸引子** ★：`r=12` 的 `rel(base, far)` 中位 **< 0.3** ⇒ 初值无关，状态由输入决定；
- **若 C-1/C-2 都不过** ⇒ **`D = 6.8` 是混沌**，不是流形；`m6bz` 的结论要改写成
  「吸引子的维数」而不是「真空流形的维数」。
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
from scripts.m6_pools import N, build_pools, rel, run_spont

OUT = _pathlib.Path("sweep_results/m6cc_chaos_or_manifold")
K = 4
T_HIST, T_SPONT = 1024, 2048
FAMS = list(range(8))


def expand_dim(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


@torch.no_grad()
def cell(
    sd: int,
    p_long: float,
    g_local: float,
    radius: int,
    g_field: float,
    per_fam: int,
    dev: str,
    eps: float,
) -> dict:
    net = build_pools(sd, dev, K, 0.0, p_long=p_long)
    gen = torch.Generator(device=dev).manual_seed(sd * 31337 + radius)
    v_base = torch.zeros(per_fam, N, device=dev)
    v_eps = v_base + eps * torch.randn(per_fam, N, generator=gen, device=dev)
    v_far = 2.0 * torch.rand(per_fam, N, generator=gen, device=dev) - 1.0

    rels_eps, rels_far = [], []
    rates_base, rates_v0ens = [], []
    for fam in FAMS:
        toks = make_family_hist(fam, sd * 809 + fam * 43 + 21, T_HIST, per_fam, dev)

        def _run(v0: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
            return run_spont(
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
                hist_in=tok,
                t_spont=T_SPONT,
                net=net,
                field_radius=radius,
                g_field=g_field,
                g_local=g_local,
                v0=v0,
            )[0]

        r_b = _run(v_base, toks)
        r_e = _run(v_eps, toks)
        r_f = _run(v_far, toks)
        rels_eps.append(rel(r_b, r_e))
        rels_far.append(rel(r_b, r_f))
        rates_base.append(r_b.cpu())
        rates_v0ens.append(r_f.cpu())

    rb = torch.cat(rates_base)
    rf = torch.cat(rates_v0ens)
    return {
        "p_long": p_long,
        "g_local": g_local,
        "field_radius": radius,
        "g_field": g_field,
        "rel_eps_median": float(torch.tensor(rels_eps).median()),
        "rel_far_median": float(torch.tensor(rels_far).median()),
        "rel_eps_max": max(rels_eps),
        "rel_far_max": max(rels_far),
        "D_base": expand_dim(rb),
        "D_far_v0": expand_dim(rf),
        "firing": float(rb.mean()),
        "rels_eps": rels_eps,
        "rels_far": rels_far,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--per-fam", type=int, default=8)
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    grid = [
        ("ctrl_p0.5", 0.5, 2.0, 8, 0.25),
        ("plong0_r8", 0.0, 2.0, 8, 0.25),
        ("plong0_r12", 0.0, 2.0, 12, 0.25),
    ]
    res: dict = {"eps": args.eps, "cells": []}
    for tag, pl, gl, fr, gf in grid:
        rows = [cell(sd, pl, gl, fr, gf, args.per_fam, dev, args.eps) for sd in range(args.seeds)]
        agg = {
            "tag": tag,
            "rel_eps_median": float(torch.tensor([r["rel_eps_median"] for r in rows]).median()),
            "rel_far_median": float(torch.tensor([r["rel_far_median"] for r in rows]).median()),
            "D_base": float(torch.tensor([r["D_base"] for r in rows]).median()),
            "D_far_v0": float(torch.tensor([r["D_far_v0"] for r in rows]).median()),
            "firing": float(torch.tensor([r["firing"] for r in rows]).median()),
            "rows": rows,
        }
        res["cells"].append(agg)
        print(
            f"  {tag:12s} rel(初值+{args.eps:g}) {agg['rel_eps_median']:.4f}  "
            f"rel(远初值) {agg['rel_far_median']:.4f}  "
            f"D(默认初值) {agg['D_base']:.3f}  D(远初值) {agg['D_far_v0']:.3f}  "
            f"发放 {agg['firing']:.4f}",
            flush=True,
        )
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
        )

    print("\n判：")
    ctrl = res["cells"][0]
    print(
        f"  C-0 对照 rel_eps {ctrl['rel_eps_median']:.4f} "
        + ("过" if ctrl["rel_eps_median"] < 0.1 else "**不过（仪器不敏感）**")
    )
    r12 = next(c for c in res["cells"] if c["tag"] == "plong0_r12")
    print(
        f"  C-1 r12 rel_eps 中位 {r12['rel_eps_median']:.4f} "
        + (
            "⇒ **非混沌**（微扰不放大）"
            if r12["rel_eps_median"] < 0.1
            else "⇒ **微扰被放大 ⇒ 混沌**"
        )
    )
    print(
        f"  C-2 r12 rel_far 中位 {r12['rel_far_median']:.4f} "
        + (
            "⇒ **唯一吸引子**（状态由输入决定）"
            if r12["rel_far_median"] < 0.3
            else "⇒ **多吸引子或混沌**"
        )
    )
    print(f"  D(远初值) / D(默认初值) = {r12['D_far_v0'] / max(r12['D_base'], 1e-9):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
