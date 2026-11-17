"""M6cd：**不稳定破缺会产生涨落吗？**——用平均窗口长度把"结构"和"涨落"分开

## 用户的提问（2026-11-17 14:10）

> 「不稳定破缺是否可以产生涨落？」

## 理论上：会，而且躲不掉

1. **连续对称性自发破缺 ⇒ Goldstone 模。** 真空流形是简并的，沿流形的方向势能完全平，
   **没有回复力**。任何微小扰动都会让系统沿流形持续漫游。
   **"破了但不动"要求沿流形有回复力，那等于没破。**
2. **不稳定破缺（自旋odal / 淬火穿临界）更进一步**：系统不落到任何真空里，一直在滚。
   这就是 **Kibble–Zurek**：淬火时不同区域独立选真空，冻结出缺陷，密度 ∝ 淬火速率的幂。

⇒ **涨落是破缺的标志，不是破缺的噪声。**

## 但我们的仪器分不开"沿流形的慢涨落"和"到处都有的快噪声"

`m6bz` 的 `D = 6.8` 是在**最后 64 步的时间平均**上量的。
若每个个体的时间平均是 `ψ_b + ε̄_b`，则 `‖ε̄_b‖ ~ σ/√τ`：

- **`τ` 越大 ⇒ 噪声越被平掉 ⇒ `D(τ)` 越小**；
- 若 `ψ_b` 彼此不同（结构）⇒ `D(τ)` 会**停在一个 >1 的平台**；
- 若 `ψ_b` 全都一样（那 6.8 全是噪声）⇒ `D(τ) → 1`。

**这就是判别器：`D` 作为平均窗口长度 `τ` 的函数。**

| 曲线 | 读作 |
| :--- | :--- |
| `D(τ)` 单调降然后**平台在 6–7** | **结构真实**（不同的驻定态） |
| `D(τ)` 单调降**趋向 1** | **6.8 是噪声**，作废 |
| `D(τ)` 先降后**回升** | 有慢模（Goldstone 候选），时间窗还没跨过它 |

## 判据（写死）

- **W-0 仪器**：对照 `p_long=0.5` 在**所有** `τ` 上 `D ≈ 1`；
- **W-1 结构** ★★：`r=12` 的 **`D(512) ≥ 0.5 · D(8)`** ⇒ 平台高 ⇒ 结构真实；
- **W-2 噪声**：`D(512) < 1.5` ⇒ **`D=6.8` 作废**，只是瞬时涨落；
- **W-3 慢模**：若 `D(τ)` 非单调（降后回升），记下拐点，那是涨落的时间尺度。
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

OUT = _pathlib.Path("sweep_results/m6cd_fluctuation")
K = 4
T_HIST, T_SPONT = 1024, 2048
FAMS = list(range(8))
WINDOWS = (8, 16, 32, 64, 128, 256, 512)
REC = 512


def expand_dim(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


@torch.no_grad()
def cell(
    sd: int, p_long: float, g_local: float, radius: int, g_field: float, per_fam: int, dev: str
) -> dict:
    net = build_pools(sd, dev, K, 0.0, p_long=p_long)
    S = []
    for fam in FAMS:
        toks = make_family_hist(fam, sd * 809 + fam * 43 + 21, T_HIST, per_fam, dev)
        _r, snaps, _e = run_spont(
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
            field_radius=radius,
            g_field=g_field,
            g_local=g_local,
            record_len=REC,
        )
        S.append(snaps.cpu())
    snaps = torch.cat(S, 0)  # (B, N, REC)

    dcurve = {}
    for tau in WINDOWS:
        avg = snaps[:, :, -tau:].mean(2)
        dcurve[str(tau)] = expand_dim(avg)

    # 逐个体的时间自相关（滞后 1 与滞后 32）
    x = snaps.float()
    x = x - x.mean(2, keepdim=True)
    den = (x * x).sum(dim=(1, 2)).clamp(min=1e-12)
    c1 = float(((x[:, :, 1:] * x[:, :, :-1]).sum(dim=(1, 2)) / den).mean())
    lag = min(32, REC // 2)
    c32 = float(((x[:, :, lag:] * x[:, :, :-lag]).sum(dim=(1, 2)) / den).mean())

    return {
        "p_long": p_long,
        "g_local": g_local,
        "field_radius": radius,
        "g_field": g_field,
        "D_curve": dcurve,
        "D8": dcurve["8"],
        "D512": dcurve["512"],
        "ratio_512_8": dcurve["512"] / max(dcurve["8"], 1e-9),
        "autocorr_lag1": c1,
        "autocorr_lag32": c32,
        "firing": float(snaps.mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--per-fam", type=int, default=8)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    grid = [
        ("ctrl_p0.5", 0.5, 2.0, 8, 0.25),
        ("plong0_r8", 0.0, 2.0, 8, 0.25),
        ("plong0_r12", 0.0, 2.0, 12, 0.25),
    ]
    res: dict = {"windows": list(WINDOWS), "cells": []}
    for tag, pl, gl, fr, gf in grid:
        rows = [cell(sd, pl, gl, fr, gf, args.per_fam, dev) for sd in range(args.seeds)]
        curve = {
            str(t): float(torch.tensor([r["D_curve"][str(t)] for r in rows]).median())
            for t in WINDOWS
        }
        agg = {
            "tag": tag,
            "D_curve": curve,
            "ratio_512_8": float(torch.tensor([r["ratio_512_8"] for r in rows]).median()),
            "autocorr_lag1": float(torch.tensor([r["autocorr_lag1"] for r in rows]).median()),
            "autocorr_lag32": float(torch.tensor([r["autocorr_lag32"] for r in rows]).median()),
            "firing": float(torch.tensor([r["firing"] for r in rows]).median()),
            "rows": rows,
        }
        res["cells"].append(agg)
        print(
            f"  {tag:12s} D(τ): "
            + "  ".join(f"{t}:{curve[str(t)]:.2f}" for t in WINDOWS)
            + f"  | 自相关 lag1 {agg['autocorr_lag1']:+.3f} lag32 {agg['autocorr_lag32']:+.3f}"
            f" 发放 {agg['firing']:.4f}",
            flush=True,
        )
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
        )

    print("\n判：")
    ctrl = res["cells"][0]
    ok0 = all(ctrl["D_curve"][str(t)] < 1.3 for t in WINDOWS)
    print(
        f"  W-0 对照全 τ 上 D<1.3：{'过' if ok0 else '**不过**'}"
        f"（{max(ctrl['D_curve'].values()):.3f}）"
    )
    for c in res["cells"][1:]:
        r = c["ratio_512_8"]
        print(f"  {c['tag']:12s} D(512)/D(8) = {r:.3f}  D(512) = {c['D_curve']['512']:.3f}")
        if r >= 0.5:
            print("    W-1 过 ⇒ **平台高，结构真实**")
        elif c["D_curve"]["512"] < 1.5:
            print("    W-2 **不过 ⇒ D=6.8 作废，只是瞬时涨落**")
        else:
            print("    W-1 **不过**（衰减过半但平台仍 >1.5）⇒ 部分结构 + 部分涨落")
        cs = [c["D_curve"][str(t)] for t in WINDOWS]
        if any(cs[i + 1] > cs[i] + 0.05 for i in range(len(cs) - 1)):
            print("    W-3 **非单调**（降后回升）⇒ 存在慢模，时间窗还没跨过它")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
