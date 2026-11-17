"""M6ci：个体性的**载体扫描** —— 同一个差异，写进不同变量，谁能活下来

## 为什么不是"出生熵"

`m6bj` 已经把话写死（README 第 64–67 行）：

> **快变量**：初值 `v`、瞬时发放 —— 被渠道化冲掉（实测：出生熵 **0.01× 地板**）
> **慢变量**（`gain`、`wrec`/STDP、固有频率 `ω_n`）—— 时间常数大 1–2 个量级
> **记忆住在慢变量里，不在快变量里。下一轮应把出生熵写进 `ω_n` 或 `gain` 再量迹距离。**

**那一轮从未跑。** 本臂就是它：不换问题，只换载体。

## 四个载体（同一个基因组，只在一个载体上不同）

| 载体 | 类型 | 怎么写 |
| :--- | :--- | :--- |
| `v0` | **快**：初值膜电位 | 小的初始扰动 |
| `tau` | **慢**：固有时间常数分布 | `hetero_tau` 两档 |
| `wrec` | **慢/结构**：递归权重 | 权重上的乘性抖动 |
| `hist` | **历史**：输入序列 | 换一条同族输入 |

## 判据（写死）

**在 `t_spont = 512` 与 `2048` 各量一次**，看差异是**衰减**还是**存活**：

- **K-0 仪器**：每个载体的 `rel(512)` 必须 **≥ 0.02**，否则"衰减"无从谈起；
- **K-1 快载体被冲掉** ★★：`persist(v0) < 0.5`；
- **K-2 慢载体存活** ★★：`persist(wrec) ≥ 0.8` 或 `persist(tau) ≥ 0.8`；
- **K-3 排序** ★：`persist(v0) < persist(慢载体)`。

`persist = rel(2048) / rel(512)`。
"""

from __future__ import annotations

import argparse
import json
import pathlib as _pathlib
import sys as _sys
from functools import partial

_sys.path.insert(0, _pathlib.Path(__file__).resolve().parents[1].as_posix())

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import N, build_pools, rel, run_spont

OUT = _pathlib.Path("sweep_results/m6ci_carrier_scan")
K = 4
T_HIST = 1024
T_SHORT, T_LONG = 512, 2048
PER_FAM = 8
FAM = 0
G_FIELD, RADIUS, G_LOCAL, P_LONG = 0.25, 12, 2.0, 0.0


@torch.no_grad()
def _run(net, v0, toks, t_spont: int, dev: str, hetero: float = 0.0) -> torch.Tensor:
    return run_spont(
        0,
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
        t_spont=t_spont,
        net=net,
        v0=v0,
        hetero_tau=hetero,
        field_radius=RADIUS,
        g_field=G_FIELD,
        g_local=G_LOCAL,
    )[0]


@torch.no_grad()
def _pair(tag: str, run_a, run_b) -> dict:
    """同一条输入、两个个体，在两个时间点各量一次距离。"""
    a_s, b_s = run_a(T_SHORT), run_b(T_SHORT)
    a_l, b_l = run_a(T_LONG), run_b(T_LONG)
    short = rel(a_s, b_s)
    long = rel(a_l, b_l)
    return {
        "carrier": tag,
        "rel_short": short,
        "rel_long": long,
        "persist": long / max(short, 1e-9),
        "firing": float(a_l.mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    res: dict = {"cells": []}
    for sd in range(args.seeds):
        base = build_pools(sd, dev, K, 0.0, p_long=P_LONG)
        w_in, pre, wrec, pid = base
        gen = torch.Generator(device=dev).manual_seed(sd * 4441 + 7)
        toks = make_family_hist(FAM, sd * 809 + 21, T_HIST, PER_FAM, dev)
        toks_b = make_family_hist(FAM, sd * 809 + 9001, T_HIST, PER_FAM, dev)
        zeros = torch.zeros(PER_FAM, N, device=dev)

        d_v0 = args.eps * torch.randn(PER_FAM, N, generator=gen, device=dev)
        jitter = 1.0 + args.eps * torch.randn(wrec.shape, generator=gen, device=dev)
        net_w = (w_in, pre, wrec * jitter, pid)

        carriers = [
            (
                "v0(快)",
                partial(_run, base, zeros, toks, dev=dev),
                partial(_run, base, d_v0, toks, dev=dev),
            ),
            (
                "wrec(结构)",
                partial(_run, base, zeros, toks, dev=dev),
                partial(_run, net_w, zeros, toks, dev=dev),
            ),
            (
                "tau(慢)",
                partial(_run, base, zeros, toks, dev=dev, hetero=0.05),
                partial(_run, base, zeros, toks, dev=dev, hetero=0.15),
            ),
            (
                "hist(历史)",
                partial(_run, base, zeros, toks, dev=dev),
                partial(_run, base, zeros, toks_b, dev=dev),
            ),
        ]
        for tag, ra, rb in carriers:
            c = _pair(tag, ra, rb)
            c["seed"] = sd
            res["cells"].append(c)
            print(
                f"  seed{sd} {c['carrier']:12s} rel(512) {c['rel_short']:.4f}  "
                f"rel(2048) {c['rel_long']:.4f}  **persist {c['persist']:.2f}**  "
                f"发放 {c['firing']:.4f}",
                flush=True,
            )
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
        )

    print("\n判：")
    agg: dict[str, dict] = {}
    for tag in ("v0(快)", "tau(慢)", "wrec(结构)", "hist(历史)"):
        rows = [c for c in res["cells"] if c["carrier"] == tag]
        agg[tag] = {
            "rel_short": float(torch.tensor([r["rel_short"] for r in rows]).median()),
            "persist": float(torch.tensor([r["persist"] for r in rows]).median()),
        }
        print(
            f"  {tag:12s} rel(512) {agg[tag]['rel_short']:.4f}  persist {agg[tag]['persist']:.2f}"
        )
    ok0 = all(a["rel_short"] >= 0.02 for a in agg.values())
    print(f"  K-0 每个载体 rel(512) ≥ 0.02：{'过' if ok0 else '**不过**'}")
    p_v0 = agg["v0(快)"]["persist"]
    print(f"  K-1 v0 被冲掉：{'过' if p_v0 < 0.5 else '**不过**'}（persist {p_v0:.2f}）")
    slow = max(agg["tau(慢)"]["persist"], agg["wrec(结构)"]["persist"])
    print(f"  K-2 慢载体存活：{'过' if slow >= 0.8 else '**不过**'}（{slow:.2f}）")
    print(f"  K-3 排序：{'过' if p_v0 < slow else '**不过**'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
