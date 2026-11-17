"""M6ch：**在高维点上，个体差异还在基因组里吗？**

## 为什么这一臂重要

`m6bj` 在**低维工作点**（`D ≈ 1`）上量到：

- 换基因组的迹距离 = 噪声地板的 **3.32 倍**；
- 换出生熵的迹距离 = 地板的 **0.01 倍**（低 100 倍）。

⇒ **个体差异完全由基因组承载，状态里读不出个体。**

**但那条结论是在 `D ≈ 1` 上做的**（目标文档 §47.5 已写死：
"在 `D ≥ 3` 的工作点上，一切都要重测"）。

`m6ce` 现在判定 `r=12` 是**连续吸引子**——每个初值收敛到**它自己的**点。
连续吸引子会**放大**输入/初值的差别，所以很可能：

> **在高维点上，历史（输入）第一次变成个体差异的主要来源。**

## 三种距离

| 条件 | 变什么 | 不变什么 |
| :--- | :--- | :--- |
| **A 同基因组、不同历史** | 输入 token 序列 | 网络（基因组）|
| **B 不同基因组、同历史** | 网络（基因组）| 输入序列 |
| **C 同基因组、同历史** | 什么都不变 | — （确定性 ⇒ 应为 0，仪器自检）|

## 判据（写死）

- **I-0 仪器**：C 条件距离必须 ≈ 0（引擎是确定性的）；否则整臂作废；
- **I-1 低维点复现** ★：`ctrl` 档 `A ≪ B`（比值 < 0.3），与 `m6bj` 一致；
- **I-2 高维点翻转** ★★：`r=12` 档 `A / B > 0.5` ⇒ **历史在高维点上写进去了**；
- **I-3 随维数上升** ★★：`A/B` 从 `ctrl` 到 `r=12` **单调上升**。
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
from scripts.m6_pools import build_pools, rel, run_spont

OUT = _pathlib.Path("sweep_results/m6ch_individuality_highd")
K = 4
T_HIST, T_SPONT = 1024, 2048
PER_FAM = 8
N_VAR = 6
FAM = 0


@torch.no_grad()
def _run(net_seed: int, hist_seed: int, cfg: dict, dev: str) -> torch.Tensor:
    net = build_pools(net_seed, dev, K, 0.0, p_long=cfg["p_long"])
    toks = make_family_hist(FAM, hist_seed, T_HIST, PER_FAM, dev)
    return run_spont(
        net_seed,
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
        field_radius=cfg["radius"],
        g_field=cfg["g_field"],
        g_local=cfg["g_local"],
    )[0]


def _median_pair(rates: list[torch.Tensor]) -> float:
    ds = [rel(rates[i], rates[j]) for i in range(len(rates)) for j in range(i + 1, len(rates))]
    return float(torch.tensor(ds).median())


@torch.no_grad()
def cell(tag: str, p_long: float, g_local: float, radius: int, g_field: float, dev: str) -> dict:
    base_hist = FAM * 43 + 21
    cfg = {"p_long": p_long, "g_local": g_local, "radius": radius, "g_field": g_field}
    same_net = [_run(0, base_hist + i * 10007, cfg, dev) for i in range(N_VAR)]
    same_hist = [_run(i * 811, base_hist, cfg, dev) for i in range(N_VAR)]
    repeat = [_run(0, base_hist, cfg, dev) for _ in range(2)]

    A = _median_pair(same_net)
    B = _median_pair(same_hist)
    C = rel(repeat[0], repeat[1])
    return {
        "tag": tag,
        "p_long": p_long,
        "g_local": g_local,
        "field_radius": radius,
        "g_field": g_field,
        "A_history": A,
        "B_genome": B,
        "C_repeat": C,
        "ratio": A / max(B, 1e-12),
        "firing": float(same_net[0].mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    grid = [
        ("ctrl 低维", 0.5, 2.0, 8, 0.25),
        ("r=8", 0.0, 2.0, 8, 0.25),
        ("r=12 高维", 0.0, 2.0, 12, 0.25),
    ]
    res: dict = {"cells": []}
    for tag, pl, gl, fr, gf in grid:
        c = cell(tag, pl, gl, fr, gf, dev)
        res["cells"].append(c)
        print(
            f"  {tag:12s} A(同基因组换历史) {c['A_history']:.4f}  "
            f"B(换基因组) {c['B_genome']:.4f}  C(重复) {c['C_repeat']:.2e}  "
            f"**A/B {c['ratio']:.3f}**  发放 {c['firing']:.4f}",
            flush=True,
        )
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
        )

    print("\n判：")
    cs = res["cells"]
    print(
        f"  I-0 确定性自检 C：{max(c['C_repeat'] for c in cs):.2e} "
        + ("过" if max(c["C_repeat"] for c in cs) < 1e-6 else "**不过：引擎不确定**")
    )
    ctrl = cs[0]
    print(
        f"  I-1 低维点 A/B = {ctrl['ratio']:.3f} "
        + ("与 m6bj 一致（基因组主导）" if ctrl["ratio"] < 0.3 else "**与 m6bj 不一致**")
    )
    hi = cs[-1]
    print(
        f"  I-2 高维点 A/B = {hi['ratio']:.3f} "
        + ("⇒ **历史写进去了**" if hi["ratio"] > 0.5 else "⇒ 历史仍不主导")
    )
    ratios = [c["ratio"] for c in cs]
    mono = all(ratios[i] <= ratios[i + 1] + 0.05 for i in range(len(ratios) - 1))
    print(
        f"  I-3 比值曲线 {[round(x, 3) for x in ratios]}"
        + (" ⇒ 单调上升" if mono else " ⇒ **非单调**")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
