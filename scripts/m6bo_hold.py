"""M6bo：**`hold` 第三版** —— 量的是子系统，不是整条轨迹

## 前两版错在哪

`m6bn` 量的是**两条完整轨迹之间的距离**。在非线性系统里它被**混沌**主导：
- 封闭系统里距离不衰减 ⇒ `hold = ∞`（用户指出的自洽性检查）；
- 高秩档看到的是距**增长** ⇒ 那是轨迹分岔，不是退相干。

**标准定义**（用户 2026-11-17）：
> **`hold` = 分辨力半衰期 = 退相干时间。**

衰减的是**分支条件态（环境态）的重叠**——这要求**先分系统-环境**。

## 本版的做法

扰动 **A 半球**，逐时刻算 `ρ_A(t)`（A 半球的约化密度矩阵），
量 `½Tr|ρ_A(t) − ρ_A'(t)|`。它降到噪声地板 = **子系统分辨不出自己在哪一支**
= 信息已泄到环境 = **退相干**。

## 仪器闸门（用户第 3 点的单调版本）

本引擎**无法表达真正的封闭系统**（复位 `−z·0.5` 与漏电写死在核心里）。
所以用单调版本：

> **越接近封闭（时间常数 τ 越大），`hold` 必须越长。** 反之 ⇒ 仪器错。

## 参数化（用户第 2 点）

每次报 `hold` 必带三元组 **(初态, 扰动方向, 度量)**。
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import json
import math
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, _pathlib.Path(__file__).resolve().parents[1].as_posix())

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import N, build_pools, run_spont
from scripts.m6v_dimension import pr_of

OUT = _pathlib.Path("sweep_results/m6bo_hold")
K = 4
T_HIST, T_SPONT = 1024, 2048
P_LONG = 0.5
PROBE = 0.05
TARGET = 0.10
#: 子系统大小。512 维 × 8 样本时两个约化态几乎正交，迹距离恒为 1 —— 必须小
SUB = 32
RANKS = {
    "A_g1_l0": {"g_field": 1.0, "g_local": 0.0, "field_radius": 32, "hetero_tau": 0.0},
    "B_mid": {"g_field": 0.5, "g_local": 1.0, "field_radius": 8, "hetero_tau": 0.0},
    "C_mid2": {"g_field": 0.25, "g_local": 2.0, "field_radius": 4, "hetero_tau": 0.0},
    "D_g0_l2": {"g_field": 0.0, "g_local": 2.0, "field_radius": 2, "hetero_tau": 0.0},
}
#: 开放性阶梯（越大越接近封闭）
OPENNESS = {"slow20": 0.0, "slow54": 1.0}


def reduced_trace_distance(sp: torch.Tensor, sc: torch.Tensor, idx: torch.Tensor) -> list[float]:
    """逐时刻的 `½Tr|ρ_A − ρ_A'|`，用 2B×2B 的 Gram 精确求（`A^T D A` 与 `D A A^T D` 同谱）。"""
    B = sp.shape[0]
    D = torch.cat([torch.ones(B), -torch.ones(B)]).diag()
    out = []
    for t in range(sp.shape[2]):
        X = torch.cat([sp[:, idx, t], sc[:, idx, t]])  # (2B, nA)
        X = X / X.norm(dim=1, keepdim=True).clamp(min=1e-24)
        M = D @ (X @ X.T) @ D / B
        out.append(0.5 * float(torch.linalg.eigvalsh(M).abs().sum()))
    return out


def half_life(series: list[float]) -> float:
    if not series or series[0] <= 1e-9:
        return float("nan")
    target = 0.5 * series[0]
    for i, v in enumerate(series):
        if v <= target:
            return float(i)
    return float("inf")


@torch.no_grad()
def _pair(seed: int, cfg: dict, per_fam: int, dev: str, mag: float, net):
    toks = make_family_hist(0, seed * 809 + 21, T_HIST, per_fam, dev)
    common = {
        "hist_in": toks,
        "t_spont": T_SPONT,
        "net": net,
        "field_radius": cfg["field_radius"],
        "g_field": cfg["g_field"],
        "g_local": cfg["g_local"],
        "hetero_tau": cfg.get("hetero_tau", 0.0),
    }
    control = run_spont(seed, 0.5, 0, 0.7, 0.02, dev, K, 0.0, 0.0, -1.0, **common)
    mask = torch.zeros(N, device=dev)
    mask[:SUB] = 1.0
    v_add = (mag * mask).unsqueeze(0).expand(toks.shape[0], N)
    pert = run_spont(seed, 0.5, 0, 0.7, 0.02, dev, K, 0.0, 0.0, -1.0, v_add=v_add, **common)
    return pert, control


@torch.no_grad()
def cell(seed: int, cfg: dict, per_fam: int, dev: str) -> dict:
    net = build_pools(seed, dev, K, 0.0, p_long=P_LONG)
    idx = torch.arange(SUB, device=dev)  # **子系统必须远小于样本数**，否则迹距离一上来就饱和
    pp, pc = _pair(seed, cfg, per_fam, dev, PROBE, net)
    d0 = reduced_trace_distance(pp[1].cpu(), pc[1].cpu(), idx.cpu())[0]
    mag = PROBE * (TARGET / d0) if d0 > 1e-9 else PROBE
    pert, control = _pair(seed, cfg, per_fam, dev, mag, net)
    series = reduced_trace_distance(pert[1].cpu(), control[1].cpu(), idx.cpu())
    return {
        "d0": series[0],
        "d_end": series[-1],
        "plateau": sum(series[-8:]) / 8,
        "hold": half_life(series),
        "mag": mag,
        "pr": pr_of(control[0].cpu()),
        "firing": float(control[0].mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--per-fam", type=int, default=16)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    print(
        "  三元组：(初态=自发期对照态, 扰动方向=前 SUB 个神经元 v_add, 度量=该子系统的约化态迹距离)"
    )

    # --- 仪器闸门：开放性单调 ---
    print("")
    print("  闸门：越接近封闭，hold 必须越长")
    gate = {}
    for tag, ht in OPENNESS.items():
        cfg = dict(RANKS["A_g1_l0"])
        cfg["hetero_tau"] = ht
        rows = [cell(sd, cfg, args.per_fam, dev) for sd in range(args.seeds)]
        v = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
        gate[tag] = v
        print(
            f"    {tag} (hetero_tau={ht}): d0 {v['d0']:.4f} → 末 {v['d_end']:.4f}"
            f"  **hold {v['hold']:.1f}**  发放 {v['firing']:.4f}",
            flush=True,
        )

    res: dict = {"gate": gate, "cells": {}}
    print("")
    for tag, cfg in RANKS.items():
        rows = [cell(sd, cfg, args.per_fam, dev) for sd in range(args.seeds)]
        v = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
        v["rows"] = rows
        v["cfg"] = cfg
        res["cells"][tag] = v
        print(
            f"  {tag:9s}: PR {v['pr']:7.2f}  扰动 {v['mag']:.4f}  d0 {v['d0']:.4f}"
            f" → 末 {v['d_end']:.4f}（平台 {v['plateau']:.3f}）  **hold {v['hold']:.1f}**",
            flush=True,
        )
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1, default=float),
            encoding="utf-8",
            newline=chr(10),
        )

    print("")
    print("判：")
    h_slow, h_fast = gate["slow54"]["hold"], gate["slow20"]["hold"]
    ok_gate = h_slow > h_fast if math.isfinite(h_slow) and math.isfinite(h_fast) else True
    print(
        f"  R-0a 开放性方向（τ 大 ⇒ hold 长）：{h_slow:.1f} vs {h_fast:.1f} => "
        f"{'过' if ok_gate else '**不过 ⇒ 仪器错，作废**'}"
    )
    good = [k for k, v in res["cells"].items() if v["plateau"] < 0.2]
    print(
        f"  R-0b 可用档（平台 <0.2）：{good}；分岔档 "
        f"{[k for k in res['cells'] if k not in good] or '无'}"
    )
    if len(good) >= 2 and "A_g1_l0" in good and "D_g0_l2" in good:
        ha, hd = res["cells"]["A_g1_l0"]["hold"], res["cells"]["D_g0_l2"]["hold"]
        if math.isfinite(ha) and math.isfinite(hd):
            r = ha / max(hd, 1e-9)
            print(
                f"  R-1 桥活（τ_A/τ_D ≥ 3）：{ha:.0f}/{hd:.0f} = **{r:.2f}×** => "
                f"{'过（桥活）' if r >= 3 else ('**桥断**' if 0.7 < r < 1.4 else '不过')}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
