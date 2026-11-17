"""M6bn：**秩-相干桥** —— 低秩集体通道里的相干活得更久吗

预注册：`research/sel/prereg-rank-coherence-bridge-v1.md`

`hold`（本线首次定义）= 微扰与对照的相对距离衰减到一半所需的步数。

## 第一版为什么作废

同一份 0.05 的扰动，在 D 档把状态打飞 0.80、在 A 档只有 0.108 ——
那不是退相干，是**跨吸引盆**；`rel` 停在 1 不是"相干活下来"，是两条轨迹从此在不同的态上。
四个档的 `rel0` 差 7 倍，**根本不可比**。

## 修法

1. **先把扰动标定到线性响应区**：每档自动缩放，使 `rel0 ≈ TARGET`；
2. **衰减到零 vs 停在平台**分开报：`plateau` 大 = 分岔，不是相干。
"""

from __future__ import annotations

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

OUT = _pathlib.Path("sweep_results/m6bn_rank_bridge")
K = 4
T_HIST, T_SPONT = 1024, 2048
P_LONG = 0.5
PROBE = 0.05
TARGET = 0.10  # 线性响应区的目标初始相对距离
RANKS = {
    "A_g1_l0": {"g_field": 1.0, "g_local": 0.0, "field_radius": 32},
    "B_mid": {"g_field": 0.5, "g_local": 1.0, "field_radius": 8},
    "C_mid2": {"g_field": 0.25, "g_local": 2.0, "field_radius": 4},
    "D_g0_l2": {"g_field": 0.0, "g_local": 2.0, "field_radius": 2},
}


def rel_series(sp: torch.Tensor, sc: torch.Tensor) -> list[float]:
    out = []
    for t in range(sp.shape[2]):
        a, b = sp[:, :, t], sc[:, :, t]
        den = 0.5 * (float(a.norm()) + float(b.norm())) + 1e-12
        out.append(float((a - b).norm()) / den)
    return out


def half_life(series: list[float]) -> float:
    if not series or series[0] <= 0:
        return float("nan")
    target = 0.5 * series[0]
    for i, v in enumerate(series):
        if v <= target:
            return float(i)
    return float("inf")


@torch.no_grad()
def _pair(seed: int, cfg: dict, per_fam: int, dev: str, mag: float, net):
    """跑对照 + 扰动两条轨迹，返回 `(pert_snaps, control_snaps)`。"""
    toks = make_family_hist(0, seed * 809 + 21, T_HIST, per_fam, dev)
    common = {
        "hist_in": toks,
        "t_spont": T_SPONT,
        "net": net,
        "field_radius": cfg["field_radius"],
        "g_field": cfg["g_field"],
        "g_local": cfg["g_local"],
    }
    control = run_spont(seed, 0.5, 0, 0.7, 0.02, dev, K, 0.0, 0.0, -1.0, **common)
    mask = torch.zeros(N, device=dev)
    mask[: N // 2] = 1.0
    v_add = (mag * mask).unsqueeze(0).expand(toks.shape[0], N)
    pert = run_spont(seed, 0.5, 0, 0.7, 0.02, dev, K, 0.0, 0.0, -1.0, v_add=v_add, **common)
    return pert, control


@torch.no_grad()
def cell(seed: int, cfg: dict, per_fam: int, dev: str) -> dict:
    net = build_pools(seed, dev, K, 0.0, p_long=P_LONG)
    # 第一步：标定扰动到线性响应区
    pp, pc = _pair(seed, cfg, per_fam, dev, PROBE, net)
    rel_probe = rel_series(pp[1].cpu(), pc[1].cpu())[0]
    mag = PROBE * (TARGET / rel_probe) if rel_probe > 1e-9 else PROBE
    pert, control = _pair(seed, cfg, per_fam, dev, mag, net)
    series = rel_series(pert[1].cpu(), control[1].cpu())
    return {
        "rel0": series[0],
        "rel_end": series[-1],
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

    res: dict = {"cells": {}}
    for tag, cfg in RANKS.items():
        rows = [cell(sd, cfg, args.per_fam, dev) for sd in range(args.seeds)]
        v = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
        v["rows"] = rows
        v["cfg"] = cfg
        res["cells"][tag] = v
        print(
            f"  {tag:9s}: PR {v['pr']:7.2f}  标定扰动 {v['mag']:.4f}  rel0 {v['rel0']:.3f}"
            f" → 末 {v['rel_end']:.4f}（平台 {v['plateau']:.3f}）"
            f"  **hold {v['hold']:.1f} 步**  发放 {v['firing']:.4f}",
            flush=True,
        )
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1, default=float),
            encoding="utf-8",
            newline=chr(10),
        )

    print("")
    print("判：")
    c = res["cells"]
    good = [k for k, v in c.items() if v["plateau"] < 0.2]
    bifurc = [k for k, v in c.items() if v["plateau"] >= 0.2]
    print(f"  R-0 仪器（扰动衰减到零、非分岔）：{good}；**分岔档** {bifurc or '无'}")
    if len(good) < 2:
        print("     ⇒ 可用档不足，作废（扰动仍跨盆）")
        return 0
    if "A_g1_l0" in good and "D_g0_l2" in good:
        ha, hd = c["A_g1_l0"]["hold"], c["D_g0_l2"]["hold"]
        if math.isfinite(ha) and math.isfinite(hd):
            ratio = ha / max(hd, 1e-9)
            verdict = "过（桥活）" if ratio >= 3 else ("**桥断**" if 0.7 < ratio < 1.4 else "不过")
            print(f"  R-1 桥活（τ_A/τ_D ≥ 3）：{ha:.0f}/{hd:.0f} = **{ratio:.2f}×** => {verdict}")
    pts = [
        (math.log(c[k]["pr"]), math.log(max(c[k]["hold"], 1e-9))) for k in good if c[k]["pr"] > 0
    ]
    if len(pts) >= 3:
        n = len(pts)
        mx = sum(p[0] for p in pts) / n
        my = sum(p[1] for p in pts) / n
        den = sum((x - mx) ** 2 for x, _ in pts)
        slope = sum((x - mx) * (y - my) for x, y in pts) / max(den, 1e-12)
        print(
            f"  R-2 定量：log τ vs log PR 斜率 {slope:+.2f} => "
            f"{'过（τ ∝ 1/秩）' if -1.5 <= slope <= -0.5 else '不过'}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
