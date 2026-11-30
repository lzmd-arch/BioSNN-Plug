# ruff: noqa: N812, C408
"""找"最佳耦合点与数量"：扫 `b × g_local × gf × eta_gain`，按个体自己的标准判。

判据（**写于跑之前**，见 `research/sel/hypothesis-ledger.md` v102 预注册）：

1. **在耗散（个体级）**：`0.8·f_target ≤ firing ≤ 1.2·f_target`，带 = [0.064, 0.096]；
2. **稳（个体级）**：末 512 步切 8 段，段间发放率的标准差 `rate_sd`，跨 `b` 用它排序；
3. **有结构（群体级）**：`D = (Σλ)²/Σλ²` 于 `b×n` 发放矩阵，`D ≥ 1.5`，**只在同一 `b` 内看**
   （`D` 的上界就是 `b`，不能跨 `b` 排名）。

**噪声关掉**：`_noise_seq` 依赖 `b`，开着时不同 `b` 拿到的随机序列不同 ⇒ 不可比。
输入历史固定为**同一个 8 行历史的前 `b` 行**，行 `r` 的历史与 `b` 无关。

用法：`python scripts/find_coupling_point.py`
"""

from __future__ import annotations

import itertools
import json
import os
import pathlib
import statistics
import sys

# **必须在 import gpu_step 之前**：`_reject` 读它决定走不走 GPU
os.environ.setdefault("QS_STEP_BACKEND", "auto")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import scripts.hybrid_engine as HE  # noqa: E402
import scripts.m6_pools as M  # noqa: E402
from scripts import gpu_step  # noqa: E402
from scripts.hist_families import make_family_hist  # noqa: E402

OUT = ROOT / "sweep_results" / "coupling_search"
F_TARGET = 0.08
LO, HI = 0.8 * F_TARGET, 1.2 * F_TARGET
D_MIN = 1.5
T_IN = 1024
T_SP = 1536
REC = 512
NSEG = 8
SEEDS = (613, 617, 619, 623, 627)

BS = dict(
    scale=0.12, gf=0.2, g_local=0.1, theta=0.5, reset=0.5, r=3.0, rho=1.0, decay=0.9,
    tgain=0.3, fat_rho=0.9, pown=0.3, pfat=0.3, pcross=0.1, f_target=F_TARGET,
    ref_mode=0, t_spont=T_SP, p_pace=0.02, i_pace=0.5, hetero_tau=0.0016,
    field_scope="all", eta_gain=2.0, conv_radius=3, conv_gain=-0.307,
    basin_depth=0.08, basins=2.0, glia_gain=0.2, glia_target=0.06, glia_mode=3,
    slow_frac=0.15, slow_tau=120.0, slow_bias=0.02, noise_sigma=0.0,
    pool_tau_kappa=0.36, pool_tau_target=0.08, _k=4, law={}, _readout_n=REC,
)  # fmt: skip


def _d_of(rate_mat: np.ndarray) -> float:
    """`b×n` 发放矩阵的有效维数（`find_viable_band.py` 同式）。"""
    pn = rate_mat / np.clip(np.linalg.norm(rate_mat, axis=1, keepdims=True), 1e-24, None)
    gg = pn @ pn.T / pn.shape[0]
    ev = np.clip(np.linalg.svd(gg, compute_uv=False), 0.0, None)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def run_one(seed: int, b: int, gl: float, gf: float, eta: float) -> dict | None:
    net = M.build_pools(seed, "cpu", 4)
    n = int(net[3].numel())
    hist8 = make_family_hist(seed % 8, seed * 809 + 41, T_IN, 8, "cpu")
    hist = hist8[:b].contiguous()
    cfg = dict(BS, seed=seed, g_local=gl, gf=gf, eta_gain=eta)
    cfg["leak"] = HE.make_leak(seed, n, cfg["hetero_tau"], round(0.15 * n), cfg["slow_tau"])
    cfg["near_idx"] = np.ascontiguousarray(HE.make_near_idx(6, 32, 0.25), np.uint32)
    cfg["omega"] = np.asarray(
        (torch.randn(n, generator=torch.Generator().manual_seed(seed + 60601)) * 0.15).numpy(),
        np.float32,
    )
    why = gpu_step._reject(net, hist, cfg)
    if why:
        return None
    out = gpu_step.run_epoch(net, hist, cfg)
    tail = np.asarray(out["snaps_sp"], np.uint8)  # (b*n, REC)
    if tail.shape[1] < REC:
        return None
    sp = tail.reshape(b, n, REC).astype(np.float32)
    rate = sp.mean(axis=2)  # (b, n) 末 512 步的每个体发放率
    firing = rate.mean(axis=1)  # (b,)
    seg = sp.reshape(b, n, NSEG, REC // NSEG).mean(axis=(1, 3))  # (b, NSEG)
    rate_sd = seg.std(axis=1)  # (b,)
    return {
        "b": b,
        "g_local": gl,
        "gf": gf,
        "eta_gain": eta,
        "seed": seed,
        "firing": [float(x) for x in firing],
        "rate_sd": [float(x) for x in rate_sd],
        "D": _d_of(rate),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    grid = list(
        itertools.product((1, 2, 3, 4, 6, 8), (0.0, 0.25, 0.5, 1.0), (0.1, 0.25, 0.5), (-1.0, 2.0))
    )
    rows, skipped = [], 0
    for b, gl, gf, eta in grid:
        for sd in SEEDS:
            r = run_one(sd, b, gl, gf, eta)
            if r is None:
                skipped += 1
                continue
            rows.append(r)
        print(".", end="", flush=True)
    print()

    # 收成一格：带内比例（种子×行）、中位 rate_sd（只统计带内的行）、D 的中位（同 b 内）
    cells = []
    for b, gl, gf, eta in grid:
        rs = [r for r in rows if (r["b"], r["g_local"], r["gf"], r["eta_gain"]) == (b, gl, gf, eta)]
        if not rs:
            continue
        fr = [x for r in rs for x in r["firing"]]
        sd_ = [
            x for r in rs for x, f in zip(r["rate_sd"], r["firing"], strict=True) if LO <= f <= HI
        ]
        inband = [LO <= x <= HI for x in fr]
        cells.append(
            {
                "b": b,
                "g_local": gl,
                "gf": gf,
                "eta_gain": eta,
                "inband_frac": float(np.mean(inband)),
                "firing_med": float(statistics.median(fr)),
                "firing_min": float(min(fr)),
                "firing_max": float(max(fr)),
                "rate_sd_med_inband": float(statistics.median(sd_)) if sd_ else None,
                "D_med": float(statistics.median([r["D"] for r in rs])),
            }
        )

    cells.sort(key=lambda c: (-c["inband_frac"], c["rate_sd_med_inband"] or 9e9))
    (OUT / "result.json").write_text(
        json.dumps(
            {"band": [LO, HI], "D_min": D_MIN, "cells": cells, "raw": rows},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
        newline="\n",
    )
    print(f"格点 {len(grid)}，跑了 {len(rows)} 次，跳过 {skipped}（不被内核覆盖）\n")
    print(
        f"{'b':>2} {'g_loc':>5} {'gf':>4} {'eta':>5} {'带内比例':>8} {'发放中位':>8} {'最稳':>8} {'D中位':>6}"
    )
    for c in cells[:16]:
        sd_ = f"{c['rate_sd_med_inband']:.4f}" if c["rate_sd_med_inband"] else "  —  "
        print(
            f"{c['b']:>2} {c['g_local']:>5.2f} {c['gf']:>4.2f} {c['eta_gain']:>5.1f} "
            f"{c['inband_frac'] * 100:>7.0f}% {c['firing_med']:>8.4f} {sd_:>8} {c['D_med']:>6.2f}"
        )
    good = [c for c in cells if c["inband_frac"] > 0]
    print(f"\n带内比例 > 0 的格点：{len(good)} / {len(cells)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
