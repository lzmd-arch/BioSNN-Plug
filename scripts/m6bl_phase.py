"""M6bl：**相变要看全局** —— 序参量 / 易感性 / 关联长度 / 畴生长

## 用户 2026-11-17 的批评

> 「我认为相变的定义可能有误，或者是相变更应该考虑全局？
> 就像结晶会**传染**而不是只在局部。」

**批评成立，而且指出的是我那个量的结构性缺陷**：
`m6be` 的占用熵 `H` 是**对 64 个空间桶独立求平均**——
它按定义就把空间关联抹掉了。结晶不是"每个格子各自变有序"，
是**成核 + 畴壁推进**。用逐桶平均去看，只会看到平滑的弛豫。

## 换成全局量

| 量 | 定义 | 相变特征 |
| :--- | :--- | :--- |
| **序参量** `M` | 全格点局域序参量的均值 | —— |
| **易感性** `χ = N·Var_i(m_i)` | 序参量的**空间**涨落 | **临界点取峰** |
| **关联长度** `ξ` | 空间自关联的衰减尺度 | **临界点最大** |
| **最大连通畴** | 超阈值格点的 4-连通块 | 成核后增长 |
| **畴生长** | 有序分数 vs 时间 | `1−exp(−k tⁿ)`，`n>1` ⇒ 成核-生长 |

## 判据（写于跑之前）

- **P-0 仪器**：均匀场给出 `ξ ≈ 0`、最大畴 = 1；
- **P-1 易感性有峰** ★★：`χ` 随 `amp_gate` 先升后降（峰在中间 ⇒ 相变）；
  若单调 ⇒ **没有相变**；
- **P-2 关联长度随峰** ★：`ξ` 的峰位与 `χ` 的峰位相距 ≤ 1 档；
- **P-3 畴生长**：有序分数的时序拟合 `1−exp(−k tⁿ)`，报 `n`；
  `n > 1` ⇒ 成核-生长（"会传染"）；`n ≈ 1` ⇒ 简单弛豫。

**≥6 种子。**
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

OUT = _pathlib.Path("sweep_results/m6bl_phase")
K, SIDE = 4, 32
T_HIST, T_SPONT, T_LATE = 1024, 2048, 512
FAMS = list(range(8))
P_LONG = 0.5
N_BLOCK = 8


def grid_of(snaps: torch.Tensor) -> torch.Tensor:
    """`(B,N,T)` → `(B,T,SIDE,SIDE)` 的放电幅度图。"""
    B, _N, T = snaps.shape
    return snaps.reshape(B, SIDE, SIDE, T).permute(0, 3, 1, 2)


def order_stats(g: torch.Tensor, thr: float = 0.0) -> dict:
    """单个时间片 `(B,S,S)` → 序参量、易感性、关联长度、最大畴。

    **2026-11-17 更正（自查）**：初版对每个样本先**中心化**再**归一化**，
    于是 `M ≡ 0`、`Var ≡ 1`、`χ ≡ 常数` —— 正好把要测的涨落按定义抹掉了
    （冒烟里 `amp=0` 与 `amp=2` 给出逐位相同的数，就是这个信号）。

    正确做法：`σ_i = sign(a_i − median_i)`，**不居中、不归一**。
    `M = mean_i σ_i ∈ [−1,1]`；`χ = N·Var_i(σ_i)`。
    """
    B, S, _ = g.shape
    a = g.reshape(B, -1)
    med = a.median(dim=1, keepdim=True).values
    sig = torch.sign(a - med)  # ±1 或 0
    M = sig.mean(1)
    chi = (S * S) * sig.var(1)
    xi = []
    for b in range(B):
        mm = sig[b].reshape(S, S)
        vals = [
            float((mm * torch.roll(mm, d, 1)).mean()) for d in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
        ]
        zero = next((i for i, v in enumerate(vals) if v <= 0), len(vals))
        xi.append(float([1, 2, 3, 4, 6, 8, 12, 16, 24, 32][min(zero, 9)]))
    big = []
    for b in range(B):
        mask = (sig[b] > thr).reshape(S, S).tolist()
        seen = [[False] * S for _ in range(S)]
        best = 0
        for i in range(S):
            for j in range(S):
                if not mask[i][j] or seen[i][j]:
                    continue
                stack, size = [(i, j)], 0
                seen[i][j] = True
                while stack:
                    x, y = stack.pop()
                    size += 1
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx, ny = (x + dx) % S, (y + dy) % S
                        if mask[nx][ny] and not seen[nx][ny]:
                            seen[nx][ny] = True
                            stack.append((nx, ny))
                best = max(best, size)
        big.append(best)
    return {
        "M": float(M.abs().mean()),
        "chi": float(chi.mean()),
        "xi": sum(xi) / len(xi),
        "cluster": sum(big) / len(big),
    }


def growth_exponent(frac: list[float]) -> float:
    """把有序分数按 `1 − exp(−k t^n)` 拟合，返回 `n`（最小二乘 log-log）。"""
    import math

    xs, ys = [], []
    for i, f in enumerate(frac):
        if 0.02 < f < 0.98:
            xs.append(math.log(i + 1))
            ys.append(math.log(-math.log(max(1.0 - f, 1e-6))))
    if len(xs) < 3:
        return float("nan")
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-12 else float("nan")


@torch.no_grad()
def cell(seed: int, amp: float, per_fam: int, dev: str) -> dict:
    net = build_pools(seed, dev, K, 0.0, p_long=P_LONG)
    acc = {"M": [], "chi": [], "xi": [], "cluster": []}
    frac_by_block: list[list[float]] = [[] for _ in range(N_BLOCK)]
    for fam in FAMS:
        toks = make_family_hist(fam, seed * 809 + fam * 43 + 21, T_HIST, per_fam, dev)
        _, snaps, _ = run_spont(
            seed,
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
            field_radius=2,
            g_field=1.0,
            g_local=2.0,
            amp_gate=amp,
        )
        g = grid_of(snaps.cpu())  # (B,T,S,S)
        step = g.shape[1] // N_BLOCK
        for k in range(N_BLOCK):
            blk = g[:, k * step : (k + 1) * step].mean(1).abs().reshape(-1, SIDE * SIDE)
            sg = torch.sign(blk - blk.median(dim=1, keepdim=True).values)
            frac_by_block[k].append(float((sg > 0).float().mean()))
            st = order_stats(g[:, k * step : (k + 1) * step].mean(1).abs())
            for key in acc:
                acc[key].append(st[key])
    out = {k: sum(v) / len(v) for k, v in acc.items()}
    out["frac_series"] = [sum(x) / len(x) for x in frac_by_block]
    out["n_growth"] = growth_exponent(out["frac_series"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--amps", default="0,0.5,1,2,3,4,6,8")
    ap.add_argument("--per-fam", type=int, default=32)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    res: dict = {"cells": {}}
    for amp in [float(x) for x in args.amps.split(",")]:
        rows = [cell(sd, amp, args.per_fam, dev) for sd in range(args.seeds)]
        v = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0] if k != "frac_series"}
        v["frac_series"] = [
            sum(r["frac_series"][i] for r in rows) / len(rows) for i in range(N_BLOCK)
        ]
        v["rows"] = rows
        v["amp"] = amp
        res["cells"][f"amp={amp:g}"] = v
        print(
            f"  amp={amp:g}: 序参量 |M| {v['M']:.3f}  **χ {v['chi']:.3f}**  ξ {v['xi']:.2f}"
            f"  最大畴 {v['cluster']:.1f}/1024  生长指数 n {v['n_growth']:.2f}",
            "      有序分数时序 " + " ".join(f"{x:.2f}" for x in v["frac_series"]),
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
    chis = [(c[k]["amp"], c[k]["chi"]) for k in c]
    xis = [(c[k]["amp"], c[k]["xi"]) for k in c]
    print("  χ 曲线：" + "  ".join(f"{a:g}:{e:.3f}" for a, e in chis))
    pk = max(range(len(chis)), key=lambda i: chis[i][1])
    print(
        f"  P-1 易感性有峰：峰位 {chis[pk][0]:g} => {'过（中间峰 ⇒ 相变）' if 0 < pk < len(chis) - 1 else '不过（单调 ⇒ 无相变）'}"
    )
    px = max(range(len(xis)), key=lambda i: xis[i][1])
    print(
        f"  P-2 关联长度峰位 {xis[px][0]:g} vs χ 峰位 {chis[pk][0]:g} => {'过' if abs(px - pk) <= 1 else '不过'}"
    )
    ns = [(c[k]["amp"], c[k]["n_growth"]) for k in c]
    print("  P-3 畴生长指数 n：" + "  ".join(f"{a:g}:{x:.2f}" for a, x in ns))
    ok3 = [a for a, x in ns if x == x and x > 1.2]
    print(
        f"       n>1.2 的档：{ok3 or '无'} => {'过（成核-生长，「会传染」）' if ok3 else '不过（≈1 ⇒ 简单弛豫）'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
