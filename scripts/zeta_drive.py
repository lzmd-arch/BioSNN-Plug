"""用 ζ 零点当驱动：反推 RH 里唯一能拿来用的东西（2026-11-22）。

**能反推出什么**：这份 Lean 证明是**自守表示论**的（Iwasawa 塔、Rallis seesaw、
Bost 斜率不等式、`PositivityTheory`/`HermitianCurvature`）——**没有算子**，
反推不出 Hilbert–Pólya 那一支。见 `design-rh-what-we-can-use.md`。

**能拿来用的**：零点本身的**谱**。Montgomery 的对关联是 GUE 型——能级互相排斥、没有简并。
而她的病正是**谱塌成少数模态**（D≈1.0 平区，五位个体）。

所以这个脚本做一件事：**同一条宽带驱动，只改频率间隔的统计性质**，看 D 动不动：

| 臂 | 频率 | 统计性质 |
| :--- | :--- | :--- |
| `zeros` | 前 20 个 ζ 零点线性映射到 [0.01, 0.45] | **GUE 型间隔**（线性映射保比值） |
| `uniform` | 20 个等距频率（同跨度） | 规则间隔 |
| `poisson` | 20 个随机频率（同跨度、同种子） | 泊松间隔 |
| `none` | 不给驱动 | 对照 |

**判据（先写在这里）**：若 `zeros` 的 D 中位 ≥ 1.2 × `poisson` 且 ≥ `uniform`，
才算"间隔统计有影响"；否则只报数字。

用法：`python scripts/zeta_drive.py --seeds 3`
"""

from __future__ import annotations

import argparse
import math
import pathlib
import statistics as st
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.m6_pools import run_spont

#: 前 20 个非平凡零点的虚部（标准表值）
ZEROS = [
    14.134725,
    21.022040,
    25.010858,
    30.424876,
    32.935062,
    37.586178,
    40.918719,
    43.327073,
    48.005151,
    49.773832,
    52.970321,
    56.446248,
    59.347044,
    60.831779,
    65.112544,
    67.079811,
    69.546402,
    72.067158,
    75.704691,
    77.144840,
]
F_LO, F_HI = 0.01, 0.45


def _map(vals: list[float]) -> list[float]:
    lo, hi = min(vals), max(vals)
    return [F_LO + (v - lo) / (hi - lo) * (F_HI - F_LO) for v in vals]


def _signal(freqs: list[float], n: int, amp: float = 0.35) -> torch.Tensor:
    t = torch.arange(n, dtype=torch.float64)
    acc = torch.zeros(n, dtype=torch.float64)
    for i, f in enumerate(freqs):
        acc += torch.sin(2 * math.pi * f * t + i * 1.7)
    return (amp * acc / math.sqrt(len(freqs))).float()


def _pr(snaps: torch.Tensor) -> float:
    """参与比（与 life_run 的 expand_dim 同口径）。"""
    z = snaps.permute(0, 2, 1).reshape(-1, snaps.shape[1]).float()
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    g = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(g).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--t-hist", type=int, default=256)
    ap.add_argument("--t-spont", type=int, default=512)
    a = ap.parse_args()
    zeros = _map(ZEROS)
    uniform = [F_LO + (F_HI - F_LO) * i / (len(ZEROS) - 1) for i in range(len(ZEROS))]
    base = {
        "alpha": 0.5,
        "hist_seed": 0,
        "scale": 1.0,
        "p": 0.02,
        "dev": "cpu",
        "t_hist": a.t_hist,
        "t_spont": a.t_spont,
        "record_len": 128,
    }
    n = a.t_hist + a.t_spont
    rows: dict[str, list[float]] = {"none": [], "zeros": [], "uniform": [], "poisson": []}
    for s in range(a.seeds):
        rng = torch.Generator().manual_seed(1000 + s)
        poisson = sorted(torch.rand(len(ZEROS), generator=rng).tolist())
        poisson = [F_LO + v * (F_HI - F_LO) for v in poisson]
        for name, freqs in (
            ("none", None),
            ("zeros", zeros),
            ("uniform", uniform),
            ("poisson", poisson),
        ):
            sig = None if freqs is None else _signal(freqs, n)
            _rates, snaps, _ = run_spont(7 + s, drive_signal=sig, **base)
            rows[name].append(round(_pr(snaps), 3))
    print("D（参与比），每条 3 个种子：")
    for k, v in rows.items():
        print(f"  {k:8s} {v}  中位 {round(st.median(v), 3)}")
    z, u, p_ = st.median(rows["zeros"]), st.median(rows["uniform"]), st.median(rows["poisson"])
    print(f"\nzeros / poisson = {z / max(p_, 1e-9):.2f}；zeros / uniform = {z / max(u, 1e-9):.2f}")
    print("判据（写在本文件头）：≥1.2 才算『间隔统计有影响』")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
