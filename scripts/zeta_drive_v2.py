"""ζ 零点当驱动 · v2（2026-11-24）：把"GUE 间隔"这件事做对，再判一次。

v1（`zeta_drive.py`）的判据没过（zeros/poisson = 0.69），但它有一个**设计缺陷**：
把**前 20 个零点**的**值**线性映射到 [0.01, 0.45]，间隔统计没有**展开（unfolding）**，
而前 20 个零点的间隔远未进入 GUE 的平稳区（均值间隔 ∝ 1/log t，仍在增长）。
所以 v1 测的其实不是"GUE 间隔"，而是"三个不同的频率表"。

v2 改三处：

1. **展开**：用标准展开间隙 `s_n = (t_{n+1} - t_n)·log(t_n/2π)/(2π)`（均值≈1），
   再按累积和映射到 [0.01, 0.45]；
2. **更多零点**：用 scipy 的 `zetazero(n)` 取前 64 个；
3. **多点读出**：除 D（参与比）外，加**谱熵**与**自相关寿命**——
   间隔统计若真起作用，更可能先改变时间结构的谱，而不是单个数。

**判据（写在这里，跑完不改）**：
在**任一**（振幅 × 读出）格里，`zeros` 同时 ≥ `poisson` 与 `uniform` 的 **1.2 倍**，
且在 **3 个种子中至少 2 个**成立 ⇒ 记"间隔统计有影响"。
若相反方向（≤0.8 倍）成立 ⇒ 记"间隔统计有反向影响"。
两者都不成立 ⇒ 报"无可测影响"，并给出该格的效应区间（min/max 比值）。

用法：`python scripts/zeta_drive_v2.py --seeds 3`
"""

from __future__ import annotations

import argparse
import math
import pathlib
import statistics as st
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import itertools

import torch

from scripts.m6_pools import run_spont

F_LO, F_HI = 0.01, 0.45
N_FREQ = 65  # 65 个零点 → 64 个间隙 → 64 个频率


def _zeros(n: int = N_FREQ) -> list[float]:
    import mpmath

    return [float(mpmath.im(mpmath.zetazero(k))) for k in range(1, n + 1)]


def _from_gaps(gaps: list[float]) -> list[float]:
    """把（已展开的）间隙累积成频率表，映射到 [F_LO, F_HI]。"""
    acc, out = 0.0, []
    for g in gaps:
        acc += g
        out.append(acc)
    lo, hi = min(out), max(out)
    return [F_LO + (v - lo) / (hi - lo) * (F_HI - F_LO) for v in out]


def _gue_gaps(t: list[float]) -> list[float]:
    g = []
    for a, b in itertools.pairwise(t):
        g.append((b - a) * math.log(a / (2 * math.pi)) / (2 * math.pi))
    return g


def _signal(freqs: list[float], n: int, amp: float) -> torch.Tensor:
    tt = torch.arange(n, dtype=torch.float64)
    acc = torch.zeros(n, dtype=torch.float64)
    for i, f in enumerate(freqs):
        acc += torch.sin(2 * math.pi * f * tt + i * 1.7)
    return (amp * acc / math.sqrt(len(freqs))).float()


def _pr(snaps: torch.Tensor) -> float:
    z = snaps.permute(0, 2, 1).reshape(-1, snaps.shape[1]).float()
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    g = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(g).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def _spec_ent(snaps: torch.Tensor) -> float:
    x = snaps.permute(0, 2, 1).reshape(-1, snaps.shape[1]).float().mean(1)
    x = x - x.mean()
    spec = torch.fft.rfft(x).abs() ** 2
    if spec.numel() < 4:
        return 0.0
    spec = spec[1:]
    p = spec / spec.sum().clamp(min=1e-24)
    return float(-(p * p.clamp(min=1e-24).log()).sum() / math.log(p.numel()))


def _acf_life(snaps: torch.Tensor, max_lag: int = 64) -> float:
    x = snaps.permute(0, 2, 1).reshape(-1, snaps.shape[1]).float().mean(1)
    x = x - x.mean()
    den = (x * x).sum().clamp(min=1e-24)
    for lag in range(1, min(max_lag, x.numel() - 1)):
        c = (x[:-lag] * x[lag:]).sum() / den
        if float(c) < math.exp(-1.0):
            return float(lag)
    return float(max_lag)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--t-hist", type=int, default=256)
    ap.add_argument("--t-spont", type=int, default=512)
    a = ap.parse_args()
    zs = _zeros()
    zeros_f = _from_gaps(_gue_gaps(zs))
    n_f = N_FREQ - 1
    uniform_f = [F_LO + (F_HI - F_LO) * i / (n_f - 1) for i in range(n_f)]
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
    res: dict[tuple[str, float], list[tuple[float, float, float]]] = {}
    for amp in (0.15, 0.35, 0.70):
        for s in range(a.seeds):
            rng = torch.Generator().manual_seed(2000 + s)
            gaps_p = (-torch.log(1.0 - torch.rand(n_f - 1, generator=rng))).tolist()
            poisson_f = _from_gaps(gaps_p)
            for name, freqs in (("zeros", zeros_f), ("poisson", poisson_f), ("uniform", uniform_f)):
                sig = _signal(freqs, n, amp)
                _r, snaps, _ = run_spont(11 + s, drive_signal=sig, **base)
                res.setdefault((name, amp), []).append(
                    (round(_pr(snaps), 3), round(_spec_ent(snaps), 3), round(_acf_life(snaps), 1))
                )
    print("振幅 臂  D 中位 / 谱熵中位 / 自相关寿命中位")
    for amp in (0.15, 0.35, 0.70):
        for name in ("zeros", "poisson", "uniform"):
            v = res[(name, amp)]
            print(
                f"  {amp:.2f} {name:8s} D={st.median(x[0] for x in v):.3f} "
                f"H={st.median(x[1] for x in v):.3f} L={st.median(x[2] for x in v):.1f}"
            )
    print("\n判据核对（zeros / control，逐格；≥1.2 或 ≤0.8 才算）")
    verdict = "无"
    for amp in (0.15, 0.35, 0.70):
        for idx, label in enumerate(("D", "H", "L")):
            z = [x[idx] for x in res[("zeros", amp)]]
            p_ = [x[idx] for x in res[("poisson", amp)]]
            u = [x[idx] for x in res[("uniform", amp)]]
            wins = sum(1 for i in range(len(z)) if z[i] >= 1.2 * max(p_[i], u[i], 1e-9))
            rev = sum(1 for i in range(len(z)) if z[i] <= 0.8 * min(p_[i], u[i], 1e-9))
            print(
                f"  amp={amp:.2f} {label}: zeros中位/泊松中位={st.median(z) / max(st.median(p_), 1e-9):.2f} "
                f"/均匀={st.median(z) / max(st.median(u), 1e-9):.2f}  满足≥1.2的种子数 {wins}/{len(z)}，反向 {rev}"
            )
            if wins >= 2:
                verdict = "间隔统计有影响"
            elif rev >= 2 and verdict == "无":
                verdict = "间隔统计有反向影响"
    print(f"\n判决：{verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
