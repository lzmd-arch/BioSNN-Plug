"""I-3b 剂量搜索：慢抑制的幅度（预注册见 research/sel/prereg-i3b-dose.md）。

只给曲线，不设通过线：发放 / 真实族核秩 / 同世界核秩 随 `inh_gain` 的变化。
机体与探针配置与 I-3 首测逐项相同，只改 `inh_gain`。
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools, run_spont

torch.set_num_threads(1)

K, SEED, T = 4, 613, 512
N_OMEGA = 1024  # SEED 可被 --seeds 覆盖
GAINS = (0.0, 0.02, 0.05, 0.10, 0.20)
TAU = 20.0


def branching_of(snaps: torch.Tensor) -> float:
    """分支比 σ：用**偏离**算（与 life_run 同口径，原始计数会退化）。"""
    A = snaps.float().sum(dim=1).float()
    dev = A - A.mean(dim=1, keepdim=True)
    num = float((dev[:, :-1] * dev[:, 1:]).sum())
    den = float((dev[:, :-1] ** 2).sum())
    return num / den if den > 1e-9 else float("nan")


def rank_of(
    net, same: bool, gain: float, seed: int, omega=None
) -> tuple[float, float, float, float]:
    """关掉别的装置、只留慢抑制；返回 (核秩, 非对角质量, 平均发放, 分支比)。"""
    means, fires, brs = [], [], []
    for fam in range(8):
        dom = 0 if same else fam % 8
        hist = make_family_hist(dom, 1000 + fam, 32, 4, "cpu", conc=0.7)
        rates, snaps, _ = run_spont(
            seed,
            0.5,
            0,
            1.0,
            0.02,
            "cpu",
            K,
            t_hist=32,
            t_spont=T,
            record_len=256,
            hist_in=hist,
            net=net,
            inh_gain=gain,
            inh_tau=TAU,
            omega=omega,
        )
        means.append(rates.mean(0))
        fires.append(float(rates.mean()))
        brs.append(branching_of(snaps))
    M = torch.stack(means)
    Mn = M / M.norm(dim=1, keepdim=True).clamp(min=1e-9)
    G = Mn @ Mn.T
    ev = torch.linalg.svdvals(G).clamp(min=0)
    rank = float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))
    off = float(G[~torch.eye(8, dtype=torch.bool)].abs().mean())
    return rank, off, float(sum(fires) / len(fires)), float(sum(brs) / len(brs))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gains", default=",".join(str(g) for g in GAINS))
    ap.add_argument("--seeds", default=str(SEED))
    ap.add_argument("--omega-sigma", type=float, default=0.0, help=">0 = 复值引擎")
    a = ap.parse_args()
    gains = tuple(float(x) for x in a.gains.split(","))
    if 0.0 not in gains:  # 差分要以 gain=0 为基准，不能拿列表第一个当对照
        gains = (0.0, *gains)
    seeds = [int(x) for x in a.seeds.split(",")]
    print("seed   gain   发放     真实族秩  同世界秩  族间相似  分支比")
    for seed in seeds:
        net = build_pools(seed, "cpu", K, 0.0)
        _one(net, seed, gains, a.omega_sigma)
    return 0


def _one(net, seed: int, gains, omega_sigma: float = 0.0) -> None:
    om = None
    if omega_sigma > 0:
        om = (
            torch.randn(N_OMEGA, generator=torch.Generator().manual_seed(seed + 60601))
            * omega_sigma
        )
    rows = []
    for g in gains:
        rk, off, fire, br = rank_of(net, False, g, seed, om)
        sk, _, _, _ = rank_of(net, True, g, seed, om)
        flag = "" if 0.01 <= fire <= 0.20 else "  ⚠ 出带"
        nan = " ⚠ NaN" if (rk != rk or fire != fire) else ""
        print(
            f"{seed:4d}  {g:4.2f}  {fire:.4f}   {rk:6.2f}    {sk:6.2f}   {off:.3f}   {br:.3f}{flag}{nan}"
        )
        rows.append(
            {"gain": g, "firing": fire, "rank": rk, "same_rank": sk, "off": off, "branching": br}
        )
    d_rank = [r["rank"] - rows[0]["rank"] for r in rows]
    d_same = [r["same_rank"] - rows[0]["same_rank"] for r in rows]
    print("\ngain  Δ真实族  Δ同世界  Δ(真实−同世界)")
    for r, a, b in zip(rows, d_rank, d_same, strict=False):
        print(f"{r['gain']:4.2f}  {a:+7.2f}  {b:+7.2f}  {a - b:+7.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
