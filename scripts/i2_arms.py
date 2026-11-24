"""I-2 的发育臂（B0/B1）：训练后**关掉 β 与 η** 再测核秩。

判据（`prereg-inverse-device-i2-developmental.md`）：D-1 训练后关掉算符，核秩 ≥ 对照 +0.5。

用法：`python scripts/i2_arms.py --arc <档案> --epochs 10`
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools, run_spont

torch.set_num_threads(1)


def load(arc: pathlib.Path):
    d = json.loads(arc.read_text(encoding="utf-8"))
    body = d.get("body") or {}
    net_seed = int(d.get("net_seed") or 0)
    base = build_pools(net_seed, "cpu", 4, 0.0)
    w_in = torch.tensor(body["w_in"], dtype=torch.float32).reshape(base[0].shape)
    pre = torch.tensor(body["pre"], dtype=torch.long).reshape(base[1].shape)
    wrec = torch.tensor(body["wrec"], dtype=torch.float32).reshape(base[2].shape)
    return net_seed, (w_in, pre, wrec, base[3])


def rank_of(
    net, net_seed: int, n_fam: int = 8, t: int = 512, same: bool = False
) -> tuple[float, float]:
    """关掉算符测跨世界核秩（与 kernel_rank.py 同口径的最小版）。

    `same=True` 时所有族用同一个主导符号（只换抽样种子）⇒ 噪声地板（D-3）。
    """
    means = []
    for fam in range(n_fam):
        dom = 0 if same else fam % 8
        hist = make_family_hist(dom, 1000 + fam, 32, 4, "cpu", conc=0.7)
        rates, _, _ = run_spont(
            net_seed,
            0.5,
            0,
            1.0,
            0.02,
            "cpu",
            4,
            t_hist=32,
            t_spont=t,
            record_len=128,
            hist_in=hist,
            net=net,
        )
        means.append(rates.mean(0))
    M = torch.stack(means)
    Mn = M / M.norm(dim=1, keepdim=True).clamp(min=1e-9)
    G = Mn @ Mn.T
    ev = torch.linalg.svdvals(G).clamp(min=0)
    rank = float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))
    off = G[~torch.eye(n_fam, dtype=torch.bool)].abs().mean()
    return rank, float(off)


def train(net, net_seed: int, epochs: int, eta: float, beta: float) -> list[float]:
    fires = []
    for ep in range(epochs):
        hist = make_family_hist(ep % 8, 2000 + ep, 32, 4, "cpu", conc=0.7)
        rates, _, _ = run_spont(
            net_seed,
            0.5,
            0,
            1.0,
            0.02,
            "cpu",
            4,
            t_hist=32,
            t_spont=512,
            record_len=128,
            hist_in=hist,
            net=net,
            inverse_beta=beta,
            inverse_modes=4,
            inv_eta=eta,
        )
        fires.append(float(rates.mean()))
    return fires


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arc", type=pathlib.Path, required=True)
    ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args()
    print("臂  训练后（关掉 β 与 η）核秩 / 非对角质量")
    for name, eta in (("B0 对照", 0.0), ("B1 η=0.02", 0.02)):
        net_seed, net = load(a.arc)
        fires = train(net, net_seed, a.epochs, eta, 0.8)
        rank, off = rank_of(net, net_seed)
        srank, soff = rank_of(net, net_seed, same=True)
        import statistics as _st

        print(
            f"{name}: 真实族 核秩 {rank:.2f}/非对角 {off:.3f} | "
            f"同世界 核秩 {srank:.2f}/非对角 {soff:.3f} | 训练发放中位 {_st.median(fires):.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
