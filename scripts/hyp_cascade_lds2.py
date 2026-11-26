"""挂起项① 的一轮（v2）：显式构造 w_in 的**能力**读数（v1 的 1-NN 是仪器错）。

v1 的错误：每族只取 1 个样本，留一 1-NN **没有同类邻居**，准确率恒为 0——
那是构造出的 0，不是结果。v2 改成每族 6 个样本、24 点的留一 centroid。

判据（跑前写死）：显式构造（dft / halton）在**两个机体种子上**
`centroid ≥ random − 0.05` ⇒ 经验上不劣于随机；任一不过 ⇒ 记为"能力轴不成立"。
核秩同时报（v1 已报过：dft/halton 3/3 不低于随机）。

用法：python scripts/hyp_cascade_lds2.py
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from scripts.hist_families import make_family_hist
from scripts.kernel_rank import _eff_rank
from scripts.m6_pools import build_pools, run_spont

torch.set_num_threads(1)
T_HIST, T_SPONT, RL = 32, 384, 192
NFAM, NTRIAL = 4, 6
SEEDS = (613, 4242)
N_SYM = 8


def _halton(i: int, base: int) -> float:
    f, r = 1.0, 0.0
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def construct(kind: str, w_in: torch.Tensor) -> torch.Tensor:
    if kind == "random":
        return w_in
    w = w_in.clone()
    N = w.shape[1]
    target = float(w[:N_SYM].norm(dim=1).mean())
    if kind == "dft":
        idx = torch.arange(N, dtype=w.dtype)
        rows = []
        for k in range(1, 5):
            rows.append(torch.cos(2 * np.pi * k * idx / N))
            rows.append(torch.sin(2 * np.pi * k * idx / N))
        m = torch.stack(rows[:N_SYM])
    elif kind == "halton":
        bases = (2, 3, 5, 7, 11, 13, 17, 19)
        m = torch.stack(
            [torch.tensor([_halton(i + 1, b) for i in range(N)], dtype=w.dtype) for b in bases]
        )
        m = m * 2.0 - 1.0
    else:
        raise ValueError(kind)
    m = m / m.norm(dim=1, keepdim=True).clamp(min=1e-9) * target
    w[:N_SYM] = m.to(w.device, w.dtype)
    return w


def measure(seed: int, kind: str) -> tuple[float, float]:
    net = build_pools(seed, "cpu", 4, 0.0)
    net = (construct(kind, net[0]), net[1], net[2], net[3])
    feats, labels = [], []
    fam_means = []
    for fam in range(NFAM):
        acc = []
        for k in range(NTRIAL):
            hist = make_family_hist(fam, 3000 + fam * 100 + k, T_HIST, 8, "cpu", conc=0.7)
            _, snaps, _ = run_spont(
                seed,
                0.5,
                0,
                1.0,
                0.02,
                "cpu",
                4,
                t_hist=T_HIST,
                t_spont=T_SPONT,
                record_len=RL,
                hist_in=hist,
                net=net,
                theta=0.08,
            )
            z = snaps.permute(0, 2, 1).reshape(-1, snaps.shape[1]).float().mean(0)
            feats.append(z)
            labels.append(fam)
            acc.append(z)
        fam_means.append(torch.stack(acc).mean(0))
    X = torch.stack(feats)
    M = torch.stack(fam_means)
    M = M - M.mean(0, keepdim=True)
    N = M / M.norm(dim=1, keepdim=True).clamp(min=1e-24)
    rank = _eff_rank(N @ N.T / N.shape[0])
    # 留一 centroid
    Z = (X - X.mean(0)) / X.std(0).clamp(min=1e-6)
    correct = 0
    for i in range(len(Z)):
        d = ((Z - Z[i]) ** 2).sum(1)
        d[i] = float("inf")
        if labels[int(d.argmin())] == labels[i]:
            correct += 1
    return rank, correct / len(Z)


def main() -> None:
    res = {}
    for s in SEEDS:
        for k in ("random", "dft", "halton"):
            r, a = measure(s, k)
            res[(s, k)] = (r, a)
            print(f"  seed={s:5d} {k:7s} 核秩 {r:5.2f} | 留一 centroid {a:.2f}")
    for k in ("dft", "halton"):
        ok = sum(1 for s in SEEDS if res[(s, k)][1] >= res[(s, "random")][1] - 0.05)
        print(
            f"  {k:7s} 能力轴：{ok}/{len(SEEDS)} ⇒ {'不劣于随机' if ok == len(SEEDS) else '有种子更差'}"
        )


if __name__ == "__main__":
    main()
