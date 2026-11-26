"""挂起项① 的一轮：**显式构造的 w_in 能否替代随机投影**（2026-11-27）。

纪律：这是**经验轮**，不是触发条件。触发条件写死为"出现已过评审、偏差界覆盖我们维度的显式构造"，
本轮只回答"工程上它会不会更差"，不回答"它有没有保证"。

判据（跑前写死）：
- 对每种显式构造，在 3 个机体种子上比 **核秩**（4 个输入族）与 **能力**（centroid，8 族）；
- **可行**：至少 2/3 个种子上 `核秩 ≥ 随机 − 0.2` 且 `centroid ≥ 随机 − 0.05`；
- 全都不行 ⇒ 显式构造在此工作点劣于随机，挂起项① 的直接替代路线收窄（改走"正交化现有随机行"）。

构造（都填 `w_in` 的前 8 行，范数对齐到原随机行的均值）：
- `random`：原样（基线）；
- `hadamard`：1024×1024 Hadamard 的前 8 行（正交 ±1）；
- `dft`：cos/sin 基的前 8 行（频率 1–4）；
- `halton`：8 维 Halton（基 2,3,5,7,11,13,17,19）映射到 [-1,1]，按神经元铺开。

用法：python scripts/hyp_cascade_lds.py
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
NFAM = 4
SEEDS = (613, 4242, 1024)
N_SYM = 8


def hadamard(n: int) -> np.ndarray:
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def _halton(i: int, base: int) -> float:
    f, r = 1.0, 0.0
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def construct(kind: str, w_in: torch.Tensor) -> torch.Tensor:
    w = w_in.clone()
    N = w.shape[1]
    target = float(w[:N_SYM].norm(dim=1).mean())
    if kind == "random":
        return w
    if kind == "hadamard":
        h = hadamard(max(N, 2))[:N_SYM, :N]
        m = torch.tensor(h, dtype=w.dtype)
    elif kind == "dft":
        idx = torch.arange(N, dtype=w.dtype)
        rows = []
        for k in range(1, 5):
            rows.append(torch.cos(2 * np.pi * k * idx / N))
            rows.append(torch.sin(2 * np.pi * k * idx / N))
        m = torch.stack(rows[:N_SYM])
    elif kind == "halton":
        bases = (2, 3, 5, 7, 11, 13, 17, 19)
        rows = []
        for b in bases:
            rows.append(torch.tensor([_halton(i + 1, b) for i in range(N)], dtype=w.dtype))
        m = torch.stack(rows) * 2.0 - 1.0
    else:
        raise ValueError(kind)
    m = m / m.norm(dim=1, keepdim=True).clamp(min=1e-9) * target
    w[:N_SYM] = m.to(w.device, w.dtype)
    return w


def measure(seed: int, kind: str) -> tuple[float, float]:
    """返回（核秩, 能力 centroid 的近似——用 8 族均值态的 1-NN LOO 分开率）。"""
    net = build_pools(seed, "cpu", 4, 0.0)
    net = (construct(kind, net[0]), net[1], net[2], net[3])
    means, labels = [], []
    for fam in range(8):
        hist = make_family_hist(fam, 3000 + fam, T_HIST, 8, "cpu", conc=0.7)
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
        z = snaps.permute(0, 2, 1).reshape(-1, snaps.shape[1]).float()
        means.append(z.mean(0))
        labels.append(fam)
    M = torch.stack(means)
    M = M - M.mean(0, keepdim=True)
    N = M / M.norm(dim=1, keepdim=True).clamp(min=1e-24)
    rank = _eff_rank(N @ N.T / N.shape[0])
    # 1-NN 留一
    d = torch.cdist(M, M)
    d.fill_diagonal_(float("inf"))
    nn = d.argmin(dim=1)
    acc = float((torch.tensor(labels)[nn] == torch.tensor(labels)).float().mean())
    return rank, acc


def main() -> None:
    kinds = ("random", "hadamard", "dft", "halton")
    res = {k: {} for k in kinds}
    for s in SEEDS:
        for k in kinds:
            res[k][s] = measure(s, k)
            r, a = res[k][s]
            print(f"  seed={s:5d} {k:9s} 核秩 {r:5.2f} | 1-NN {a:.2f}")
    print("  判据（每构造 vs random，至少 2/3 种子）：")
    for k in kinds[1:]:
        ok = sum(
            1
            for s in SEEDS
            if res[k][s][0] >= res["random"][s][0] - 0.2
            and res[k][s][1] >= res["random"][s][1] - 0.05
        )
        print(f"    {k:9s} 过 {ok}/3 ⇒ {'可行（经验）' if ok >= 2 else '不可行'}")


if __name__ == "__main__":
    main()
