"""真随机源 vs 伪随机源：在我们的模拟里到底有没有收益（2026-11-21）。

**要分的两件事**：
1. **性能**：储备池 + 线性读出在任务上的准确率，两种种子源有没有差别；
2. **不可复现**：同一伪随机种子能重放，真随机源不能。

预期（跑之前写）：性能**没有**差别——两者都是统计均匀的；真随机买的是**不可复现**，不是分数。

用法：`python scripts/qrng_benefit.py --n 10 --batch 32`
"""

from __future__ import annotations

import argparse
import os
import pathlib as _pathlib
import statistics as st
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.bio_all import make_task
from scripts.m6_pools import build_pools, run_spont


def ridge_cv_acc(x: torch.Tensor, y: torch.Tensor, folds: int = 5, lam: float = 1.0) -> float:
    n = x.shape[0]
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    accs = []
    for k in range(folds):
        te = idx[k::folds]
        tr = torch.tensor([i for i in idx.tolist() if i not in set(te.tolist())])
        xtr, xte = x[tr], x[te]
        mu, sd = xtr.mean(0), xtr.std(0).clamp(min=1e-6)
        xtr = (xtr - mu) / sd
        xte = (xte - mu) / sd
        yhot = torch.nn.functional.one_hot(y[tr], num_classes=int(y.max()) + 1).float()
        d = xtr.shape[1]
        w = torch.linalg.solve(xtr.T @ xtr + lam * torch.eye(d), xtr.T @ yhot)
        pred = (xte @ w).argmax(1)
        accs.append(float((pred == y[te]).float().mean()))
    return sum(accs) / len(accs)


def one(seed: int, toks: torch.Tensor, phase: torch.Tensor) -> float:
    net = build_pools(seed, "cpu", 1, 0.0, 0.0)
    out = run_spont(
        seed,
        0.5,
        0,
        0.2,
        0.02,
        "cpu",
        1,
        0.0,
        0.0,
        -1.0,
        hist_in=toks,
        t_spont=toks.shape[1],
        record_len=128,
        net=net,
    )
    snaps = out[1].float()  # (B, N, T)
    feats = snaps.mean(dim=2)  # (B, N) 窗口平均发放
    return ridge_cv_acc(feats, phase)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--t", type=int, default=512)
    a = ap.parse_args()
    toks, states = make_task(a.batch, a.t, 2, 12345, "cpu")
    phase = states[:, -1].clone()  # 每个序列的末态族标签（0/1）
    res = {"prng": [], "urandom": []}
    for i in range(a.n):
        res["prng"].append(one(i, toks, phase))
        s = int.from_bytes(os.urandom(4), "big") % (2**31)
        res["urandom"].append(one(s, toks, phase))
    for k, v in res.items():
        print(
            f"{k:<8} 准确率 均值 {st.mean(v):.3f} 标准差 {st.pstdev(v):.3f} 范围 {min(v):.3f}-{max(v):.3f}"
        )
    diff = st.mean(res["urandom"]) - st.mean(res["prng"])
    se = (st.pstdev(res["prng"]) ** 2 / a.n + st.pstdev(res["urandom"]) ** 2 / a.n) ** 0.5
    print(
        f"差（真 − 伪）= {diff:+.3f}  SE≈{se:.3f}  {'无法区分' if abs(diff) < 2 * se else '有差异'}"
    )
    # 可复现性
    r1 = one(7, toks, phase)
    r2 = one(7, toks, phase)
    print(f"伪随机同种子两次：{r1:.4f} / {r2:.4f} {'✅ 可复现' if abs(r1 - r2) < 1e-9 else '❌'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
