"""模拟量子储备池：固定幺正演化 + 线性读出（2026-11-21）。

**诚实边界**：这是**经典模拟**的状态向量（n 个量子比特），不是量子硬件。
它只回答一件事：**"固定演化 + 线性读出"这个结构与我们的经典储备池有没有可测差别**。
不声称量子优势。

结构：
- n=6 个量子比特，L 层随机单比特旋转 + 环形 CNOT（固定，不训练）；
- 输入：每个 token 编码成一个 X 旋转角，注入后演化、测 `<Z_i>` 与 `<Z_i Z_j>`；
- 读出：与经典储备池同一套岭回归。

用法：`python scripts/quantum_res.py`
"""

from __future__ import annotations

import argparse
import math
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.bio_all import make_task
from scripts.qrng_benefit import ridge_cv_acc


def _apply_1q(state: torch.Tensor, u: torch.Tensor, q: int, n: int) -> torch.Tensor:
    """在比特 q 上作用一个 2x2 酉矩阵。"""
    t = state.reshape([2] * n).movedim(q, 0)
    t = torch.tensordot(u, t, dims=([1], [0]))
    t = t.movedim(0, q)
    return t.reshape(-1)


def _cnot(state: torch.Tensor, a: int, b: int, n: int) -> torch.Tensor:
    """CNOT：按基矢置换实现（控制位 a、目标位 b）。"""
    idx = torch.arange(2**n)
    ctrl = (idx >> (n - 1 - a)) & 1
    swap = idx ^ (1 << (n - 1 - b))
    perm = torch.where(ctrl == 1, swap, idx)
    return state[perm]


class QuantumReservoir:
    def __init__(self, n: int = 6, layers: int = 3, seed: int = 0) -> None:
        self.n = n
        self.layers = layers
        g = torch.Generator().manual_seed(seed)
        self.angles = torch.rand(layers, n, generator=g) * 2 * math.pi
        self.zero = torch.zeros(2**n, dtype=torch.complex64)
        self.zero[0] = 1.0

    def evolve(self, token: int) -> torch.Tensor:
        st = self.zero.clone()
        # 输入编码：第一个比特上一个 X 旋转
        th = (float(token) % 64) / 64.0 * math.pi
        ux = torch.tensor(
            [
                [math.cos(th / 2), -1j * math.sin(th / 2)],
                [-1j * math.sin(th / 2), math.cos(th / 2)],
            ],
            dtype=torch.complex64,
        )
        st = _apply_1q(st, ux, 0, self.n)
        for layer in range(self.layers):
            for q in range(self.n):
                a = float(self.angles[layer, q])
                ry = torch.tensor(
                    [
                        [math.cos(a / 2), -math.sin(a / 2)],
                        [math.sin(a / 2), math.cos(a / 2)],
                    ],
                    dtype=torch.complex64,
                )
                st = _apply_1q(st, ry, q, self.n)
            for q in range(self.n):
                st = _cnot(st, q, (q + 1) % self.n, self.n)
        return st

    def observables(self, state: torch.Tensor) -> torch.Tensor:
        p = (state.abs() ** 2).real
        n = self.n
        out = []
        for q in range(n):
            z = 0.0
            for i in range(2**n):
                bit = (i >> (n - 1 - q)) & 1
                z += (1.0 if bit == 0 else -1.0) * float(p[i])
            out.append(z)
        for a in range(n):
            for b in range(a + 1, n):
                z = 0.0
                for i in range(2**n):
                    ba = (i >> (n - 1 - a)) & 1
                    bb = (i >> (n - 1 - b)) & 1
                    z += (1.0 if ba == bb else -1.0) * float(p[i])
                out.append(z)
        return torch.tensor(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--t", type=int, default=64)
    a = ap.parse_args()
    toks, states = make_task(a.batch, a.t, 2, 12345, "cpu")
    labels = states[:, -1].clone()
    qr = QuantumReservoir(n=6, layers=3, seed=7)
    feats = []
    for i in range(a.batch):
        acc = torch.zeros(21)
        for t in range(a.t):
            st = qr.evolve(int(toks[i, t]))
            acc += qr.observables(st)
        feats.append(acc / a.t)
    x = torch.stack(feats)
    acc = ridge_cv_acc(x, labels, folds=4)
    print(f"模拟量子储备池（6 qubit、21 个观测量）：CV 准确率 {acc:.3f}")
    print("对照是 scripts/qrng_benefit.py 里的经典储备池（约 0.765）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
