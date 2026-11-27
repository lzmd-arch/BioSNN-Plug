"""三个借法 + 一个组合的第一次实测（2026-11-25）。

- **B（HDC/相位绑定）**：用引擎产出的状态快照当"条目"，XOR 绑定/解绑，测容量；
- **C（选择性扫描）**：把液态 τ 的递推写成**并行结合扫描**，与串行比对（数学等、逐位不等）；
- **组合（A+B）**：按池自适应 τ（A）打开，再看绑定记忆的容量与 D 是否一起变好。

判据（先落盘）：

- **B-1**：k=4 对绑定时，解绑恢复准确率 ≥0.95；
- **C-1**：并行扫描与串行递推的相对误差 ≤1e-5（数学上相等）；
- **C-2**：**不要求逐位**——并行改变了累加顺序，按本仓规矩它不能进引擎默认路径；
- **组合-1**：k=8 时，κ=0.5 的恢复准确率 **高于** κ=0（至少 +5pp），或 D 同时更高。
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from scripts.m6_pools import build_pools, run_spont

torch.set_num_threads(1)
K = 4


def snapshots(seed: int, kappa: float, n_items: int) -> torch.Tensor:
    """用引擎产生 n_items 个状态快照（不同输入种子 ⇒ 不同条目），返回 (n_items, N) 的 ±1 向量。"""
    net = build_pools(seed, "cpu", K, 0.0)
    pid = net[3]
    g = torch.Generator().manual_seed(seed + 60601)
    omega = torch.randn(int(pid.numel()), generator=g) * 0.02
    items = []
    for j in range(n_items):
        hist = torch.randint(0, 64, (1, 8), generator=torch.Generator().manual_seed(100 + j))
        kw = {"liquid_mode": 3, "liquid_kappa": kappa} if kappa > 0 else {}
        _, snaps, _ = run_spont(
            seed + j,
            0.5,
            0,
            1.0,
            0.0,
            "cpu",
            K,
            t_hist=32,
            t_spont=256,
            record_len=64,
            hist_in=hist,
            net=net,
            omega=omega,
            **kw,
        )
        vec = snaps[0].float().mean(1)  # (N,)
        items.append(torch.sign(vec - vec.mean()).clamp(min=-1.0).to(torch.int8))
    return torch.stack(items)


def bind_test(items: torch.Tensor, n_pairs: int) -> float:
    """HDC：绑定用逐元素乘，**叠加用多数表决**（这才是有限容量的来源；
    用 XOR 叠加是群运算，永远精确恢复，测不出容量）。"""
    keys = items[:n_pairs]
    vals = items[n_pairs : 2 * n_pairs]
    mem = (keys * vals).sum(0)  # 叠加（未二值化）
    mem = torch.sign(mem).clamp(min=-1.0, max=1.0)
    acc = []
    for k_, v_ in zip(keys, vals, strict=False):
        rec = torch.sign(mem * k_).clamp(min=-1.0, max=1.0)
        acc.append(float((rec == v_).float().mean()))
    return float(np.mean(acc))


def parallel_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """结合扫描：v_t = a_t v_{t-1} + b_t（矩阵形式，Hillis–Steele）。"""
    A, B = a.clone(), b.clone()
    T = a.numel()
    d = 1
    while d < T:
        A_shift = torch.cat([torch.ones(d), A[:-d]])
        B_shift = torch.cat([torch.zeros(d), B[:-d]])
        B = B + A * B_shift
        A = A * A_shift
        d *= 2
    return B


def serial_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    v = torch.zeros(())
    out = []
    for t in range(a.numel()):
        v = a[t] * v + b[t]
        out.append(v)
    return torch.stack(out)


def main() -> int:
    # ---- B：容量曲线 ----
    items = snapshots(613, 0.0, 128)
    print(f"条目：形状 {tuple(items.shape)} | +1 占比 {float((items > 0).float().mean()):.3f}")
    print("B（HDC 绑定，κ=0）容量：")
    for np_ in (2, 4, 8, 16, 32, 64):
        print(f"   k={np_:2d} 对：恢复准确率 {bind_test(items, np_):.3f}")

    # ---- C：并行 vs 串行 ----
    T = 64
    rng = torch.Generator().manual_seed(5)
    cur = torch.randn(T, generator=rng) * 0.5
    a = (1.0 - 0.05 * torch.sigmoid(2.0 * cur)).clamp(0.5, 0.999)  # 液态 τ：a 随输入变
    b = torch.randn(T, generator=rng)
    vs, vp = serial_scan(a, b), parallel_scan(a, b)
    rel = float((vs - vp).abs().max() / vs.abs().max().clamp(min=1e-9))
    print(
        f"\nC（选择性扫描）：串行 vs 并行 最大相对误差 {rel:.2e} | 逐位相同 {torch.equal(vs, vp)}"
    )

    # ---- 组合：A（按池 τ）× B（绑定容量） ----
    print("\n组合（A+B）：")
    for kappa in (0.0, 0.5):
        it = snapshots(613, kappa, 128)
        acc8 = bind_test(it, 8)
        acc4 = bind_test(it, 4)
        # D 用同一批快照估
        z = it.float()
        p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-9)
        ev = torch.linalg.svdvals(p @ p.T / z.shape[0]).clamp(min=0)
        D = float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))
        print(f"   κ={kappa:.1f}: k=4 恢复 {acc4:.3f} | k=8 恢复 {acc8:.3f} | 快照集 D={D:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
