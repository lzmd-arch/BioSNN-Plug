"""T1：**仪器零假设**——我们的对话指纹到底看不看得见输入？

背景：生命环里 `dialog_sep` 六个个体全是 ≈1.00（分不开）。
两种解释：(a) 她分不开两个符号；(b) 我们的指纹（四个池的平均发放率）**从来就看不见输入**。

这个测试不需要新个体，也不改任何人的世界：同一张网络、同一初态、
常输入 `token 0` vs `token 1`（`w_in` 的两行随机电流，差异是最大的）。

判据（写死）：
  T1-1 跨输入指纹距离 > 5× 同输入重复的距离 ⇒ 仪器能看见输入；
  T1-2 ≤ 2× ⇒ **仪器失明**：此前所有 dialog 结论作废（含 0.496 与 1.00）；
  中间 ⇒ 记"弱"，按 T1-2 处理（不算通过）。
"""

from __future__ import annotations

import math
import sys

import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from scripts.m6_pools import N, build_pools, run_spont  # noqa: E402


def fingerprint(rates: torch.Tensor) -> list[float]:
    rm = rates.mean(0)
    q = max(1, rm.numel() // 4)  # law=instrument 指纹分块
    return [float(rm[i * q : (i + 1) * q].mean()) for i in range(4)]


def dist(a, b) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b, strict=False)))


def one(net, bit: int, seed: int, dev: str):
    hist = torch.full((1, 512), int(bit), dtype=torch.long, device=dev)
    out = run_spont(
        seed,
        math.exp(-1.0 / 20.0),
        seed,
        1.0,
        0.02,
        dev,
        hist_in=hist,
        t_hist=512,
        t_spont=256,
        net=net,
        record_len=256,
    )
    rates = out[0]
    return fingerprint(rates)


def main() -> int:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = build_pools(7, dev, 1, 0.0, p_long=0.0)
    cross, same = [], []
    fps = {}
    for seed in range(4):
        f0 = one(net, 0, seed, dev)
        f1 = one(net, 1, seed, dev)
        fps[(seed, 0)], fps[(seed, 1)] = f0, f1
        cross.append(dist(f0, f1))
    for seed in range(3):
        same.append(dist(fps[(seed, 0)], fps[(seed + 1, 0)]))
        same.append(dist(fps[(seed, 1)], fps[(seed + 1, 1)]))
    mc = sum(cross) / len(cross)
    ms = sum(same) / len(same)
    ratio = mc / ms if ms > 1e-12 else float("inf")
    print(f"N={N}  跨输入距离 {mc:.6g}  同输入重复 {ms:.6g}  比值 {ratio:.2f}")
    print(f"指纹样例 bit0={['%.5f' % x for x in fps[(0, 0)]]}")
    print(f"指纹样例 bit1={['%.5f' % x for x in fps[(0, 1)]]}")
    if ratio > 5.0:
        print("T1-1 成立：仪器能看见输入")
        return 0
    if ratio <= 2.0:
        print("T1-2 成立：**仪器失明**——此前 dialog 结论作废")
        return 2
    print("中间地带：记『弱』，按 T1-2 处理")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
