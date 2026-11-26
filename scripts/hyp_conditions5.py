"""H-21 的归因补测：`D_dev` 的抬升来自**跨池竞争**还是**池内疲劳**？

第一轮条件扫描里 `pool_cross` 与 `pool_fat` 被设成同一个数（都 = cross），
两者都能解释 6.18 → 10.6–15.2 的跳变。这里做 2×2：K=2，(cross, fat) ∈ {0, 0.3}²。

判据（先写）：**只有 cross=0.3 & fat=0 也抬升 ⇒ 竞争是充分原因**；
若只有 fat 抬升，则 H-21 应改写成「疲劳造结构」，不是「竞争造结构」。

用法：python hyp_conditions5.py
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools, run_spont

torch.set_num_threads(1)
T_HIST, T_SPONT, RL = 32, 512, 256


def ddev(K: int, cross: float, fat: float) -> float:
    net = build_pools(613, "cpu", K, 0.0)
    hist = make_family_hist(0, 3000, T_HIST, 8, "cpu", conc=0.7)
    _, snaps, _ = run_spont(
        613,
        0.5,
        0,
        1.0,
        0.02,
        "cpu",
        K,
        t_hist=T_HIST,
        t_spont=T_SPONT,
        record_len=RL,
        hist_in=hist,
        net=net,
        theta=0.08,
        pool_cross=cross,
        pool_fat=fat,
    )
    z = snaps.permute(0, 2, 1).reshape(-1, snaps.shape[1]).float()
    d = z - z.mean(0, keepdim=True)
    d = d / d.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = d @ d.T / d.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def main() -> None:
    print("=== H-21 归因：竞争 vs 疲劳（K=2）===")
    grid = {}
    for cross in (0.0, 0.3):
        for fat in (0.0, 0.3):
            grid[(cross, fat)] = ddev(2, cross, fat)
            print(f"  cross={cross:.1f} fat={fat:.1f}：D_dev {grid[(cross, fat)]:5.2f}")
    base = grid[(0.0, 0.0)]
    print(f"  基准（无交互）D_dev {base:.2f}")
    print(
        f"  ⇒ 竞争单独抬高 {grid[(0.3, 0.0)] - base:+.2f}；疲劳单独抬高 {grid[(0.0, 0.3)] - base:+.2f}"
    )
    ok = grid[(0.3, 0.0)] - base >= 0.5
    print(f"  H-21 归因 ⇒ {'竞争是充分原因' if ok else '竞争不足以单独解释，需改写'}")


if __name__ == "__main__":
    main()
