"""H-20-5 条件扫描：**腐化是相变，有滞回吗？**

原文：腐化 = 假真空相变，滞回宽度 = 腐化深度；噪声可逃。
可跑版本：用**外来共模驱动** `common_bias` 当"压力"，先升后降，每一步都从**上一步的末态**接着跑
（`return_state`），于是同一个压力值会出现两次：升程一次、降程一次。

判据（先写）：**在两个回归档（0.20、0.10）上，降程 `D_dev` 与升程的差都 ≥0.5 且同号**
⇒ 有滞回（历史依赖），腐化不是压力的即时函数；
若某个回归档差 <0.5 ⇒ 该档无滞回，整条判「不成立」。

用法：python scripts/hyp_conditions9.py
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools, run_spont

torch.set_num_threads(1)
T_HIST, T_SPONT, RL = 32, 192, 192
SEED = 613
LEVELS = (0.0, 0.10, 0.20, 0.30, 0.20, 0.10, 0.0)


def ddev(snaps: torch.Tensor) -> float:
    z = snaps.permute(0, 2, 1).reshape(-1, snaps.shape[1]).float()
    d = z - z.mean(0, keepdim=True)
    d = d / d.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = d @ d.T / d.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def main() -> None:
    net = build_pools(SEED, "cpu", 4, 0.0)
    hist = make_family_hist(0, 3000, T_HIST, 8, "cpu", conc=0.7)
    v0 = None
    path = []
    for lvl in LEVELS:
        out = run_spont(
            SEED,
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
            common_bias=lvl,
            v0=v0,
            return_state=True,
        )
        snaps, v0 = out[1], out[-1]
        dd = ddev(snaps)
        path.append((lvl, dd))
        print(f"  压力 {lvl:.2f}：D_dev {dd:5.2f}")
    asc = {lvl: dd for lvl, dd in path[:4]}
    desc = {lvl: dd for lvl, dd in path[4:] if lvl in asc}
    diffs = {lvl: desc[lvl] - asc[lvl] for lvl in desc}
    print("  升 vs 降：" + "，".join(f"{k:.2f} {diffs[k]:+.2f}" for k in sorted(diffs)))
    ok = all(abs(d) >= 0.5 for d in diffs.values()) and (
        all(d > 0 for d in diffs.values()) or all(d < 0 for d in diffs.values())
    )
    print(f"  ⇒ H-20-5 {'成立（有滞回）' if ok else '不成立（无滞回或方向不一致）'}")


if __name__ == "__main__":
    main()
