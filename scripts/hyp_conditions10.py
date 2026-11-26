"""H-20-5 的**漂移对照**：同样 7 段、同样步数，但压力恒为 0。

H-20-5 的滞回探针看到：压力升到 0.30 再降回 0，`D_dev` 停在 3.52（起点 7.75）。
但"跑了 7×192 步"本身可能就带漂移。本对照给出同长度、同机体的基线轨迹。

判据（先写）：**对照在末段的 `D_dev` ≥ 起点 − 1.0** ⇒ 滞回真实（降程的 3.52 是压力造成的）；
**对照也掉到 4.8 以下** ⇒ 探针测的是漂移，H-20-5 降回「未测」。

用法：python scripts/hyp_conditions10.py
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
NSEG = 7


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
    vals = []
    for i in range(NSEG):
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
            common_bias=0.0,
            v0=v0,
            return_state=True,
        )
        snaps, v0 = out[1], out[-1]
        vals.append(ddev(snaps))
        print(f"  第 {i + 1} 段（压力 0）：D_dev {vals[-1]:5.2f}")
    drop = vals[0] - vals[-1]
    print(f"  起点 {vals[0]:.2f} → 末段 {vals[-1]:.2f}（掉 {drop:+.2f}）")
    ok = vals[-1] >= vals[0] - 1.0
    print(
        f"  ⇒ {'漂移不足以解释降程（H-20-5 的滞回成立）' if ok else '探针测到的是漂移，H-20-5 降回未测'}"
    )


if __name__ == "__main__":
    main()
