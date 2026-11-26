"""H-30：两场门控能改善状态多样性（`gate_w` / `gate_hyst`）。

原状态：入口 2026-11-22 才有，从未跑过任何个体 ⇒ 未测。
判据（先写）：**门控打开后核秩比关掉时高 ≥0.5，且两类门控（无迟滞/有迟滞）里至少一类成立**
⇒ 记「在 (gate_w, gate_hyst) 条件下成立」。

读数用核秩（对 4 个输入族、去共模）——与「多模」那批同一把尺子，便于对照。

用法：python scripts/hyp_conditions7.py
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.hist_families import make_family_hist
from scripts.kernel_rank import _eff_rank
from scripts.m6_pools import build_pools, run_spont

torch.set_num_threads(1)
T_HIST, T_SPONT, RL = 32, 384, 192
SEED = 613
NFAM = 4


def kern_rank(gate_w: float, gate_hyst: float) -> float:
    net = build_pools(SEED, "cpu", 4, 0.0)
    means = []
    for fam in range(NFAM):
        hist = make_family_hist(fam, 3000 + fam, T_HIST, 8, "cpu", conc=0.7)
        _, snaps, _ = run_spont(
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
            gate_w=gate_w,
            gate_hyst=gate_hyst,
            gate_tau=8.0 if gate_w else 0.0,
            # **门控要有东西可门**：不给场时 gate_w>0 会把驱动整体换成 0，
            # 核秩塌成 0 是我的设置退化，不是假说失败（2026-11-26 第一版踩过）。
            g_field=0.5,
            g_local=0.5,
        )
        z = snaps.permute(0, 2, 1).reshape(-1, snaps.shape[1]).float()
        means.append(z.mean(0))
    M = torch.stack(means)
    M = M - M.mean(0, keepdim=True)
    M = M / M.norm(dim=1, keepdim=True).clamp(min=1e-24)
    return _eff_rank(M @ M.T / M.shape[0])


def main() -> None:
    print("=== H-30 两场门控 vs 状态多样性（机体 613，K=4）===")
    base = kern_rank(0.0, 0.0)
    print(f"  门控关：核秩 {base:.2f}")
    hits = []
    for gw in (0.05, 0.15):
        for gh in (0.0, 0.3):
            r = kern_rank(gw, gh)
            print(f"  gate_w={gw:.2f} gate_hyst={gh:.1f}：核秩 {r:.2f}（{r - base:+.2f}）")
            if r >= base + 0.5:
                hits.append((gw, gh, r))
    print(
        f"  ⇒ H-30 {'在 ' + str([(a, b) for a, b, _ in hits]) + ' 条件下成立' if hits else '所有条件下都不成立'}"
    )


if __name__ == "__main__":
    main()
