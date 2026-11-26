"""条件扫描第四组：「多模场能提秩」（`hetero_tau` 异质 vs 池数 K）。

两条都在 2026-11-22 被判「否」，但**判它们的是同质条件**：
- 「多模场」当时扫 K=2/4/8，**每个池的 τ 相同** ⇒ 多出来的池只是同一个振子的副本，
  秩当然不动（3.03/3.09/2.92）。假说说的是「多模」——**异质才是"多模"**。
- 「装甲」当时只取一个慢层强度。

改成条件扫描：
- **多模**：K ∈ {1,2,4} × `hetero_tau` ∈ {0, 0.25}，用**核秩**（对 8 个输入族，去共模后
  有效秩）判读。判据（先写）：**异质条件下核秩比同质高 ≥0.5 且高于 K=1** ⇒ 成立。

用法：python hyp_conditions4.py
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
NFAM = 6


def kern_rank(K: int, hetero: float, seed: int = SEED) -> float:
    """对 NFAM 个输入族各跑一次，取各族末窗平均态，算去共模后的有效秩。"""
    net = build_pools(seed, "cpu", K, 0.0)
    means = []
    for fam in range(NFAM):
        hist = make_family_hist(fam, 3000 + fam, T_HIST, 8, "cpu", conc=0.7)
        _, snaps, _ = run_spont(
            seed,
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
            hetero_tau=hetero,
            pool_cross=0.0,
            pool_fat=0.0,
        )
        z = snaps.permute(0, 2, 1).reshape(-1, snaps.shape[1]).float()
        means.append(z.mean(0))
    M = torch.stack(means)  # (NFAM, N)
    M = M - M.mean(0, keepdim=True)  # 去共模：她分不分得开不同的世界
    M = M / M.norm(dim=1, keepdim=True).clamp(min=1e-24)
    return _eff_rank(M @ M.T / M.shape[0])


def main() -> None:
    print("=== 条件扫描：多模场（异质 τ）与装甲 ===")
    rows = {}
    for K in (1, 2, 4):
        for h in (0.0, 0.25):
            r = kern_rank(K, h)
            rows[(K, h)] = r
            print(f"  K={K} hetero_tau={h:.2f}：核秩 {r:.2f}")
    base = rows[(1, 0.0)]
    hits = [(K, h, r) for (K, h), r in rows.items() if h > 0 and r >= base + 0.5]
    print(f"  单模基准（K=1）核秩 {base:.2f}")
    print(
        f"  ⇒ {'多模场在 ' + str([(k, h) for k, h, _ in hits]) + ' 条件下成立' if hits else '所有条件下都不成立'}"
    )


if __name__ == "__main__":
    main()
