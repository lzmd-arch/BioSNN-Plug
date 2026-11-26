"""G1 判据：星形胶质式的**逐神经元乘性增益缓冲**，能否在强驱动下把发放拉回带内并保住世界可分性。

判据（`design-glia-v1.md` §G1-1，跑前写死）：
- 关胶质、强共模驱动（`common_bias=1.0`）：发放 ≥0.4（饱和）且核秩 ≤1.0；
- 开胶质后：发放 ∈ [0.01, 0.20] 且核秩 ≥ 无驱动参照 −1.0 ⇒ **成立**；
- 若所有 κ 都做不到（要么仍饱和、要么核秩塌）⇒ 不成立，照登。

用法：python scripts/hyp_glia_g1.py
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


def measure(
    bias: float, gain: float, tau: float = 100.0, target: float = 0.0, mode: int = 1
) -> tuple[float, float]:
    """返回（核秩, 平均发放）。"""
    net = build_pools(SEED, "cpu", 4, 0.0)
    means, fires = [], []
    for fam in range(NFAM):
        hist = make_family_hist(fam, 3000 + fam, T_HIST, 8, "cpu", conc=0.7)
        rates, snaps, _ = run_spont(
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
            common_bias=bias,
            glia_gain=gain,
            glia_tau=tau,
            glia_target=target,
            glia_mode=mode,
        )
        z = snaps.permute(0, 2, 1).reshape(-1, snaps.shape[1]).float()
        means.append(z.mean(0))
        fires.append(float(rates.mean()))
    M = torch.stack(means)
    M = M - M.mean(0, keepdim=True)
    M = M / M.norm(dim=1, keepdim=True).clamp(min=1e-24)
    return _eff_rank(M @ M.T / M.shape[0]), sum(fires) / len(fires)


def main() -> None:
    ref, ref_fire = measure(0.0, 0.0)
    print(f"无驱动参照：核秩 {ref:.2f}，发放 {ref_fire:.4f}")
    base, base_fire = measure(1.0, 0.0)
    print(f"强驱动、关胶质：核秩 {base:.2f}，发放 {base_fire:.4f}")
    hits = []
    for g, tgt in ((0.3, 0.10), (0.6, 0.10), (0.6, 0.05)):
        r, f = measure(1.0, g, target=tgt)
        ok = 0.01 <= f <= 0.20 and r >= ref - 1.0
        print(
            f"  κ={g:.1f} 目标={tgt:.2f}：核秩 {r:.2f}（参照 {r - ref:+.2f}），发放 {f:.4f} {'✓' if ok else ''}"
        )
        if ok:
            hits.append((g, tgt))
    opened = base_fire >= 0.4 and base <= 1.0
    print(
        f"  关胶质的饱和条件：发放 {base_fire:.3f} ≥0.4 且核秩 {base:.2f} ≤1.0 ⇒ {'成立' if opened else '不成立'}"
    )
    print(
        f"  ⇒ G1 {'成立（κ=' + str(hits) + ' 把发放拉回带内且保住可分性）' if hits else '不成立'}"
    )


if __name__ == "__main__":
    main()
