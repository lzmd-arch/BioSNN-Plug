"""H-22 条件扫描：**相消** vs **整体衰减**（预注册口径 RD-1 的可跑版本）。

假说：同等外来压制下，**相消**（只减掉外来共模）能保住她自己的结构，
而**整体衰减**（把世界连她自己一起调小）保不住。

引擎：`common_bias` = 均匀加到所有神经元的外来驱动（只有共模，没有结构）。
- **C 参照**：无外来驱动、无压制；
- **A 衰减**：`common_bias=c`，同时把输入尺度 ×0.5（世界连她的结构一起变弱）；
- **B 相消**：`common_bias=c`，`counter_mode=2`（只减共模，差分结构原样）。

读数：6 个输入族的**核秩**（去共模后的有效秩）——她还能不能分开不同的世界。

判据（先写）：**rank(B) ≥ rank(A) + 0.5 且 rank(B) ≥ rank(C) − 1.0** ⇒ 成立（结构被保住）；
若 rank(A) 与 rank(B) 都在 rank(C) 之下 1.0 以上 ⇒ 两种压制都保不住，判不成立。

用法：python scripts/hyp_conditions8.py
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
CONC = 0.0  # **无主导符号**：世界结构不能是共模，否则"减共模"会连世界一起减掉
SEED = 613
NFAM = 6
BIASES = (0.05, 0.15)


def kern_rank(scale: float, bias: float, counter: int) -> float:
    net = build_pools(SEED, "cpu", 4, 0.0)
    means = []
    for fam in range(NFAM):
        hist = make_family_hist(fam, 3000 + fam, T_HIST, 8, "cpu", conc=CONC)
        _, snaps, _ = run_spont(
            SEED,
            0.5,
            0,
            scale,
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
            counter_mode=counter,
        )
        z = snaps.permute(0, 2, 1).reshape(-1, snaps.shape[1]).float()
        means.append(z.mean(0))
    M = torch.stack(means)
    M = M - M.mean(0, keepdim=True)
    M = M / M.norm(dim=1, keepdim=True).clamp(min=1e-24)
    return _eff_rank(M @ M.T / M.shape[0])


def main() -> None:
    rc = kern_rank(1.0, 0.0, 0)
    print(f"=== H-22 相消 vs 衰减（机体 {SEED}）===")
    print(f"  C 参照（无驱动）     核秩 {rc:.2f}")
    ok_any = False
    for c in BIASES:
        ra = kern_rank(0.5, c, 0)
        rb = kern_rank(1.0, c, 2)
        ok = rb >= ra + 0.5 and rb >= rc - 1.0
        ok_any = ok_any or ok
        print(
            f"  c={c:.2f}  A 衰减 核秩 {ra:.2f}（{ra - rc:+.2f}） | "
            f"B 相消 核秩 {rb:.2f}（{rb - rc:+.2f}） {'✓' if ok else ''}"
        )
    print(f"  ⇒ H-22 {'成立（某档外来驱动下相消保住结构）' if ok_any else '不成立'}")


if __name__ == "__main__":
    main()
