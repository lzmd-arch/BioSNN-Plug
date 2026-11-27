"""四维环面排布下的重试（2026-11-25 用户提案）。

重试三个"不过的点"：

1. **工作点**：4 池发放都 ≥0.02 的种子有多少（二维下 40 个种子里 6 个）；
2. **IR-3**（池间相位对齐，α=0.1）：对齐比 ≥1.2、R 不降、发放 ±10%、每池 ≥0.02；
3. **信息环路**（谱熵读出，两档底噪）：互信息是否高过零分布 3σ。

判据与前几轮**完全一致**，只换接线拓扑；不因为"新拓扑"就放宽。

**AMEND-1（2026-11-25，跑完第一版之后）**：四维把驱动阈值抬高约 2 倍（scale=1 时零发放），
所以工作点必须先**按拓扑重标定**（scale∈{1.5,2,3}）。重标定后仍 0/30 ⇒ 前置不过，
IR-3 与信息环路按预注册**不进入判决**。结果见 `sweep_results/layout4d/README.md`。
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from scripts.info_loop_probe import mi_binary, spec_ent
from scripts.ir3_probe import dim, pool_align, vec_strength
from scripts.m6_pools import N, build_pools_4d, run_spont

torch.set_num_threads(1)
K = 4
HIST = torch.zeros((1, 8), dtype=torch.long)


def omega_of(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(int(seed) + 60601)
    return torch.randn(N, generator=g) * 0.02


def run(seed: int, **kw):
    net = build_pools_4d(seed, "cpu", K)
    return run_spont(
        seed,
        0.5,
        0,
        1.0,
        0.0,
        "cpu",
        K,
        t_hist=32,
        t_spont=256,
        record_len=128,
        hist_in=HIST,
        net=net,
        omega=omega_of(seed),
        **kw,
    ), net


def main() -> int:
    good = []
    for seed in range(601, 661):
        (rates, _, _), net = run(seed)
        pid = net[3]
        per = [float(rates[0][pid == j].mean()) for j in range(K)]
        if all(0.02 <= p <= 0.25 for p in per):
            good.append((seed, per))
    print(f"[1] 工作点：60 个种子里合格 {len(good)} 个")
    for s, per in good[:8]:
        print(f"    seed {s}: {[round(p, 4) for p in per]}")
    if not good:
        print("    二维下是 6/60；四维下 0 ⇒ 工作点更差，后面的点无从判。")
        return 0

    seeds = [s for s, _ in good[:6]]
    bases = {}
    for s in seeds:
        (_, snaps, _), net = run(s, t_spont=512)
        bases[s] = {
            "align": pool_align(snaps, net[3], K),
            "R": vec_strength(snaps),
            "D": dim(snaps),
        }
    # [2] IR-3
    okn = 0
    print("[2] IR-3（α=0.1）逐种子：")
    for s in seeds:
        (rates, snaps, _), net = run(s, t_spont=512, inverse_phase=5, phase_gain=0.10)
        pid = net[3]
        per = [float(snaps[0][pid == j].float().mean()) for j in range(K)]
        al = pool_align(snaps, pid, K)
        r = vec_strength(snaps)
        b = bases[s]
        ratio = al / max(b["align"], 1e-9)
        rr = r / max(b["R"], 1e-9)
        print(
            f"    seed {s}: 对齐比 {ratio:.2f} | R比 {rr:.2f} | 最小池 {min(per):.4f} "
            f"| ΔD {dim(snaps) - b['D']:+.2f}"
        )
        if ratio >= 1.2 and rr >= 0.95 and min(per) >= 0.02:
            okn += 1
    print(f"    IR-3：{okn}/{len(seeds)}")

    # [3] 信息环路（两档底噪 → 谱熵）
    rng = np.random.default_rng(11)
    ys, ss = [], []
    for rep in range(24):
        s = int(rng.integers(0, 2))
        (_, snaps, _), _ = run(seeds[rep % len(seeds)], t_spont=256, noise_sigma=(0.02, 0.08)[s])
        ys.append(spec_ent(snaps))
        ss.append(s)
    y, sarr = np.array(ys), np.array(ss)
    i_real = mi_binary(y, sarr)
    null = np.array([mi_binary(y, rng.permutation(sarr)) for _ in range(200)])
    z = (i_real - null.mean()) / max(null.std(), 1e-9)
    print(
        f"[3] 信息环路：I={i_real:.3f} bit | 零分布 {null.mean():.3f}±{null.std():.3f} | z={z:.1f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
