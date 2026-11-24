"""IR-3 的工作点标定：找到 **4 个池发放都 ≥0.02** 的种子与输入尺度。

判据（写死）：每个池的发放 ∈ [0.02, 0.25]；否则该格不合格。
扫描：种子 × 输入尺度 `scale`；复值引擎 σ_ω=0.02。
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.m6_pools import N, build_pools, run_spont

torch.set_num_threads(1)
SEEDS = (613, 701, 702, 800, 900)
SCALES = (1.0, 1.4, 1.8, 2.2)
K = 4


def main() -> int:
    hist = torch.zeros((1, 8), dtype=torch.long)
    good = []
    print("种子  scale  各池发放（K=4）              最小   判决")
    for seed in SEEDS:
        net = build_pools(seed, "cpu", K, 0.0)
        pid = net[3]
        g = torch.Generator().manual_seed(int(seed) + 60601)
        omega = torch.randn(N, generator=g) * 0.02
        for sc in SCALES:
            rates, _, _ = run_spont(
                seed,
                0.5,
                0,
                sc,
                0.0,
                "cpu",
                K,
                t_hist=32,
                t_spont=256,
                record_len=128,
                hist_in=hist,
                net=net,
                omega=omega,
            )
            per = [float(rates[0][pid == j].mean()) for j in range(K)]
            ok = all(0.02 <= p <= 0.25 for p in per)
            print(
                f"{seed:5d} {sc:4.1f}  "
                + "  ".join(f"{p:.4f}" for p in per)
                + f"  {min(per):.4f}  {'合格' if ok else '不合格'}"
            )
            if ok:
                good.append((seed, sc, per))
    print("\n合格格数：", len(good))
    for seed, sc, per in good:
        print(f"  seed={seed} scale={sc} 各池={[round(p, 4) for p in per]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
