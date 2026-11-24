"""零点能信息环路的第一轮探针（design-zero-point-superfluid-v1.md §九）。

判据（先落盘，跑完不改）：

- **I-1**：`I(s; y) ≥ 3×max(I_shuffle, 1e-3)` 且 `I ≥ 0.10 bit`；
- **I-3**：在有**发放匹配**的臂上，`I` 仍 ≥ 单独测得的**一半**。

设计：符号 `s∈{0,1}` 写成两档底噪 `σ`；读一个标量（谱熵）。对照组把标签打乱。

**AMEND-1（2026-11-25，跑完第一版之后）**：第一版用"一次打乱"当零分布，插件互信息在 48 个样本上
偏得很厉害（打乱值就有 0.103 bit）⇒ 判据失去分辨力。改为：

- 样本 24 → **60**；
- 零分布用 **200 次打乱**的均值与标准差；
- **I-1'**：`I_real ≥ mean_null + 3·sd_null` 且 `I_real ≥ 0.10 bit`。
"""

from __future__ import annotations

import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from scripts.m6_pools import build_pools, run_spont

torch.set_num_threads(1)

K, SEED, T = 4, 613, 256
SIGMA = (0.02, 0.08)  # 两档底噪（绝对单位，见 Z-6 的剂量反应）


def spec_ent(snaps: torch.Tensor) -> float:
    x = snaps.permute(0, 2, 1).reshape(-1, snaps.shape[1]).float().mean(1)
    x = x - x.mean()
    spec = torch.fft.rfft(x).abs() ** 2
    if spec.numel() < 4:
        return 0.0
    spec = spec[1:]
    p = spec / spec.sum().clamp(min=1e-24)
    return float(-(p * p.clamp(min=1e-24).log()).sum() / math.log(p.numel()))


def mi_binary(y: np.ndarray, s: np.ndarray, bins: int = 4) -> float:
    """二元符号与连续读数的插件互信息（分位分箱）。"""
    edges = np.quantile(y, np.linspace(0, 1, bins + 1)[1:-1])
    b = np.digitize(y, edges)
    n = len(y)
    mi = 0.0
    for bv in range(bins):
        for sv in (0, 1):
            m = (b == bv) & (s == sv)
            pxy = m.sum() / n
            if pxy <= 0:
                continue
            px = (b == bv).mean()
            py = (s == sv).mean()
            mi += pxy * math.log2(pxy / max(px * py, 1e-12))
    return max(mi, 0.0)


def main() -> int:
    net = build_pools(SEED, "cpu", K, 0.0)
    g = torch.Generator().manual_seed(SEED + 60601)
    omega = torch.randn(net[3].numel(), generator=g) * 0.02
    hist = torch.zeros((1, 8), dtype=torch.long)
    rng = np.random.default_rng(11)
    n_rep = 60
    ys, ss, fires = [], [], []
    for rep in range(n_rep):
        s = int(rng.integers(0, 2))
        rates, snaps, _ = run_spont(
            SEED + rep,
            0.5,
            0,
            1.0,
            0.0,
            "cpu",
            K,
            t_hist=32,
            t_spont=T,
            record_len=T // 2,
            hist_in=hist,
            net=net,
            omega=omega,
            noise_sigma=SIGMA[s],
        )
        ys.append(spec_ent(snaps))
        ss.append(s)
        fires.append(float(rates.mean()))
    y = np.array(ys)
    s = np.array(ss)
    fire = np.array(fires)
    i_real = mi_binary(y, s)
    null = np.array([mi_binary(y, rng.permutation(s)) for _ in range(200)])
    z = (i_real - null.mean()) / max(null.std(), 1e-9)
    print(
        f"读=谱熵 | I(real)={i_real:.3f} bit | 零分布 {null.mean():.3f}±{null.std():.3f} bit | z={z:.1f}"
    )
    print(
        f"对照：读=发放（混淆项）| I={mi_binary(fire, s):.3f} bit | 两档发放 "
        f"{fire[s == 0].mean():.4f} vs {fire[s == 1].mean():.4f}"
    )
    ok1 = z >= 3.0 and i_real >= 0.10
    print("I-1'：", "过" if ok1 else "不过")
    print("（I-3 需要另跑发放匹配臂；本轮未做）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
