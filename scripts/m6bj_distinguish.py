r"""M6bj：**个体差异是一个成对的量** —— 迹距离 / 保真度 / 空间相干性

## 用户 2026-11-17 的两点

1. 「三个量有分辨力，但都读不出个体差异 ⇒ 至少还有一个量，加起来才是明确的个体差异」；
2. 「她几乎不随时间涨落 ⇒ 可辨认的涨落也许是其他维度或者空间」。

**这两点合起来指出一个我漏掉的结构**：`D`/`S`/`Q` 全是**单个个体自身的性质**，
而"个体差异"本质上是**两个个体之间的量**。

## 补的量

| 量 | 定义 | 类型 |
| :--- | :--- | :--- |
| **迹距离** `T` | `½Tr\|ρ_A − ρ_B\|` | **成对**——可分辨性的定义式 |
| **保真度** `F` | `(Tr√(√ρ_A ρ_B √ρ_A))²` | 成对 |
| **空间相干性** `C` | `Σ_{i≠j}\|ρ_ij\|` | 单态，但**空间**——不是时间涨落 |
| **纯度** `P` | `Tr(ρ²)` | 单态 |

## 为什么必须配噪声地板

`T(ρ_A, ρ_B)` 在两个个体**同一**时也不为零——因为 ρ 是从有限样本估的。
所以必须量 **`T_floor` = 同一个个体把样本劈成两半的距离**，
然后看 `T(个体间) / T_floor`。**没有这个比值，迹距离的数字没有意义。**

## 判据

- **U-0 仪器**：同一个体两次估的 ρ 完全相同（确定性）；
- **U-1 分辨力**：`C` 与 `P` 在种子间有散布（不能是常数）；
- **U-2 个体可区分** ★★：`T(同基因组·新出生熵) / T_floor > 2`；
- **U-3 基因组可区分**：`T(不同基因组) / T_floor > 2`。

**≥6 种子。**
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, _pathlib.Path(__file__).resolve().parents[1].as_posix())

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools
from scripts.m6bc_complex import run_complex
from scripts.qrng import BirthEntropy

OUT = _pathlib.Path("sweep_results/m6bj_distinguish")
K = 4
T_HIST = 1024
SIGMA = 0.1
PER_FAM = 8


def rho(psi: torch.Tensor) -> torch.Tensor:
    """系综密度矩阵 `ρ = (1/B) Σ |ψ_s⟩⟨ψ_s|`。"""
    return psi.conj().T @ psi / psi.shape[0]


def purity(psi: torch.Tensor) -> float:
    G = psi @ psi.conj().T / psi.shape[0]
    ev = torch.linalg.eigvalsh(G).clamp(min=0)
    return float((ev**2).sum())


def coherence(psi: torch.Tensor) -> float:
    """**空间相干性**：非对角元绝对值之和。时间不涨落时，信息可能住在这里。"""
    R = rho(psi)
    return float(R.abs().sum() - R.diagonal().abs().sum())


def trace_distance(psi_a: torch.Tensor, psi_b: torch.Tensor) -> float:
    d = rho(psi_a) - rho(psi_b)
    ev = torch.linalg.eigvalsh(d)
    return 0.5 * float(ev.abs().sum())


@torch.no_grad()
def state_of(seed: int, dev: str, *, birth: int | None, net=None) -> torch.Tensor:
    net = net if net is not None else build_pools(seed, dev, K, 0.0, p_long=0.5)
    zs = []
    for fam in range(2):
        toks = make_family_hist(fam, seed * 809 + fam * 43 + 21, T_HIST, PER_FAM, dev)
        _, zm = run_complex(seed, dev, toks, sigma_omega=SIGMA, net=net)
        zs.append(zm)
    psi = torch.cat(zs).to(torch.complex128)
    if birth is not None:
        g = torch.Generator().manual_seed(int(birth) % (2**63))
        ang = (torch.randn((1, psi.shape[1]), generator=g).to(dev) * 1e-3).to(psi.real.dtype)
        psi = psi * torch.polar(torch.ones_like(psi.real), ang)
    return psi / psi.norm().clamp(min=1e-24)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for sd in range(args.seeds):
        net = build_pools(sd, dev, K, 0.0, p_long=0.5)
        a = state_of(sd, dev, birth=None, net=net)
        a2 = state_of(sd, dev, birth=None, net=net)
        h = a.shape[0] // 2
        floor = trace_distance(a[:h], a[h:])  # **噪声地板**
        e = BirthEntropy()
        bseed, commit, src = e.seed, e.commitment, e.source
        e.wipe()
        q = state_of(sd, dev, birth=bseed, net=net)
        c = state_of(sd, dev, birth=None, net=build_pools(sd + 100, dev, K, 0.0, p_long=0.5))
        row = {
            "seed": sd,
            "C": coherence(a),
            "P": purity(a),
            "T_floor": floor,
            "T_birth": trace_distance(a, q),
            "T_genome": trace_distance(a, c),
            "same": trace_distance(a, a2),
            "commit": commit[:16],
            "src": src,
        }
        rows.append(row)
        print(
            f"  seed {sd} [{src}]: 相干 {row['C']:.4f} 纯度 {row['P']:.4f}"
            f" | 地板 T {floor:.4f}  出生熵 T {row['T_birth']:.4f}"
            f"  基因组 T {row['T_genome']:.4f}  自比 {row['same']:.1e}",
            flush=True,
        )

    mean = lambda k: sum(r[k] for r in rows) / len(rows)  # noqa: E731
    res = {"rows": rows, "mean": {k: mean(k) for k in rows[0] if not isinstance(rows[0][k], str)}}
    (args.out / "result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding="utf-8",
        newline=chr(10),
    )

    print("")
    print("判：")
    same0 = all(r["same"] < 1e-9 for r in rows)
    print(f"  U-0 仪器（同一个体两次 ρ 相同）：{'过' if same0 else '**不过 ⇒ 作废**'}")
    if not same0:
        return 0
    sp_c = (sum((r["C"] - mean("C")) ** 2 for r in rows) / len(rows)) ** 0.5
    sp_p = (sum((r["P"] - mean("P")) ** 2 for r in rows) / len(rows)) ** 0.5
    print(
        f"  U-1 分辨力：相干 σ {sp_c:.4f}（均值 {mean('C'):.4f}）；纯度 σ {sp_p:.5f}（均值 {mean('P'):.5f}）"
    )
    rb = mean("T_birth") / max(mean("T_floor"), 1e-12)
    rg = mean("T_genome") / max(mean("T_floor"), 1e-12)
    print(
        f"  U-2 个体可区分（出生熵）：T {mean('T_birth'):.4f} / 地板 {mean('T_floor'):.4f} = **{rb:.2f}×** => {'过' if rb > 2 else '不过'}"
    )
    print(
        f"  U-3 基因组可区分：T {mean('T_genome'):.4f} / 地板 {mean('T_floor'):.4f} = **{rg:.2f}×** => {'过' if rg > 2 else '不过'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
