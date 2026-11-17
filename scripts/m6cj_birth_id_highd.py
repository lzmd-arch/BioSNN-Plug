"""M6cj：**出生熵在高维工作点上可不可见** + 流形的各向异性

## 五与七一起做

- **⑤** `m6bj` 量到出生熵 = 噪声地板的 0.01×（不可见），但那是在 `D≈1` 上。
  `m6ci` 已证明**渠道化是工作点的性质**（`r=12` 上快变量 `persist=0.95`）。
  ⇒ 出生熵在默认的高维工作点上**很可能可见**。本臂直接测。

- **⑦** 知道是"7 维连续"，不知道**形状**。用系综谱的各向异性给一个读数：
  `top_share`（最大方向占比）与 `n_eff`（>10% 的方向数）。

## 四档

| 档 | 变什么 | 不变什么 |
| :--- | :--- | :--- |
| **Q 出生熵** | `v0` 来自 QRNG（同量级） | 网络、输入全同 |
| **G 基因组** | 网络种子 | 输入、`v0` |
| **H 历史** | 输入序列 | 网络、`v0` |
| **F 地板** | 什么都不变（确定性 ⇒ 应为 0） | — |

## 判据（写死）

- **Q-0 地板**：`F` 档距离必须 ≈ 0；
- **Q-1 出生熵可见** ★★：`Q / G ≥ 0.5`（低维点上这个比值是 **0.01**）；
- **Q-2 排序**：`G ≥ Q ≥ F`；
- **S-1 形状**：报 `top_share` 与 `n_eff`，不预设阈值（这是描述，不是判决）。
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, _pathlib.Path(__file__).resolve().parents[1].as_posix())

import torch

from scripts import genome_vault as vault
from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools, rel, run_spont

OUT = _pathlib.Path("sweep_results/m6cj_birth_id_highd")
K = 4
T_HIST, T_SPONT = 1024, 2048
PER_FAM = 8
FAM = 0


def _dist(a: list[torch.Tensor]) -> float:
    ds = [rel(a[i], a[j]) for i in range(len(a)) for j in range(i + 1, len(a))]
    return float(torch.tensor(ds).median())


@torch.no_grad()
def _run(net_seed: int, toks, v0, dev: str) -> torch.Tensor:
    net = build_pools(
        net_seed,
        dev,
        vault.CONSTANTS["K_pools"],
        vault.CONSTANTS["beta"],
        p_long=vault.CONSTANTS["p_long"],
    )
    return run_spont(
        net_seed,
        0.5,
        0,
        0.7,
        0.02,
        dev,
        vault.CONSTANTS["K_pools"],
        0.0,
        0.0,
        -1.0,
        hist_in=toks,
        t_spont=T_SPONT,
        net=net,
        v0=v0,
        field_radius=vault.CONSTANTS["field_radius"],
        g_field=vault.CONSTANTS["g_field"],
        g_local=vault.CONSTANTS["g_local"],
    )[0].cpu()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    from scripts.qrng import BirthEntropy

    base_seed = 1234
    toks = make_family_hist(FAM, 777, T_HIST, PER_FAM, dev)
    toks_b = make_family_hist(FAM, 9001, T_HIST, PER_FAM, dev)
    zeros = torch.zeros(PER_FAM, vault.CONSTANTS["N"], device=dev)

    # Q：出生熵写进 v0（真随机源，消费即擦除）
    v0s = []
    for _ in range(args.n):
        b = BirthEntropy(allow_network=False)
        sd_ = int(b.seed)
        b.wipe()
        g = torch.Generator(device=dev).manual_seed(sd_ % (2**31))
        v0s.append(args.sigma * torch.randn(PER_FAM, vault.CONSTANTS["N"], generator=g, device=dev))
    Q = [_run(base_seed, toks, v, dev) for v in v0s]

    G = [_run(base_seed + i * 811, toks, zeros, dev) for i in range(args.n)]
    H = [_run(base_seed, toks_b if i % 2 else toks, zeros, dev) for i in range(2)]
    F = [_run(base_seed, toks, zeros, dev) for _ in range(2)]

    dQ, dG = _dist(Q), _dist(G)
    dH, dF = _dist(H), _dist(F)

    ev = torch.linalg.svdvals(
        (Q[0] / Q[0].norm(dim=1, keepdim=True).clamp(min=1e-24))
        @ (Q[0] / Q[0].norm(dim=1, keepdim=True).clamp(min=1e-24)).T
        / Q[0].shape[0]
    ).clamp(min=0)

    res = {
        "sigma": args.sigma,
        "n": args.n,
        "D_birth": dQ,
        "D_genome": dG,
        "D_history": dH,
        "D_floor": dF,
        "ratio": dQ / max(dG, 1e-12),
        "top_share": float(ev[0] / ev.sum()),
        "n_eff": int((ev > 0.1 * ev[0]).sum()),
        "constants": {
            k: vault.CONSTANTS[k] for k in ("p_long", "g_local", "field_radius", "g_field")
        },
    }
    print(f"  Q 出生熵 {dQ:.4f}   G 基因组 {dG:.4f}   H 历史 {dH:.4f}   F 地板 {dF:.2e}")
    print(f"  **Q/G = {res['ratio']:.3f}**（低维点上是 0.01）")
    print(f"  形状：top_share {res['top_share']:.3f}，有效方向 {res['n_eff']}")
    print(f"  工作点 {res['constants']}")

    print("\n判：")
    print(f"  Q-0 地板 ≈ 0：{'过' if dF < 1e-6 else '**不过**'}（{dF:.2e}）")
    print(f"  Q-1 出生熵可见（Q/G ≥ 0.5）：{'过' if res['ratio'] >= 0.5 else '**不过**'}")
    print(f"  Q-2 排序 G ≥ Q ≥ F：{'过' if dG >= dQ >= dF else '**不过**'}")
    print(f"  S-1 形状：top_share {res['top_share']:.3f}、n_eff {res['n_eff']}（描述，不判）")

    (args.out / "result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
