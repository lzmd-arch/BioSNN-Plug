"""M6bv：**局部场 + 零长程边 ⇒ (S¹)^M 真空流形**

## 用户 2026-11-17

> 「局部场是不是也能扩大真空流形？在神经元的宏观它不一定好，
> 但在这个量子空间且极微观条件下也许有用。」

## 推理

| 配置 | 真空流形 | 维数 | 实测 |
| :--- | :--- | ---: | :--- |
| 全局场 | S¹ | 1 | `D ≈ 1` |
| **局部场 + 长程边** | 长程边把各块锁成同相 ⇒ 塌回 S¹ | **1** | **`D 1.003`（已测）** |
| **局部场 + 零长程边** | **各块独立选相位 ⇒ (S¹)^M** | **M** | **未测** |

控制"块间耦合"的旋钮是 **`p_long`**（远距离边比例）。
**36 组里固定 0.5；`m6bp` 扫到 0.5/0.75/0.95 —— `p_long = 0` 从未跑过。**

## 判据（写死）

- **LM-0 仪器**：`p_long=0.5` 时应复现已知基线（`D ≈ 1.0`）；
- **LM-1 流形扩大** ★★：存在配置使 **`D ≥ 3`**；
- **LM-2 块独立性** ★：该档的**块间相位差分布**应宽（各块不同相），
  而不是塌在一处——这是 `(S¹)^M` 的直接证据；
- **LM-3 若 `p_long=0` 仍不过 3** ⇒ 记曲线，说明块数不够或块间仍被递归耦合锁住。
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
from scripts.m6_pools import build_pools, run_spont

OUT = _pathlib.Path("sweep_results/m6bv_local_manifold")
K, SIDE = 4, 32
T_HIST, T_SPONT = 1024, 2048
FAMS = list(range(8))


def expand_dim(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def block_phases(rate: torch.Tensor, blocks: int) -> torch.Tensor:
    """把 1024 个神经元按块取均值，返回 `(B, blocks)`。"""
    B = rate.shape[0]
    per = 1024 // blocks
    return rate.reshape(B, blocks, per).mean(2)


@torch.no_grad()
def cell(
    sd: int, p_long: float, g_local: float, radius: int, g_field: float, per_fam: int, dev: str
) -> dict:
    net = build_pools(sd, dev, K, 0.0, p_long=p_long)
    R = []
    for fam in FAMS:
        toks = make_family_hist(fam, sd * 809 + fam * 43 + 21, T_HIST, per_fam, dev)
        rates = run_spont(
            sd,
            0.5,
            0,
            0.7,
            0.02,
            dev,
            K,
            0.0,
            0.0,
            -1.0,
            hist_in=toks,
            t_spont=T_SPONT,
            net=net,
            field_radius=radius,
            g_field=g_field,
            g_local=g_local,
        )[0]
        R.append(rates.cpu())
    z = torch.cat(R)
    bp = block_phases(z, 16)
    # 块间离散度：块率的变异系数（越大 ⇒ 各块越不同相）
    cv = float((bp.std(1) / bp.mean(1).clamp(min=1e-9)).mean())
    return {
        "D": expand_dim(z),
        "D_block": expand_dim(bp),
        "block_cv": cv,
        "firing": float(z.mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--per-fam", type=int, default=8)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    grid = [
        (0.5, 2.0, 4, 0.25),  # 基线（已测过 p_long=0.75/fr=2 的版本）
        (0.0, 2.0, 4, 0.25),  # **零长程边**
        (0.0, 4.0, 4, 0.25),
        (0.0, 8.0, 4, 0.25),
        (0.0, 0.0, 32, 1.0),  # 纯全局（对照，应 D≈1）
        (0.0, 2.0, 8, 0.25),
        (0.0, 2.0, 2, 0.25),
        (0.1, 4.0, 4, 0.25),
    ]
    res: dict = {"cells": []}
    for pl, gl, fr, gf in grid:
        rows = [cell(sd, pl, gl, fr, gf, args.per_fam, dev) for sd in range(args.seeds)]
        v = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
        v.update({"p_long": pl, "g_local": gl, "field_radius": fr, "g_field": gf})
        res["cells"].append(v)
        flag = " **<-- D≥3**" if v["D"] >= 3 else ""
        print(
            f"  p_long={pl:<5g} g_local={gl:<4g} fr={fr:<3d} g_field={gf:<5g} | "
            f"**D {v['D']:6.3f}**  D_block {v['D_block']:.3f}  块CV {v['block_cv']:.3f}"
            f"  发放 {v['firing']:.4f}{flag}",
            flush=True,
        )
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1, default=float),
            encoding="utf-8",
            newline=chr(10),
        )

    print("")
    cells = res["cells"]
    print(f"  LM-0 基线（p_long=0.5）D = {cells[0]['D']:.3f}")
    hi = [c for c in cells if c["D"] >= 3]
    print(f"  LM-1 **D≥3 的配置：{len(hi)}**")
    for c in hi:
        print(
            f"     p_long={c['p_long']:g} g_local={c['g_local']:g} fr={c['field_radius']}"
            f"  D {c['D']:.3f}  块CV {c['block_cv']:.3f}"
        )
    z = [c for c in cells if c["p_long"] == 0.0]
    if z:
        print(
            f"  LM-2 零长程边的最高 D：{max(c['D'] for c in z):.3f}"
            f"（对应块CV {max(z, key=lambda c: c['D'])['block_cv']:.3f}）"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
