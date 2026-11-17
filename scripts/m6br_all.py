"""M6br：**把所有还没试过的可能性一次跑完**

## 为什么是这些旋钮

`m6bp` 已经扫过 `g_field`/`g_local`/`field_radius`/`p_long` 八组，最高 `D = 1.581`。
用户指出这可能是**不动点**：维度旋钮是**无关算符**。

若真如此，剩下的可能性只有一类——**能打破"集体模式"对称性的东西**：

| 旋钮 | 为什么它可能是**相关**算符 |
| :--- | :--- |
| **`hetero_tau`** | **不被平均掉的异质性**：每个神经元自己的时间常数 |
| **`p`（起搏比例）** | 改变**哪些**神经元被驱动，而不是驱动多强 |
| `g_field` | 唯一的全局约束（已知的凝聚源） |
| `beta`（适应） | 单个神经元的慢变量 |

## 另加：标度检验（判"是不是不动点"）

把状态按 **2×2 / 4×4 / 8×8** 块粗粒化，**每个尺度上都量 D**。

- `D` 在所有尺度上 ≈ 1 ⇒ **标度不变 ⇒ 不动点 ⇒ 维度旋钮无关**；
- `D` 随尺度变 ⇒ **有流向**，存在真正的相关方向。

## 判据

- **X-0** 找到任何 `D ≥ 3` 的配置；
- **X-1** 若全无，且标度检验显示 `D` 不随尺度变 ⇒ **不动点确认**；
- **X-2** 若标度检验显示有流向 ⇒ **记下流向，那是下一个该追的方向**。
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import itertools
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, _pathlib.Path(__file__).resolve().parents[1].as_posix())

import torch

from scripts.condensate import occupation
from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools, run_spont
from scripts.support_structure import structure

OUT = _pathlib.Path("sweep_results/m6br_all")
K = 4
T_HIST, T_SPONT = 1024, 2048
FAMS = list(range(8))


def expand_dim(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def block_coarse(rate: torch.Tensor, bs: int) -> torch.Tensor:
    """`(B, 1024)` → 每 `bs×bs` 块取均值 `(B, (32/bs)^2)`。"""
    B = rate.shape[0]
    g = rate.reshape(B, 32, 32)
    if bs == 1:
        return rate
    return g.reshape(B, 32 // bs, bs, 32 // bs, bs).mean(dim=(2, 4)).reshape(B, -1)


@torch.no_grad()
def run_cfg(sd: int, cfg: dict, per_fam: int, dev: str) -> dict:
    net = build_pools(sd, dev, K, cfg.get("beta", 0.0), p_long=0.5)
    R = []
    for fam in FAMS:
        toks = make_family_hist(fam, sd * 809 + fam * 43 + 21, T_HIST, per_fam, dev)
        rates = run_spont(
            sd,
            0.5,
            0,
            0.7,
            cfg.get("p", 0.02),
            dev,
            K,
            cfg.get("beta", 0.0),
            0.0,
            -1.0,
            hist_in=toks,
            t_spont=T_SPONT,
            net=net,
            field_radius=32,
            g_field=cfg.get("g_field", 1.0),
            g_local=0.0,
            hetero_tau=cfg.get("hetero_tau", 0.0),
        )[0]
        R.append(rates.cpu())
    z = torch.cat(R)
    scales = {}
    for bs in (1, 2, 4, 8):
        scales[f"bs{bs}"] = expand_dim(block_coarse(z, bs))
    pw = torch.cdist(
        z / z.norm(dim=1, keepdim=True).clamp(min=1e-24),
        z / z.norm(dim=1, keepdim=True).clamp(min=1e-24),
    )
    iu = torch.triu_indices(pw.shape[0], pw.shape[0], offset=1)
    med = float(pw[iu[0], iu[1]].median())
    st = structure(z, max(med * 0.5, 1e-6))
    occ = occupation(z)
    return {
        "D": expand_dim(z),
        "scales": scales,
        "firing": float(z.mean()),
        "cluster": st["n_cluster"],
        "b1": st["b1"],
        "condensate": st["top_share"],
        "fragmentation": occ["fragmentation"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--per-fam", type=int, default=8)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    grid = list(itertools.product([0.0, 0.3, 0.7, 1.2], [0.02, 0.05, 0.10], [0.0, 0.5, 1.0]))
    print(f"  共 {len(grid)} 组配置 × {args.seeds} 种子")
    best = None
    res: dict = {"cells": []}
    for ht, p, gf in grid:
        cfg = {"hetero_tau": ht, "p": p, "g_field": gf}
        rows = [run_cfg(sd, cfg, args.per_fam, dev) for sd in range(args.seeds)]
        v = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0] if k != "scales"}
        v["scales"] = {s: sum(r["scales"][s] for r in rows) / len(rows) for s in rows[0]["scales"]}
        v["cfg"] = cfg
        res["cells"].append(v)
        flag = " **<-- D≥3**" if v["D"] >= 3 else ""
        print(
            f"  hetero_tau={ht:<4g} p={p:<5g} g_field={gf:<4g} | D {v['D']:6.3f}"
            f"  簇 {v['cluster']:5.1f}  β1 {v['b1']:6.1f}  凝聚 {v['condensate']:.3f}"
            f"  碎片化 {v['fragmentation']:.1f}"
            f"  发放 {v['firing']:.4f} | 尺度 {v['scales']['bs1']:.2f}/"
            f"{v['scales']['bs2']:.2f}/{v['scales']['bs4']:.2f}/{v['scales']['bs8']:.2f}{flag}",
            flush=True,
        )
        if best is None or v["D"] > best["D"]:
            best = v
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1, default=float),
            encoding="utf-8",
            newline=chr(10),
        )

    print("")
    print("判：")
    hi = [c for c in res["cells"] if c["D"] >= 3]
    print(f"  X-0 找到 D≥3 的配置：{len(hi)}")
    if hi:
        b = max(hi, key=lambda c: c["D"])
        print(f"     {b['cfg']}  D {b['D']:.3f}")
    print(f"  最高 D：{best['D']:.3f} @ {best['cfg']}")
    sc = best["scales"]
    spread = max(sc.values()) - min(sc.values())
    print(f"  X-1/2 标度检验（最高 D 那档）：{sc}  极差 {spread:.3f}")
    print(
        f"     => {'标度不变 ⇒ **不动点确认，维度旋钮无关**' if spread < 0.3 else '**有流向** ⇒ 记下方向'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
