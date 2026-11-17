"""M6bz2：`D = 6.8` 是结构，还是"发放率高 ⇒ 状态向量铺得开"？

## 为什么必须做这一臂

`m6bz` 找到 `p_long=0, g_local=2, field_radius=12, g_field=0.25` 给出
**`D = 6.635 / 6.803 / 7.650`（3 种子）**、`top_share` 0.30–0.35、有效方向 7–8。
四个常数全在基因组里。**这是整条调查里最强的一个读数。**

**但发放率同时从 0.021 涨到 0.077。** 发放率高 ⇒ 每个样本的状态向量里
非零元多、分布更平 ⇒ 单位向量之间的夹角天然更容易不同 ⇒ **`D` 会自己涨**。

## 零假设（决定性）

**把神经元标签在每个样本内独立随机重排。**

- 保住：每个样本的发放率、稀疏度、状态向量的**排序后形状**（多集完全不变）；
- 毁掉：**跨样本的空间对齐**（同一群神经元不再同时活跃）。

| 结果 | 读作 |
| :--- | :--- |
| `D_真 / D_打乱 ≥ 2` | **结构真实**，`D` 不是发放率的函数 |
| `D_真 / D_打乱 ≈ 1` | **`D` 只是稀疏度**，`m6bz` 的 6.8 **作废** |

## 判据（写死）

- **N-0 仪器**：打乱后 `D` 必须显著低于真值，否则仪器对结构不敏感；
- **N-1 结构存在** ★★：4 个配置里 **≥3 个**满足 `D_真 / D_打乱 ≥ 2`；
- **N-2 若 r12 的比值 < 1.5** ⇒ **`m6bz` 的 `D=6.8` 作废**，只保留 `D` 作为发放率的读数。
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
from scripts.support_structure import spectrum

OUT = _pathlib.Path("sweep_results/m6bz2_shuffle_null")
K = 4
T_HIST, T_SPONT = 1024, 2048
FAMS = list(range(8))


def expand_dim(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def neuron_shuffle(z: torch.Tensor, seed: int) -> torch.Tensor:
    """每个样本**独立**重排神经元标签（保住多集，毁掉跨样本对齐）。"""
    gen = torch.Generator(device=z.device).manual_seed(seed)
    out = torch.empty_like(z)
    for i in range(z.shape[0]):
        perm = torch.randperm(z.shape[1], generator=gen, device=z.device)
        out[i] = z[i, perm]
    return out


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
    r = torch.cat(R)
    d_real = expand_dim(r)
    ds = [expand_dim(neuron_shuffle(r, 1000 * sd + k)) for k in range(3)]
    d_null = sum(ds) / len(ds)
    ev = spectrum(r)
    return {
        "p_long": p_long,
        "g_local": g_local,
        "field_radius": radius,
        "g_field": g_field,
        "D_real": d_real,
        "D_null": d_null,
        "ratio": d_real / max(d_null, 1e-9),
        "D_null_each": ds,
        "top_share": ev[0] / sum(ev),
        "firing": float(r.mean()),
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
        ("ctrl_p0.5", 0.5, 2.0, 8, 0.25),
        ("plong0_r8", 0.0, 2.0, 8, 0.25),
        ("plong0_r12", 0.0, 2.0, 12, 0.25),
        ("plong0_r32global", 0.0, 0.0, 32, 1.0),
    ]
    res: dict = {"cells": []}
    for tag, pl, gl, fr, gf in grid:
        rows = [cell(sd, pl, gl, fr, gf, args.per_fam, dev) for sd in range(args.seeds)]
        med = {
            k: float(torch.tensor([r[k] for r in rows]).median())
            for k in rows[0]
            if isinstance(rows[0][k], (int, float))
        }
        agg = {"tag": tag, **med, "rows": rows}
        res["cells"].append(agg)
        print(
            f"  {tag:16s} D 真 {med['D_real']:6.3f}  打乱 {med['D_null']:6.3f}  "
            f"**比值 {med['ratio']:.2f}**  top_share {med['top_share']:.3f}  "
            f"发放 {med['firing']:.4f}",
            flush=True,
        )
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
        )

    print("\n判：")
    n_ok = 0
    for c in res["cells"]:
        ok = c["ratio"] >= 2.0
        n_ok += ok
        print(f"  {c['tag']:16s} 比值 {c['ratio']:.2f} " + ("✅" if ok else "❌"))
    print(f"  N-1 结构存在的配置：{n_ok}/{len(res['cells'])}")
    r12 = next(c for c in res["cells"] if c["tag"] == "plong0_r12")
    print(
        f"  N-2 r12 的比值 {r12['ratio']:.2f} ⇒ "
        + ("D=6.8 站得住" if r12["ratio"] >= 2 else "**D=6.8 作废：只是稀疏度**")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
