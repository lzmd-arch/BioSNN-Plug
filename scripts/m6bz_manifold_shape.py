"""M6bz：`m6bv` 的 **D = 3.64 是什么形状？**

## 背景

`m6bv` 找到两组 `D ≥ 3`：

| 配置 | D | 基因组可编码 |
| :--- | ---: | :--- |
| `p_long=0, g_local=2, field_radius=8, g_field=0.25` | **3.641** | ✅ 四项都在 `C_*` |
| `p_long=0, g_local=0, field_radius=32, g_field=1.0` | 3.505 | ✅ |
| `p_long=0.5` 的对照组 | 1.002 | ✅ |

**这是目前唯一一条既 `D ≥ 3`、又能写进基因组的路径**（`m6bu` 的 `g_inh`
不在 `CONSTANTS` 里，接不上第一环）。

## 但 `D` 仍然只是二阶矩

三个必须排除的解释：

1. **振幅/稀疏度**：`D=1.00` 的档发放率 0.009–0.019，`D=3.5` 的档 0.06–0.153。
   低发放时每个样本的状态向量都集中在同一小撮神经元上 ⇒ 方向相同 ⇒ `D≈1`。
   **控制**：看同一发放区间的另一配置（`m6br` 的 `g_field=0.5` 档发放 0.18 而 D 只 1.80）
   ⇒ 若 D 随发放率非单调，这条解释被削弱。
2. **输入决定（分类器）**：8 个家族各占一个方向 ⇒ `D` 最多 8，且**是输入给的**。
   **控制**：`within`（同族内平均距离）对 `between`（异族间平均距离）。
   若 `between ≫ within` ⇒ **就是分类器**，不是自发维数；若同量级 ⇒ 状态不由输入唯一决定。
3. **秩**：`top_share` = 最大特征值占比。若 >0.9，`D=3.6` 是 90% 的共同模加一点残差。

## 判据

- **MS-1 形状** ★★：`top_share < 0.8` ⇒ 真的有 ≥4 个可比方向；
- **MS-2 非输入决定** ★★：`within / between > 0.5` ⇒ 同族内部也散开，状态不由输入唯一决定；
- **MS-3 半径单调**：`field_radius` 从 4 到 32，`D` 应**单调不降**；出现跳变则记下位置。
- **MS-0 仪器**：`p_long=0.5` 的对照应复现 `D ≈ 1.0`。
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

OUT = _pathlib.Path("sweep_results/m6bz_manifold_shape")
K = 4
T_HIST, T_SPONT = 1024, 2048
FAMS = list(range(8))


def _unit(z: torch.Tensor) -> torch.Tensor:
    return z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)


def expand_dim(z: torch.Tensor) -> float:
    p = _unit(z)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def within_between(z: torch.Tensor, fam: torch.Tensor) -> tuple[float, float]:
    """同族内 / 异族间的平均余弦距离。"""
    p = _unit(z)
    D = torch.cdist(p, p)
    same = fam.unsqueeze(0) == fam.unsqueeze(1)
    eye = torch.eye(len(fam), dtype=torch.bool)
    within = D[same & ~eye]
    between = D[~same]
    return float(within.mean()), float(between.mean())


def block_dims(r: torch.Tensor, n_block: int) -> dict:
    """逐块参与比 `d_i` 与 `Σd_i`（`m6bw` 的口径，用于穿刺 3 的散点）。"""
    B, N = r.shape
    per = N // n_block
    g = r.reshape(B, n_block, per)
    ds = [expand_dim(g[:, i, :]) for i in range(n_block)]
    sd = torch.tensor(ds)
    return {
        "d_median": float(sd.median()),
        "d_max": float(sd.max()),
        "sum_d": float(sd.sum()),
        "n_ge2": int((sd >= 2).sum()),
    }


@torch.no_grad()
def cell(
    sd: int, p_long: float, g_local: float, radius: int, g_field: float, per_fam: int, dev: str
) -> dict:
    net = build_pools(sd, dev, K, 0.0, p_long=p_long)
    R, F = [], []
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
        F += [fam] * rates.shape[0]
    r = torch.cat(R)
    fam = torch.tensor(F)
    ev = spectrum(r)
    tot = sum(ev)
    w, b = within_between(r, fam)
    bd = block_dims(r, 16)
    return {
        "p_long": p_long,
        "g_local": g_local,
        "field_radius": radius,
        "g_field": g_field,
        **bd,
        "D": expand_dim(r),
        "D_centered": expand_dim(r - r.mean(0, keepdim=True)),
        "top_share": ev[0] / tot if tot else 0.0,
        "n_eff_dirs": sum(1 for e in ev if e > 0.1 * ev[0]),
        "within": w,
        "between": b,
        "wb_ratio": w / max(b, 1e-12),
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
        ("plong0_r4", 0.0, 2.0, 4, 0.25),
        ("plong0_r6", 0.0, 2.0, 6, 0.25),
        ("plong0_r8", 0.0, 2.0, 8, 0.25),
        ("plong0_r12", 0.0, 2.0, 12, 0.25),
        ("plong0_r32global", 0.0, 0.0, 32, 1.0),
    ]
    res: dict = {"cells": []}
    for tag, pl, gl, fr, gf in grid:
        rows = [cell(sd, pl, gl, fr, gf, args.per_fam, dev) for sd in range(args.seeds)]
        med = {k: float(torch.tensor([r[k] for r in rows]).median()) for k in rows[0]}
        agg = {"tag": tag, **med, "rows": rows}
        res["cells"].append(agg)
        print(
            f"  {tag:16s} D {med['D']:6.3f}  D中 {med['D_centered']:6.3f}  "
            f"top_share {med['top_share']:.3f}  有效方向 {med['n_eff_dirs']:.0f}  "
            f"within/between {med['wb_ratio']:.2f}  发放 {med['firing']:.4f}  "
            f"Σd {med['sum_d']:5.1f}（块中位 {med['d_median']:.2f}，≥2 的块 {med['n_ge2']:.0f}）",
            flush=True,
        )
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
        )

    print("\n判：")
    for c in res["cells"]:
        print(
            f"  {c['tag']:16s} MS-1 top_share {c['top_share']:.3f} "
            + ("过" if c["top_share"] < 0.8 else "**不过**")
            + f" | MS-2 within/between {c['wb_ratio']:.2f} "
            + ("过" if c["wb_ratio"] > 0.5 else "**不过（输入决定）**")
        )
    ctrl = res["cells"][0]
    print(
        f"  MS-0 对照 p_long=0.5：D {ctrl['D']:.3f}"
        + ("  ⇒ 复现基线" if ctrl["D"] < 1.3 else "  ⇒ **基线没复现**")
    )
    print()
    print("  穿刺 3 散点（Σd_i, D）：")
    xs = [c["sum_d"] for c in res["cells"]]
    ys = [c["D"] for c in res["cells"]]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    vx = sum((x - mx) ** 2 for x in xs) / len(xs)
    vy = sum((y - my) ** 2 for y in ys) / len(ys)
    for c in res["cells"]:
        print(f"    {c['tag']:16s} Σd {c['sum_d']:6.2f}   D {c['D']:6.3f}")
    print(f"    Var(Σd) {vx:.3f}   Var(D) {vy:.4f}   比值 {vy / max(vx, 1e-12):.4f}")
    print(
        "    "
        + (
            "⇒ 裂口存在（D 方差 ≪ Σd 方差）⇒ 隐藏结构确认"
            if vy < 0.1 * vx
            else "⇒ D 跟着 Σd 走 ⇒ 链条降级"
        )
    )

    radii = [
        c for c in res["cells"] if c["tag"].startswith("plong0_r") and "global" not in c["tag"]
    ]
    ds = [c["D"] for c in radii]
    mono = all(ds[i] <= ds[i + 1] + 0.15 for i in range(len(ds) - 1))
    print(
        f"  MS-3 半径曲线 {[round(d, 3) for d in ds]}" + ("  ⇒ 单调" if mono else "  ⇒ **非单调**")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
