"""M6cg：`D = 6.8` 是**可设计的**，还是撞上的？

## 为什么这一臂最该先跑

`m6ce` 已经判定 `r=12` 是**连续吸引子**，`D = 6.73` 是流形维数。
接下来的问题不是"还有没有更高"，而是：

> **维数由哪个建筑学旋钮支配？它能不能连续调？**

这直接决定这条线有没有工程价值。三个候选旋钮，全部是基因组的 `C_*` 字段：

| 旋钮 | 假设 | 若成立 |
| :--- | :--- | :--- |
| `field_radius` | 空间相关长度 ⇒ 可用图样数 ⇒ 维数 | **维数可由一个标量连续调** |
| `K_pools` | 若维数只跟池数走 ⇒ 那只是单纯形 | 维数上限 = `K−1`，与"空间图样"无关 |
| `g_field` | 场强 ⇒ 图样幅度 | 有阈值或饱和 |

## 判据（写死）

- **SC-0 仪器**：`field_radius=4` 必须复现 `D ≈ 1.0`（`m6bz` 已测）；
- **SC-1 标度** ★★：`field_radius ∈ {6,8,10,12,16,20,24}` 上 `D` 单调不减，
  且在某个半径后**饱和**（饱和值就是可达维数上限）；
- **SC-2 K 独立性** ★★：固定 `r=12` 扫 `K_pools ∈ {1,2,4,8}`，
  **`D` 的相对变化 < 30%** ⇒ 维数**不是**池数给的（`D > K−1` 已经暗示这一点）；
- **SC-3 6 种子复现**：`r=12` 用 6 个种子重测，`D` 的中位与四分位距都要报。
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

OUT = _pathlib.Path("sweep_results/m6cg_dimension_scaling")
T_HIST, T_SPONT = 1024, 2048
FAMS = list(range(8))


def expand_dim(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


@torch.no_grad()
def cell(
    sd: int,
    n_pool: int,
    p_long: float,
    g_local: float,
    radius: int,
    g_field: float,
    per_fam: int,
    dev: str,
) -> dict:
    net = build_pools(sd, dev, n_pool, 0.0, p_long=p_long)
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
            n_pool,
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
    ev = spectrum(r)
    tot = sum(ev)
    return {
        "K": n_pool,
        "p_long": p_long,
        "g_local": g_local,
        "field_radius": radius,
        "g_field": g_field,
        "D": expand_dim(r),
        "top_share": ev[0] / tot if tot else 0.0,
        "n_eff_dirs": sum(1 for e in ev if e > 0.1 * ev[0]),
        "firing": float(r.mean()),
    }


def _agg(tag: str, rows: list[dict]) -> dict:
    ds = torch.tensor([x["D"] for x in rows])
    return {
        "tag": tag,
        **{k: rows[0][k] for k in ("K", "p_long", "g_local", "field_radius", "g_field")},
        "D_median": float(ds.median()),
        "D_q1": float(ds.quantile(0.25)),
        "D_q3": float(ds.quantile(0.75)),
        "D_all": [round(float(x), 3) for x in ds],
        "top_share": float(torch.tensor([x["top_share"] for x in rows]).median()),
        "n_eff_dirs": int(torch.tensor([x["n_eff_dirs"] for x in rows]).median()),
        "firing": float(torch.tensor([x["firing"] for x in rows]).median()),
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seeds-key", type=int, default=6)
    ap.add_argument("--per-fam", type=int, default=8)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    res: dict = {"cells": []}

    def run(tag: str, k: int, gl: float, fr: int, gf: float, nseed: int) -> dict:
        rows = [cell(sd, k, 0.0, gl, fr, gf, args.per_fam, dev) for sd in range(nseed)]
        a = _agg(tag, rows)
        res["cells"].append(a)
        print(
            f"  {tag:24s} D {a['D_median']:6.3f} [{a['D_q1']:.2f},{a['D_q3']:.2f}] "
            f"逐种子 {a['D_all']}  top_share {a['top_share']:.3f} "
            f"有效方向 {a['n_eff_dirs']} 发放 {a['firing']:.4f}",
            flush=True,
        )
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
        )
        return a

    print("— 半径标度（K=4, g_local=2, g_field=0.25）—")
    radii = []
    for fr in (4, 6, 8, 10, 12, 16, 20, 24):
        radii.append(run(f"radius={fr}", 4, 2.0, fr, 0.25, args.seeds))

    print("— 池数（r=12）—")
    ks = []
    for k in (1, 2, 4, 8):
        ks.append(run(f"K={k}", k, 2.0, 12, 0.25, args.seeds))

    print("— 场强（r=12, K=4）—")
    for gf in (0.1, 0.25, 0.5, 1.0):
        run(f"g_field={gf}", 4, 2.0, 12, gf, args.seeds)

    print("— 关键点 6 种子 —")
    key = run("KEY r=12 K=4", 4, 2.0, 12, 0.25, args.seeds_key)

    print("\n判：")
    print(
        f"  SC-0 对照 r=4：D {radii[0]['D_median']:.3f} "
        + ("过" if radii[0]["D_median"] < 1.3 else "**不过**")
    )
    ds = [c["D_median"] for c in radii]
    mono = all(ds[i] <= ds[i + 1] + 0.1 for i in range(len(ds) - 1))
    print(f"  SC-1 半径曲线 {[round(d, 2) for d in ds]}" + (" ⇒ 单调" if mono else " ⇒ **非单调**"))
    base = max(ds)
    sat = [i for i, d in enumerate(ds) if d >= 0.95 * base]
    print(f"       饱和从 radius={[4, 6, 8, 10, 12, 16, 20, 24][sat[0]]} 起" if sat else "")
    kds = [c["D_median"] for c in ks]
    spread = (max(kds) - min(kds)) / max(max(kds), 1e-9)
    print(
        f"  SC-2 K 扫描 D {[round(d, 2) for d in kds]} 相对跨度 {spread:.2f} "
        + (
            "⇒ **与 K 无关**（维数不是池数给的）"
            if spread < 0.30
            else "⇒ **依赖 K**（单纯形解释活着）"
        )
    )
    print(
        f"  SC-3 关键点 6 种子：中位 {key['D_median']:.3f} "
        f"[{key['D_q1']:.3f}, {key['D_q3']:.3f}]  逐种子 {key['D_all']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
