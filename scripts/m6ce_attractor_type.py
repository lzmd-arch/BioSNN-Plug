"""M6ce：把 `m6s` 的吸引子分类器搬到 `p_long=0` 的局部场配置上

## 为什么必须做这一臂（也是"接线"）

`m6s_attractors` 早就建立了正确的仪器——**它不量 `D`，它量"初值到驻定态的映射是不是连续"**：

| 读数 | 判 |
| :--- | :--- |
| 远配对 < 0.1 | **单一吸引子** |
| 近配对 < 0.1 且远配对高 | **连续吸引子**（每个初值收敛到**自己的**点） |
| 近配对 0.11–0.15、远配对 0.85–0.89（双峰） | **离散多吸引子**（粗估 6–9 个盆） |

`m6s` 的结论（已落盘）：`g_inh=0` 是**连续吸引子**，`g_inh≥1` 是**离散多吸引子**。

**`m6bz` 的 `D = 6.8` 用的正是 `g_inh = 0`** ⇒ 它落在"连续吸引子"那一格。
如果分类器在这里也判"连续"，那 `D = 6.8` **就是真空流形的维数**；
如果判"离散"，那 6.8 只是盆数，不是维数。

## 与 `m6cc` 的关系

`m6cc` 量的是 `rel(base, far)`，在 r12 上是 **0.85**——那正是 `m6s` 里"远配对"的读数，
**单看它分不开"连续"与"离散"**。必须同时看**近配对**。本臂补上。

## 判据

- **A-0 仪器**：`g_inh=1, p_long=0.5`（已知离散）应复现"离散多吸引子"；
- **A-1 形态** ★★：`r=12` 的 `classify(near, far)`；
- **A-2 持久**：`rel(T, 2T)` 中位 < 0.1。
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, _pathlib.Path(__file__).resolve().parents[1].as_posix())

import torch

from scripts.m6_pools import N, build_pools, rel, run_spont
from scripts.m6s_attractors import classify

OUT = _pathlib.Path("sweep_results/m6ce_attractor_type")
K = 4
T_END, T_PREV, T_LONG = 1024, 960, 2048
N_INIT, SIGMA = 64, 1.0


@torch.no_grad()
def run_cfg(
    sd: int,
    p_long: float,
    g_local: float,
    radius: int,
    g_field: float,
    g_inh: float,
    dev: str,
    keep_defaults: bool = False,
) -> dict:
    # `keep_defaults=True` 走 `m6s` 的**原路径**（`net=None` + 全默认），用来复现它的已知档。
    net = None if keep_defaults else build_pools(sd, dev, K, 0.0, p_long=p_long)
    gen = torch.Generator().manual_seed(sd + 7717)
    ends, prevs, longs = [], [], []
    done = 0
    while done < N_INIT:
        b = min(32, N_INIT - done)
        v0 = (torch.randn(b, N, generator=gen) * SIGMA).to(dev)
        base = (sd, 0.5, 100 + sd, 0.7, 0.02, dev, K, 0.0, g_inh, -1.0)
        kw: dict = {"t_hist": 0, "v0": v0}
        if not keep_defaults:
            kw.update(
                {
                    "net": net,
                    "field_radius": radius,
                    "g_field": g_field,
                    "g_local": g_local,
                }
            )
        ends.append(run_spont(*base, t_spont=T_END, **kw)[0])
        prevs.append(run_spont(*base, t_spont=T_PREV, **kw)[0])
        longs.append(run_spont(*base, t_spont=T_LONG, **kw)[0])
        done += b
    F, P, L = torch.cat(ends), torch.cat(prevs), torch.cat(longs)
    n = F.shape[0]
    conv = torch.tensor([rel(P[i], F[i]) for i in range(n)])
    pers = torch.tensor([rel(F[i], L[i]) for i in range(n)])
    keep = conv < 0.05
    idx = keep.nonzero().squeeze(1).tolist()
    ds = [rel(F[i], F[j]) for a, i in enumerate(idx) for j in idx[a + 1 :]]
    near = sum(1 for d in ds if d < 0.05) / max(len(ds), 1)
    far = sum(1 for d in ds if d > 0.5) / max(len(ds), 1)
    srt = sorted(ds)
    return {
        "p_long": p_long,
        "g_local": g_local,
        "field_radius": radius,
        "g_field": g_field,
        "g_inh": g_inh,
        "firing": float(F.mean()),
        "converged": int(keep.sum()),
        "n_init": n,
        "near_frac": near,
        "far_frac": far,
        "form": classify(near, far),
        "persist_median": sorted(pers.tolist())[len(pers) // 2],
        "pair_min": srt[0] if srt else float("nan"),
        "pair_med": srt[len(srt) // 2] if srt else float("nan"),
        "pair_max": srt[-1] if srt else float("nan"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    grid = [
        # **A-0 必须走 m6s 的原路径**（net=None + 默认 g_field=1.0/field_radius=32/g_local=0）。
        # 2026-11-17 第一版把参数换成 0.25/8/2，对照因此没复现（收敛 [55, 1]），判决作废。
        ("A-0 离散(m6s 原路径)", 0.0, 0.0, 0, 0.0, 1.0, True),
        ("ctrl_p0.5", 0.5, 2.0, 8, 0.25, 0.0, False),
        ("plong0_r8", 0.0, 2.0, 8, 0.25, 0.0, False),
        ("plong0_r12", 0.0, 2.0, 12, 0.25, 0.0, False),
    ]
    res: dict = {"cells": []}
    for tag, pl, gl, fr, gf, gi, kd in grid:
        rows = [run_cfg(sd, pl, gl, fr, gf, gi, dev, keep_defaults=kd) for sd in range(args.seeds)]
        agg = {
            "tag": tag,
            "near_frac": sum(r["near_frac"] for r in rows) / len(rows),
            "far_frac": sum(r["far_frac"] for r in rows) / len(rows),
            "form": rows[0]["form"] if len({r["form"] for r in rows}) == 1 else "跨种子不一致",
            "persist_median": sorted(r["persist_median"] for r in rows)[len(rows) // 2],
            "converged": [r["converged"] for r in rows],
            "pair_med": sorted(r["pair_med"] for r in rows)[len(rows) // 2],
            "pair_max": sorted(r["pair_max"] for r in rows)[len(rows) // 2],
            "firing": sum(r["firing"] for r in rows) / len(rows),
            "rows": rows,
        }
        res["cells"].append(agg)
        print(
            f"  {tag:16s} 近 {agg['near_frac']:.2f}  远 {agg['far_frac']:.2f}  "
            f"**{agg['form']}**  持久 {agg['persist_median']:.3f}  "
            f"配对中位 {agg['pair_med']:.3f}  收敛 {agg['converged']}  发放 {agg['firing']:.4f}",
            flush=True,
        )
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
        )

    print("\n判：")
    a0 = res["cells"][0]
    print(
        f"  A-0 已知离散档判成「{a0['form']}」"
        + ("  ⇒ 仪器复现" if a0["form"] == "离散多吸引子" else "  ⇒ **仪器没复现**")
    )
    r12 = next(c for c in res["cells"] if c["tag"] == "plong0_r12")
    print(f"  A-1 r=12 判成 **{r12['form']}**")
    if r12["form"] == "连续吸引子":
        print("    ⇒ **`D = 6.8` 是真空流形的维数**（状态空间真的是连续统）")
    elif r12["form"] == "离散多吸引子":
        print("    ⇒ **`D = 6.8` 只是盆数**，不是流形维数")
    else:
        print("    ⇒ 单一吸引子 ⇒ `D` 应由初值以外的因素给出，需重查")
    print(
        f"  A-2 持久中位 {r12['persist_median']:.3f} "
        + ("⇒ 驻定" if r12["persist_median"] < 0.1 else "⇒ **不驻定**")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
