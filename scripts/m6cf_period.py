"""M6cf：`r=12` 的驻定态是**不动点**还是**极限环**？

## 线索

`m6cd` 的逐个体时间自相关：`r=12` 的 **lag1 = −0.810、lag32 = +0.662**。
`lag1` 强负是不应期（`ref=2`）的必然结果，但 **`lag32` 强正是周期性的指纹**。

如果状态在环上跑，那么：

1. **"驻定性"的读数是假的**：`m6ce` 的 `rel(T=1024, 2T=2048)` 之所以只有 0.019，
   可能只是因为 **1024 正好是周期的整数倍** ⇒ 两个时刻同相。**换一个不整除的间隔就会露馅。**
2. **个体性可能是环的相位/形状**，而不是"落在哪个不动点"。

## 量什么

逐个体状态的自相关 `C(lag)`，`lag = 1..128`：

```
C(lag) = <x(t)·x(t+lag)> / <x(t)·x(t)>      x(t) = z(t) − mean_t z
```

## 判据

- **P-1 不动点**：`C(lag)` 单调衰减、无正峰 ⇒ 是**不动点**（`m6ce` 的持久性读数有效）；
- **P-2 极限环** ★★：`C(lag)` 在某个 `lag*` 出现**明显正峰**（> 0.5）⇒ **极限环**，
  周期 ≈ `lag*`（或其整数倍）⇒ **`m6ce` 的持久性必须用非整数倍间隔重测**；
- **P-3 对照**：`ctrl_p0.5` 应无正峰（它是 `D=1.003` 的唯一态）。
"""

from __future__ import annotations

import argparse
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))
_sys.path.insert(0, _pathlib.Path(__file__).resolve().parents[1].as_posix())

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools, run_spont

OUT = _pathlib.Path("sweep_results/m6cf_period")
K = 4
T_HIST, T_SPONT = 1024, 2048
FAMS = list(range(8))
REC = 512
LAGS = 128


@torch.no_grad()
def cell(
    sd: int, p_long: float, g_local: float, radius: int, g_field: float, per_fam: int, dev: str
) -> dict:
    net = build_pools(sd, dev, K, 0.0, p_long=p_long)
    seqs = []
    for fam in FAMS:
        toks = make_family_hist(fam, sd * 809 + fam * 43 + 21, T_HIST, per_fam, dev)
        _r, snaps, _e = run_spont(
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
            record_len=REC,
        )
        seqs.append(snaps.cpu())
    snaps = torch.cat(seqs, 0).float()  # (B, N, REC)
    x = snaps - snaps.mean(2, keepdim=True)
    den = (x * x).sum(dim=(1, 2)).clamp(min=1e-12)
    curve = []
    for lag in range(1, LAGS + 1):
        c = float(((x[:, :, lag:] * x[:, :, :-lag]).sum(dim=(1, 2)) / den).mean())
        curve.append(c)
    arr = torch.tensor(curve)
    # 找 4 之后的第一个正峰
    best_i, best_v = 0, 0.0
    for i in range(3, len(curve) - 1):
        if curve[i] > curve[i - 1] and curve[i] >= curve[i + 1] and curve[i] > best_v:
            best_i, best_v = i + 1, curve[i]
    return {
        "p_long": p_long,
        "g_local": g_local,
        "field_radius": radius,
        "g_field": g_field,
        "autocorr": curve,
        "peak_lag": best_i,
        "peak_value": best_v,
        "min_value": float(arr.min()),
        "firing": float(snaps.mean()),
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
        ("plong0_r12", 0.0, 2.0, 12, 0.25),
    ]
    res: dict = {"cells": []}
    for tag, pl, gl, fr, gf in grid:
        rows = [cell(sd, pl, gl, fr, gf, args.per_fam, dev) for sd in range(args.seeds)]
        agg = {
            "tag": tag,
            "peak_lag": [r["peak_lag"] for r in rows],
            "peak_value": [round(r["peak_value"], 3) for r in rows],
            "min_value": [round(r["min_value"], 3) for r in rows],
            "firing": sum(r["firing"] for r in rows) / len(rows),
            "rows": rows,
        }
        res["cells"].append(agg)
        cur = rows[0]["autocorr"]
        probe = " ".join(f"{k}:{cur[k - 1]:+.2f}" for k in (1, 2, 4, 8, 16, 32, 64, 128))
        print(f"  {tag:12s} C(lag) {probe}", flush=True)
        print(
            f"  {'':12s} 峰 lag {agg['peak_lag']} 峰高 {agg['peak_value']} "
            f"最低 {agg['min_value']}  发放 {agg['firing']:.4f}",
            flush=True,
        )
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
        )

    print("\n判：")
    for c in res["cells"]:
        pk = max(c["peak_value"])
        print(f"  {c['tag']:12s} 最大正峰 {pk:+.3f} @ lag {c['peak_lag']}")
        if pk > 0.5:
            print("    P-2 ⇒ **极限环**；`m6ce`/`m6s` 的持久性读数必须换非整数倍间隔重测")
        else:
            print("    P-1 ⇒ 不动点（无正峰）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
