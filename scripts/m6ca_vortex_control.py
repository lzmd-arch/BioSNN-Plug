"""M6ca：涡旋仪器的**对照臂** —— 上一臂的量可能根本不是涡旋

## 为什么要做这一臂

`m6bs` 报了「σ=0.3 出现 34 个涡旋」，逐种子看是 **0 / 102 / 0**。
更糟的是，那条链用的状态是

```python
z.mean(2)  # (B, N, record_len) 沿时间取平均
```

**复振荡信号的时间平均会把相位平均掉。** 若主导模的相位实际上是时间平均的残渣，
那"涡旋数"量的就是**残渣的随机环绕**——而这恰好会同时满足
`m6bs` 的两条守卫（带符号和为 0、总数为偶），因为**噪声自己就配平**。

## 三种读数对照

| 读数 | 状态取法 | 若相位是时间平均的残渣，预测 |
| :--- | :--- | :--- |
| `avg`（原仪器） | `z.mean(2)` | 涡旋数随种子乱跳、逐时刻不稳 |
| **`snap`（改法）** | **单个时刻的 `z[..., t]`** | 若有真缺陷，**逐时刻稳定** |
| `scramble`（零假设） | 把 `snap` 的相位逐格点随机重排 | 涡旋数应与 `snap` 相当 ⇒ 只是噪声 |

## 判据（写死）

- **VC-0**：逐种子、逐时刻的值**必须全部列出**，不许只报均值；
- **VC-1 真缺陷** ★★：`snap` 的涡旋数在**时刻之间**的变异系数 < 0.5，
  且 ≥5/6 种子非零；
- **VC-2 非噪声** ★★：`snap` 的计数 > `scramble` 的计数 × 3；
- **VC-3 原仪器作废条件**：若 `snap` 稳而 `avg` 不稳 ⇒ **`m6bs` 作废，读数换 `snap`**。
- **若 `snap` 与 `scramble` 相当** ⇒ **这个引擎里没有涡旋**，整条拓扑缺陷线关掉。
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, _pathlib.Path(__file__).resolve().parents[1].as_posix())

import torch

from scripts.condensate import dominant_mode, occupation, vortex_guards
from scripts.hist_families import make_family_hist
from scripts.m6_pools import N, build_pools
from scripts.m6bc_complex import run_complex

OUT = _pathlib.Path("sweep_results/m6ca_vortex_control")
K = 4
T_HIST = 1024
PER_FAM = 8
SIGMAS = (0.1, 0.3, 0.5)
N_SNAP = 8


def _scramble_phase(field: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """保留振幅，把相位逐点替换成独立均匀随机（零假设）。"""
    amp = field.abs()
    u = torch.rand(field.shape, generator=gen, device=field.device)
    return amp * torch.exp(2j * torch.pi * u)


def _count(field: torch.Tensor) -> dict:
    g = vortex_guards(field)
    return {
        "total": g["total"],
        "signed_sum": g["signed_sum"],
        "ok": bool(g["signed_ok"] and g["parity_ok"]),
    }


@torch.no_grad()
def cell(sd: int, sigma: float, dev: str) -> dict:
    net = build_pools(sd, dev, K, 0.0, p_long=0.5)
    zs, avgs = [], []
    for fam in range(2):
        toks = make_family_hist(fam, sd * 809 + fam * 43 + 21, T_HIST, PER_FAM, dev)
        _r, zm, seq = run_complex(sd, dev, toks, sigma_omega=sigma, net=net, return_seq=True)
        zs.append(seq)
        avgs.append(zm)
    seq = torch.cat(zs, 0)  # (B, N, T)
    zm = torch.cat(avgs, 0)  # (B, N)

    avg_mode = dominant_mode(zm)
    avg_c = _count(avg_mode)

    T = seq.shape[2]
    idx = [round(k * (T - 1) / (N_SNAP - 1)) for k in range(N_SNAP)]
    snap_counts, scram_counts = [], []
    gen = torch.Generator(device=dev).manual_seed(sd * 7919 + int(sigma * 1000))
    for t in idx:
        m = dominant_mode(seq[:, :, t])
        snap_counts.append(_count(m)["total"])
        scram_counts.append(_count(_scramble_phase(m, gen))["total"])

    occ = occupation(zm)
    sc = torch.tensor(snap_counts, dtype=torch.float32)
    rc = torch.tensor(scram_counts, dtype=torch.float32)
    return {
        "seed": sd,
        "sigma": sigma,
        "avg_total": avg_c["total"],
        "avg_ok": avg_c["ok"],
        "snap_counts": snap_counts,
        "scram_counts": scram_counts,
        "snap_mean": float(sc.mean()),
        "snap_cv": float(sc.std() / max(float(sc.mean()), 1e-9)),
        "scram_mean": float(rc.mean()),
        "condensate": float(occ["condensate"]),
        "fragmentation": float(occ["fragmentation"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert N == 1024
    args.out.mkdir(parents=True, exist_ok=True)

    res: dict = {"cells": []}
    for sigma in SIGMAS:
        rows = [cell(sd, sigma, dev) for sd in range(args.seeds)]
        res["cells"].append({"sigma": sigma, "rows": rows})
        for r in rows:
            print(
                f"  σ={sigma:g} seed{r['seed']}: avg {r['avg_total']:4d} | "
                f"snap 逐时刻 {r['snap_counts']}  均值 {r['snap_mean']:6.2f} "
                f"CV {r['snap_cv']:.2f} | 打乱 {r['scram_mean']:6.2f} | "
                f"凝聚 {r['condensate']:.3f}",
                flush=True,
            )
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
        )

    print("\n判：")
    for c in res["cells"]:
        rows = c["rows"]
        n6 = len(rows)
        nonzero = sum(1 for r in rows if r["snap_mean"] > 0)
        cv_ok = sum(1 for r in rows if r["snap_cv"] < 0.5)
        snap_m = sum(r["snap_mean"] for r in rows) / n6
        scram_m = sum(r["scram_mean"] for r in rows) / n6
        print(
            f"  σ={c['sigma']:g}: snap 均值 {snap_m:.2f}  打乱 {scram_m:.2f} "
            f"比值 {snap_m / max(scram_m, 1e-9):.2f} | 非零种子 {nonzero}/{n6} "
            f"| CV<0.5 的种子 {cv_ok}/{n6}"
        )
        if snap_m > 3 * max(scram_m, 1e-9) and nonzero * 2 > n6 and cv_ok * 2 > n6:
            print("    VC-1/2 过 ⇒ 涡旋是真的")
        elif abs(snap_m - scram_m) < 0.5 * max(snap_m, scram_m, 1e-9):
            print("    VC-1/2 **不过** ⇒ snap 与打乱相当 ⇒ **这个引擎里没有涡旋**")
        else:
            print("    VC-1/2 **不过**（部分条件不满足）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
