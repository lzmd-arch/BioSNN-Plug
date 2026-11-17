"""M6bs：**涡旋臂（单独跑）** —— 凝聚体波函数内部的拓扑缺陷

## 为什么必须单独一臂

涡旋需要**相位**，而 `run_spont` 给的是实值脉冲率——实数的"相位"没有意义。
所以本臂走 `m6bc` 的**复值引擎**。

## 两条环面守卫（用户 2026-11-17）

1. **带符号总和 = 0**（离散旋度是梯度，环面无边界）；
2. **总涡旋数必为偶**（正负配对）。**奇数 = 仪器 bug，不问物理。**

## 词汇纪律（用户 2026-11-17）

「涡旋」在本仓的**操作定义**：
> 32×32 环面上、**相位缓变**的复波函数，逐格点用链变量算绕数，
> `|w| ≥ 1` 的格点数（带符号和为 0、总数为偶）。

**这个定义只对位置基成立**，且只在**占据宏观**（相位锐利）时有意义。
`相干性` 尚未有操作定义，**本臂不声称任何相干性结论**。
"""

from __future__ import annotations

import argparse
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, _pathlib.Path(__file__).resolve().parents[1].as_posix())

import torch

from scripts.condensate import dominant_mode, occupation, vortex_guards
from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools
from scripts.m6bc_complex import run_complex

OUT = _pathlib.Path("sweep_results/m6bs_vortex")
K = 4
T_HIST = 1024
PER_FAM = 8
SIGMAS = (0.0, 0.02, 0.1, 0.3)


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    res: dict = {"cells": {}}
    for sigma in SIGMAS:
        rows = []
        for sd in range(args.seeds):
            net = build_pools(sd, dev, K, 0.0, p_long=0.5)
            zs = []
            for fam in range(2):
                toks = make_family_hist(fam, sd * 809 + fam * 43 + 21, T_HIST, PER_FAM, dev)
                _, zm = run_complex(sd, dev, toks, sigma_omega=sigma, net=net)
                zs.append(zm)
            psi = torch.cat(zs)
            mode = dominant_mode(psi)
            g = vortex_guards(mode)
            occ = occupation(psi)
            rows.append({"vortices": g["total"], **g, **occ})
            print(
                f"  σ_ω={sigma:g} seed {sd}: 凝聚 {occ['condensate']:.3f}"
                f"  碎片化 {occ['fragmentation']:.0f}  **涡旋 {g['total']}**"
                f"  带符号和 {g['signed_sum']}  "
                f"({'守卫过' if g['signed_ok'] and g['parity_ok'] else '**守卫不过**'})",
                flush=True,
            )
        v = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
        res["cells"][f"sigma={sigma:g}"] = v
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1, default=float),
            encoding="utf-8",
            newline=chr(10),
        )

    print("")
    print("判：")
    ok = [k for k, v in res["cells"].items() if v["signed_ok"] >= 1.0 and v["parity_ok"] >= 1.0]
    print(f"  V-0 守卫全过的档：{ok or '无'} => {'可读' if ok else '**仪器不过，作废**'}")
    for k, v in res["cells"].items():
        print(f"  {k}: 涡旋 {v['vortices']:.1f}  凝聚 {v['condensate']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
