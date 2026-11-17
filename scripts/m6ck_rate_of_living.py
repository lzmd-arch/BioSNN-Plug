"""M6ck：端粒磨损率到底在数什么？—— **rate-of-living 的判别检验**

## 预注册（跑之前写死）

端粒按**量子时间**磨损。若 `磨损 ∝ 事件数`，那"D 高 ⇒ 老得快"只是"活动多"的平凡中介。

**归一化：`每脉冲磨损 = 量子时间增量 / 脉冲数`。**

| 结局 | 判 |
| :--- | :--- |
| ① 两个工作点的每脉冲磨损**相同** | 磨损只是活动计数器 ⇒ 观察降级为平凡读法 |
| ② 每脉冲磨损**随 D 单调增** | **深度本身有独立能耗价** ⇒ rate-of-living 重现成立 |

两个结局都写去处，不追线。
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
from scripts.genome_history import fubini_study
from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools, run_spont

OUT = _pathlib.Path("sweep_results/m6ck_rate_of_living")
T_HIST, T_SPONT, PER_FAM = 1024, 2048, 8
EPOCHS = 8


@torch.no_grad()
def measure(radius: int, sd: int, dev: str) -> dict:
    C = dict(vault.CONSTANTS)
    C["field_radius"] = radius
    net = build_pools(sd, dev, C["K_pools"], C["beta"], p_long=C["p_long"])
    prev, qtime, spikes = None, 0.0, 0.0
    for ep in range(EPOCHS):
        toks = make_family_hist(ep % 8, sd * 809 + ep * 7919, T_HIST, PER_FAM, dev)
        rates = run_spont(
            sd,
            0.5,
            0,
            0.7,
            0.02,
            dev,
            C["K_pools"],
            0.0,
            0.0,
            -1.0,
            hist_in=toks,
            t_spont=T_SPONT,
            net=net,
            field_radius=radius,
            g_field=C["g_field"],
            g_local=C["g_local"],
        )[0].cpu()
        st = rates.mean(0)
        if prev is not None:
            qtime += fubini_study(prev, st)
        prev = st
        spikes += float(rates.mean()) * rates.shape[1]  # 每样本每步的脉冲数，逐纪元累加
    return {
        "radius": radius,
        "qtime": qtime,
        "qtime_per_epoch": qtime / max(EPOCHS - 1, 1),
        "spikes": spikes,
        "wear_per_spike": qtime / max(spikes, 1e-12),
        "firing": spikes / max(EPOCHS * rates.shape[1], 1e-12),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    res: dict = {"cells": []}
    for radius in (2, 8, 12):
        rows = [measure(radius, sd, dev) for sd in range(args.seeds)]
        agg = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
        agg["seeds"] = [round(r["wear_per_spike"], 6) for r in rows]
        res["cells"].append(agg)
        print(
            f"  r={radius:2d}  量子时间/纪元 {agg['qtime_per_epoch']:.4f}  发放 {agg['firing']:.4f}  "
            f"**每脉冲磨损 {agg['wear_per_spike']:.5f}**  逐种子 {agg['seeds']}",
            flush=True,
        )
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
        )

    print("\n判：")
    w = [c["wear_per_spike"] for c in res["cells"]]
    lo, hi = min(w), max(w)
    ratio = hi / max(lo, 1e-12)
    print(f"  每脉冲磨损 {[round(x, 5) for x in w]}  最大/最小 = {ratio:.2f}")
    if ratio < 1.5:
        print("  ① **相同** ⇒ 磨损只是活动计数器，观察降级为平凡读法")
    else:
        inc = all(w[i] <= w[i + 1] * 1.1 for i in range(len(w) - 1))
        print(
            f"  ② **不同**（{ratio:.1f}×）"
            + ("，且单调 ⇒ **深度有独立能耗价**" if inc else "，但不单调")
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
