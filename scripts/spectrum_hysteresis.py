"""滞后检验 + 切换点细扫（2026-11-20）。

问题：周期 3 → 周期 2 能被场推下去；**撤场之后她回来吗？**
- 不回来 ⇒ 真双稳（有回线）；
- 回来 ⇒ 只是阈值效应（场在时被压住，场一走就弹回）。

做法：`run_spont` 支持 `v_start`，所以可以分两段跑：
  第一段 = 推（T=1 + 陷波 lag3）
  第二段 = 不带场，把第一段的末态当起点

离线、CPU、不建个体。
"""

from __future__ import annotations

import csv
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.m6_pools import build_pools, run_spont

OUT = _pathlib.Path("sweep_results/spectrum")
SEED = 7
N = 512
B = 8


def run(kw: dict, v_start=None):
    net = build_pools(SEED, "cpu", 1, 0.0, 0.0)
    g = torch.Generator().manual_seed(SEED + 5)
    hist = torch.randint(0, 64, (B, N), generator=g)
    out = run_spont(
        SEED,
        0.5,
        0,
        0.2,
        0.02,
        "cpu",
        1,
        0.0,
        0.0,
        -1.0,
        hist_in=hist,
        t_spont=N,
        record_len=256,
        net=net,
        v_start=v_start,
        return_state=True,
        **kw,
    )
    _rates, snaps, _e, v_end = out
    rate = snaps.float().mean(dim=1)
    rate = rate - rate.mean(dim=1, keepdim=True)
    psd = torch.fft.rfft(rate, dim=1).abs() ** 2
    psd = psd.mean(0)[1:]
    peak = float(int(psd.argmax()) + 1) / float(rate.shape[1])
    return peak, v_end


def main() -> int:
    rows = []
    # A：细扫切换点
    for t in (1.00, 1.01, 1.02, 1.03, 1.04, 1.05):
        p, _ = run({"refractory": 1.0, "ref_rho": 1.0 / t})
        rows.append({"part": "fine", "label": f"T={t:.2f}", "peak": round(p, 4)})
        print(f"T={t:.2f} 峰 {p:.4f}")
    # B：滞后——先推下去，再撤场
    push = {
        "refractory": 1.0,
        "ref_rho": 1.0,
        "counter_mode": 3,
        "counter_lag": 3,
        "counter_gain": 0.5,
    }
    base = {"refractory": 1.0, "ref_rho": 1.0}
    p_push, v_push = run(push)
    p_after, _ = run(base, v_start=v_push)
    p_ctrl1, v_ctrl = run(base)
    p_ctrl2, _ = run(base, v_start=v_ctrl)
    rows += [
        {"part": "hyst", "label": "T=1 推（场在）", "peak": round(p_push, 4)},
        {"part": "hyst", "label": "撤场后（从被推态起）", "peak": round(p_after, 4)},
        {"part": "hyst", "label": "对照 第一段", "peak": round(p_ctrl1, 4)},
        {"part": "hyst", "label": "对照 第二段", "peak": round(p_ctrl2, 4)},
    ]
    print(f"推（场在） {p_push:.4f}")
    print(f"撤场后     {p_after:.4f}")
    print(f"对照两段   {p_ctrl1:.4f} / {p_ctrl2:.4f}")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "hysteresis.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["part", "label", "peak"])
        w.writeheader()
        w.writerows(rows)
    print(f"→ {OUT / 'hysteresis.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
