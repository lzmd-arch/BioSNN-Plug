"""频谱细扫：找不应期的分支切换点，并试"把 T=2 推上周期 3"的场（2026-11-20）。

离线、CPU、不建个体。输出 `sweep_results/spectrum/sweep.png` + `sweep.csv`。
"""

from __future__ import annotations

import csv
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from scripts.m6_pools import build_pools, run_spont

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = _pathlib.Path("sweep_results/spectrum")
SEED = 7
N = 512
B = 8


def peak_of(kw: dict) -> float:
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
        **kw,
    )
    rate = out[1].float().mean(dim=1)
    rate = rate - rate.mean(dim=1, keepdim=True)
    psd = torch.fft.rfft(rate, dim=1).abs() ** 2
    psd = psd.mean(0)[1:]
    # **分母必须是记录窗长度**（snaps 的时间维），不是 t_spont——
    # 否则峰会被系统性缩小一倍（2026-11-20 踩过：0.25 其实是 0.5）。
    return float(int(psd.argmax()) + 1) / float(rate.shape[1])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    # A：T 细扫（0.8–1.5）
    ts = [0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.40, 1.50]
    for t in ts:
        p = peak_of({"refractory": 1.0, "ref_rho": round(1.0 / t, 4)})
        rows.append({"part": "T", "label": f"T={t:.2f}", "peak": round(p, 4)})
        print(f"T={t:.2f} 峰 {p:.4f}")
    # **复现性检查**：同一配置跑两次，峰必须相同
    _a = peak_of({"refractory": 2.0, "ref_rho": 1.0})
    _b = peak_of({"refractory": 2.0, "ref_rho": 1.0})
    print(f"复现性：T=2 两次 {_a:.4f} / {_b:.4f} {'✅' if _a == _b else '❌ 有随机泄漏'}")
    rows.append({"part": "base", "label": "T=2 基线", "peak": round(_a, 4)})
    # B：把 T=2 推上去
    pushes = [
        ("驱动 .332 a=.2", {"refractory": 2.0, "drive_freq": 1.0 / 3.0, "drive_amp": 0.2}),
        ("驱动 .332 a=.4", {"refractory": 2.0, "drive_freq": 1.0 / 3.0, "drive_amp": 0.4}),
        ("驱动 .25 a=.3", {"refractory": 2.0, "drive_freq": 0.25, "drive_amp": 0.3}),
        (
            "陷波 lag2 g=1",
            {"refractory": 2.0, "counter_mode": 3, "counter_lag": 2, "counter_gain": 1.0},
        ),
        (
            "陷波 lag3 g=1",
            {"refractory": 2.0, "counter_mode": 3, "counter_lag": 3, "counter_gain": 1.0},
        ),
        (
            "陷波 lag4 g=1",
            {"refractory": 2.0, "counter_mode": 3, "counter_lag": 4, "counter_gain": 1.0},
        ),
        ("慢态回拉 .05", {"refractory": 2.0, "counter_mode": 4, "counter_gain": 0.05}),
        ("慢态回拉 .10", {"refractory": 2.0, "counter_mode": 4, "counter_gain": 0.10}),
    ]
    for label, kw in pushes:
        p = peak_of(kw)
        rows.append(
            {
                "part": "push",
                "label": label,
                "peak": round(p, 4),
                **{k: str(v) for k, v in kw.items()},
            }
        )
        print(f"{label:<16} 峰 {p:.4f}")
    with (OUT / "sweep.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["part", "label", "peak"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    # 图
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    tr = [r for r in rows if r["part"] == "T"]
    a1.plot([float(r["label"][2:]) for r in tr], [r["peak"] for r in tr], "o-")
    a1.set_xlabel("有效不应期 T（步）")
    a1.set_ylabel("谱峰（周期/步）")
    a1.set_title("分支切换点")
    a1.grid(alpha=0.3)
    pr = [r for r in rows if r["part"] == "push"]
    a2.barh([r["label"] for r in pr], [r["peak"] for r in pr], color="tab:orange")
    a2.axvline(1 / 3, color="tab:green", ls="--", lw=1, label="目标分支（周期 3）")
    a2.set_xlim(0, 0.55)
    a2.set_xlabel("谱峰")
    a2.set_title("把 T=2 推上去的尝试")
    a2.legend()
    fig.tight_layout()
    fig.savefig(OUT / "sweep.png", dpi=130)
    print(f"→ {OUT / 'sweep.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
