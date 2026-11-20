"""频谱图谱：把不同"身体/场"配置的功率谱画在一张图上（2026-11-20）。

**只读/离线**：直接调 `run_spont`（CPU、固定种子、随机 token 输入），不建个体、不写档案馆。

用法：
    python scripts/spectrum_atlas.py
输出：`sweep_results/spectrum/atlas.png` + `atlas.csv`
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
N_STEPS = 512
B = 8

CONFIGS = [
    ("T=2（基线）", {"refractory": 2.0, "ref_rho": 1.0}),
    ("T=1", {"refractory": 1.0, "ref_rho": 1.0}),
    ("T=0.75", {"refractory": 1.0, "ref_rho": 1.3333}),
    ("T=1.25", {"refractory": 1.0, "ref_rho": 0.8}),
    ("T=1.5", {"refractory": 3.0, "ref_rho": 2.0}),
    ("T=1.75", {"refractory": 1.0, "ref_rho": 0.5714}),
    ("T=0（无不应期）", {"refractory": 0.0, "ref_rho": 1.0}),
    ("T=2 + 慢驱动 .002", {"refractory": 2.0, "drive_freq": 0.002, "drive_amp": 0.4}),
    (
        "T=1 + 陷波 lag2",
        {"refractory": 1.0, "counter_mode": 3, "counter_lag": 2, "counter_gain": 0.5},
    ),
    (
        "T=1 + 陷波 lag3",
        {"refractory": 1.0, "counter_mode": 3, "counter_lag": 3, "counter_gain": 0.5},
    ),
    ("T=1 + 慢态回拉 .3", {"refractory": 1.0, "counter_mode": 4, "counter_gain": 0.3}),
    ("T=1 + 减共模", {"refractory": 1.0, "counter_mode": 2}),
    ("T=2 阈值动力学", {"refractory": 2.0, "ref_mode": 1, "thr_gain": 0.3, "thr_decay": 0.9}),
    ("T=1 阈值动力学", {"refractory": 1.0, "ref_mode": 1, "thr_gain": 0.3, "thr_decay": 0.9}),
    ("T=0 阈值动力学", {"refractory": 0.0, "ref_mode": 1, "thr_gain": 0.3, "thr_decay": 0.9}),
]


def spectrum(kw: dict) -> tuple[torch.Tensor, float, float]:
    net = build_pools(SEED, "cpu", 1, 0.0, 0.0)
    g = torch.Generator().manual_seed(SEED + 5)
    hist = torch.randint(0, 64, (B, N_STEPS), generator=g)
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
        t_spont=N_STEPS,
        record_len=256,
        net=net,
        **kw,
    )
    snaps = out[1].float()  # (B, N, T)
    rate = snaps.mean(dim=1)  # (B, T)
    rate = rate - rate.mean(dim=1, keepdim=True)
    psd = torch.fft.rfft(rate, dim=1).abs() ** 2
    psd = psd.mean(0)[1:]  # 去直流
    freqs = torch.arange(1, psd.numel() + 1).float() / float(rate.shape[1])
    peak = float(freqs[int(psd.argmax())])
    return psd, freqs, peak


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    n = len(CONFIGS)
    fig, axes = plt.subplots((n + 2) // 3, 3, figsize=(13, 3.2 * ((n + 2) // 3)))
    axes = axes.ravel()
    rows = []
    for i, (label, kw) in enumerate(CONFIGS):
        psd, freqs, peak = spectrum(kw)
        ax = axes[i]
        ax.loglog(freqs.numpy(), (psd / psd.max()).numpy() + 1e-12)
        ax.axvline(peak, color="tab:red", lw=0.8, ls="--")
        ax.set_title(f"{label}\n峰 {peak:.3f}", fontsize=9)
        ax.set_xlabel("频率（周期/步）", fontsize=8)
        ax.set_ylabel("归一化功率", fontsize=8)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=7)
        rows.append({"config": label, "peak": round(peak, 4), **{k: str(v) for k, v in kw.items()}})
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.tight_layout()
    png = OUT / "atlas.png"
    fig.savefig(png, dpi=130)
    with (OUT / "atlas.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "config",
                "peak",
                "refractory",
                "ref_rho",
                "drive_freq",
                "drive_amp",
                "counter_mode",
                "counter_lag",
                "counter_gain",
            ],
        )
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in w.fieldnames})
    print(f"→ {png}")
    for r in rows:
        print(f"  {r['config']:<22} 峰 {r['peak']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
