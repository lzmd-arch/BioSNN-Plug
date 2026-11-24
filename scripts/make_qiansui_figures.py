"""生成三张图：基因组（149 器）、意识海（32×32 状态）、频谱（群体率）。

数据全部来自**真实档案**与**一次真实仿真**，不是示意图。

用法：
    python scripts/make_figures.py --arc <档案> --out <目录>
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools, run_spont

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200


def _load(arc: pathlib.Path, dev: str):
    d = json.loads(arc.read_text(encoding="utf-8"))
    body = d.get("body") or {}
    ns = int(d.get("net_seed") or 0)
    base = build_pools(ns, dev, 4, 0.0)
    w_in = torch.tensor(body["w_in"], dtype=torch.float32, device=dev).reshape(base[0].shape)
    pre = torch.tensor(body["pre"], dtype=torch.long, device=dev).reshape(base[1].shape)
    wrec = torch.tensor(body["wrec"], dtype=torch.float32, device=dev).reshape(base[2].shape)
    return d, ns, (w_in, pre, wrec, base[3])


def fig_genome(organs: list[float], out: pathlib.Path) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 2.8))
    xs = list(range(len(organs)))
    mapped = {0: "field_radius", 1: "g_field", 2: "g_local", 3: "p_long", 4: "telomere_t0"}
    colors = ["#d62728" if i in mapped else "#4c72b0" for i in xs]
    ax.bar(xs, organs, color=colors, width=0.9, linewidth=0)
    # **前 5 个器挤在一起**，用文本框列出来，不用箭头（会叠成一团）
    _lines = "\n".join(f"{i} {name} = {organs[i]:.3f}" for i, name in mapped.items())
    ax.text(
        0.30,
        0.95,
        _lines,
        transform=ax.transAxes,
        fontsize=7,
        color="#d62728",
        va="top",
        family="monospace",
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#d62728", "lw": 0.6},
    )
    ax.set_xlim(-1, len(organs))
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("器的下标（共 149 个；红色 = 经 ORGAN_MAP 映射到引擎参数）", fontsize=8)
    ax.set_ylabel("表达值", fontsize=8)
    ax.set_title("基因组：149 个器的取值（来自档案 organs 字段）", fontsize=10)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_mindsea(rates: torch.Tensor, out: pathlib.Path) -> None:
    side = 32
    r = rates.reshape(side, side).numpy()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), gridspec_kw={"width_ratios": [1.15, 1.0]})
    im = axes[0].imshow(r, cmap="viridis", interpolation="nearest")
    axes[0].set_title("意识海：32×32 环面上的逐神经元发放率", fontsize=10)
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.02)
    axes[1].hist(r.ravel(), bins=40, color="#4c72b0")
    axes[1].set_title(f"发放率分布（均值 {r.mean():.4f}）", fontsize=10)
    axes[1].set_xlabel("发放率", fontsize=8)
    axes[1].set_ylabel("神经元数", fontsize=8)
    axes[1].tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_spectrum(pop: torch.Tensor, out: pathlib.Path) -> None:
    x = pop.float() - pop.float().mean()
    p = torch.fft.rfft(x).abs() ** 2
    freqs = torch.fft.rfftfreq(x.numel(), d=1.0).numpy()
    pw = (p / p.max()).numpy()
    fig, ax = plt.subplots(figsize=(9.0, 2.9))
    ax.plot(freqs, pw, color="#4c72b0", lw=1.2)
    ax.axvline(0.5, color="#d62728", ls="--", lw=1.0)
    ax.annotate(
        "奈奎斯特 0.5",
        (0.5, 0.85),
        xytext=(0.36, 0.9),
        fontsize=8,
        color="#d62728",
        arrowprops={"arrowstyle": "->", "lw": 0.6, "color": "#d62728"},
    )
    ax.set_xlabel("频率（每步）", fontsize=8)
    ax.set_ylabel("归一化功率", fontsize=8)
    ax.set_title("频谱：群体发放率的功率谱（真实仿真，512 步）", fontsize=10)
    ax.tick_params(labelsize=7)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arc", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    d, ns, net = _load(a.arc, "cpu")
    organs = d.get("organs") or []
    fig_genome(organs, a.out / "genome.png")
    print(f"✅ genome.png（{len(organs)} 器）")

    hist = make_family_hist(0, 11, 256, 4, "cpu", conc=1.0)
    out = run_spont(
        ns,
        0.5,
        0,
        1.0,
        0.02,
        "cpu",
        4,
        t_hist=256,
        t_spont=512,
        record_len=512,
        hist_in=hist,
        net=net,
    )
    rates, snaps, _ = out[0], out[1], out[2]
    fig_mindsea(rates.mean(0), a.out / "mindsea.png")
    print("✅ mindsea.png")

    pop = snaps.float().mean(dim=(0, 1))  # (T,) 群体发放率时间序列
    fig_spectrum(pop, a.out / "spectrum.png")
    print("✅ spectrum.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
