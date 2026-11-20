"""高频探针：群体均值抹掉了什么（2026-11-21）。

三个盲点：
1. **Nyquist 墙**：0.5 周期/步是天花板，更快的东西在离散时间里不存在，不是没有；
2. **群体均值**：神经元**反相**的高频活动在均值里相消 ⇒ 看起来像"平的/静的"；
3. **亚阈值**：只看发放，膜电位的步内振荡看不见。

本脚本对同一批 `snaps` 同时给两个读数：
- 群体率谱（我们一直在用的）；
- **逐神经元**的平均发放率、平均 ISI、以及"相位-位置"相关（转圈图案的签名）。

用法：`python scripts/highfreq_probe.py`
"""

from __future__ import annotations

import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.m6_pools import build_pools, run_spont

SEED = 7
N = 512
B = 8


def probe(label: str, **kw) -> dict:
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
    snaps = out[1].float()  # (B, N, T)
    rate = snaps.mean(dim=1)
    rate = rate - rate.mean(dim=1, keepdim=True)
    psd = torch.fft.rfft(rate, dim=1).abs() ** 2
    psd = psd.mean(0)[1:]
    peak = float(int(psd.argmax()) + 1) / float(rate.shape[1])
    # 逐神经元
    per = snaps.mean(dim=(0, 2))  # (N,) 平均发放率
    z = snaps.mean(dim=0)  # (N, T)
    # 平均 ISI：每个神经元相邻两次发放的间隔
    isis = []
    for n in range(0, z.shape[0], 7):
        idx = torch.nonzero(z[n] > 0.5).flatten()
        if idx.numel() >= 3:
            isis.append(float((idx[1:] - idx[:-1]).float().mean()))
    isi = sum(isis) / len(isis) if isis else float("nan")
    # 相位-位置：每个神经元的活动重心（时间加权），与其在环/序号上的位置相关
    t = torch.arange(z.shape[1]).float()
    w = z / z.sum(dim=1, keepdim=True).clamp(min=1e-9)
    centroid = (w * t).sum(dim=1)
    pos = torch.arange(z.shape[0]).float()
    if centroid.std() > 1e-9 and pos.std() > 1e-9:
        corr = float(torch.corrcoef(torch.stack([pos, centroid]))[0, 1])
    else:
        corr = 0.0
    return {
        "label": label,
        "peak": round(peak, 4),
        "rate_mean": round(float(per.mean()), 4),
        "rate_std": round(float(per.std()), 4),
        "isi": round(isi, 2),
        "pos_phase_corr": round(corr, 3),
    }


def main() -> int:
    rows = [
        probe("T=1 计数器（周期3）", refractory=1.0, ref_rho=1.0),
        probe("T=2 计数器（Nyquist）", refractory=2.0, ref_rho=1.0),
        probe(
            "阈值动力学 gain=0.2（平谱）", refractory=1.0, ref_mode=1, thr_gain=0.2, thr_decay=0.9
        ),
        probe(
            "阈值动力学 gain=0.1（0.367）", refractory=1.0, ref_mode=1, thr_gain=0.1, thr_decay=0.9
        ),
    ]
    print(f"{'配置':<26}{'峰':>7}{'率均值':>8}{'率标准差':>9}{'ISI':>7}{'相位-位置':>9}")
    for r in rows:
        print(
            f"{r['label']:<26}{r['peak']:>7}{r['rate_mean']:>8}{r['rate_std']:>9}{r['isi']:>7}{r['pos_phase_corr']:>9}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
