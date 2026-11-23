"""挑一个**稳定的个体**并导出到 ESP32 能吃的格式。

- 板子上跑的是**缩小版**（N=256、K=2 池、每步 32 条连接），否则 240 MHz 跑不动；
- 先在这里跑 60 个纪元验稳定（D/发放在带内），**不稳就不导出**；
- 导出内容：`pre_index`、`w_rec`、池编号、常数（f32 小端）+ 一个 JSON 头。

用法：python scripts/export_individual_esp32.py --seed 777 --out firmware/esp32_qiansui_rust/individual
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

os.environ.setdefault("SIG_LATTICE", "16")  # N = 16² = 256，必须在 import 之前
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.m6_pools import N, build_pools, run_spont


def eff(r: torch.Tensor) -> float:
    z = r / r.norm(dim=1, keepdim=True).clamp(min=1e-24)
    g = z @ z.T / z.shape[0]
    ev = torch.linalg.svdvals(g).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--steps", type=int, default=256, help="每纪元输入步数（板上同值）")
    ap.add_argument("--out", default="firmware/esp32_qiansui_rust/individual")
    a = ap.parse_args()
    dev = "cpu"
    net = build_pools(a.seed, dev, 2, 0.0)
    w_in, pre, wrec, pid = net
    g = torch.Generator().manual_seed(a.seed + 13)
    hist = torch.randint(0, 8, (4, a.steps), generator=g)
    ds, fs = [], []
    for _ep in range(int(a.epochs)):
        r, _s, _e = run_spont(
            a.seed,
            0.5,
            0,
            1.0,
            0.02,
            dev,
            2,
            t_hist=a.steps,
            t_spont=64,
            record_len=64,
            hist_in=hist,
            net=net,
            theta=0.5,
            g_local=0.3083,
            g_field=0.2524,
            field_radius=4.0,
            inh_frac=0.0,
            hetero_tau=0.0,
            stdp=0.0,
            field_modes=1,
            field_mode_gain=1.0,
            slow_frac=0.0,
            eta_gain=-1.0,
        )
        ds.append(eff(r))
        fs.append(float(r.mean()))
    lo_d, hi_d = min(ds), max(ds)
    lo_f, hi_f = min(fs), max(fs)
    ok = (lo_d >= 1.05 and hi_d <= 3.0) and (lo_f >= 0.005 and hi_f <= 0.35)
    print(
        f"N={N} 纪元 {a.epochs}：D {lo_d:.3f}–{hi_d:.3f} ｜ 发放 {lo_f:.4f}–{hi_f:.4f} ⇒ {'稳定' if ok else '不稳'}"
    )
    if not ok:
        print("**不导出**：先换种子或工作点，别把不稳的个体放到板子上。")
        return 1
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    header = {
        "seed": a.seed,
        "N": int(N),
        "steps": int(a.steps),
        "K": 2,
        "theta": 0.5,
        "leak": 0.95,
        "g_local": 0.3083,
        "g_field": 0.2524,
        "field_radius": 4.0,
        "refractory": 2.0,
        "fan_in": int(pre.shape[1]),
        "D_range": [round(lo_d, 3), round(hi_d, 3)],
        "f_range": [round(lo_f, 4), round(hi_f, 4)],
    }
    (out / "header.json").write_text(
        json.dumps(header, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    w_in.contiguous().to(torch.float32).numpy().tofile(out / "w_in.f32")
    pre.to(torch.int32).numpy().tofile(out / "pre_index.i32")
    wrec.contiguous().to(torch.float32).numpy().tofile(out / "w_rec.f32")
    pid.to(torch.int32).numpy().tofile(out / "pool.i32")
    print(
        f"导出到 {out}：pre_index {tuple(pre.shape)}、w_rec {tuple(wrec.shape)}、pool {tuple(pid.shape)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
