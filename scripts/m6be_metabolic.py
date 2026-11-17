"""M6be：**代谢谱 —— 退相干率 × 表观熵生产率**（预注册 `prereg-metabolic-spectrum-v1.md`）

## 论点（用户 2026-11-17）

> 代谢 = 维持一个有稳态熵生产的工作点。
> 太相干 → 无记录、无热力学（熵冻结）；太退相干 → 无个体性。
> **耗散系统住在中间。**

## 旋钮与观测量

- **旋钮** `amp_gate`（连续振幅门控的旋转率）—— 相干供给的操作化；
- **表观熵生产**：粗粒化占用熵在**相邻时间块之间**的增长（不是绝对熵）；
- **个体性**：同一批状态的 MLP 可解码性。

## 粗粒化口径（预注册里写死，不在此处改）

8×8 空间桶；**用第 0 块的每桶分位数标定**，之后每一块都用同一把尺子量化，
所以熵的变化测的是**占用分布的漂移**，不是分位数重标定的假象。

## 判据（照预注册）

- **MS-0** 至少 3 档发放在窗 ⇒ 否则作废；
- **MS-1 非单调** ★★：熵生产随 `amp_gate` 先升后平再爆（存在中间平台）；
- **MS-2 个体性有峰** ★：可解码性在某一档最大、两端下降，峰位应与平台重合；
- **MS-3 对照**：若熵生产单调 ⇒ 写成"没有稳态耗散，只有冻结与热寂两端"。

**≥6 种子。**
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, _pathlib.Path(__file__).resolve().parents[1].as_posix())

import torch

from scripts.hist_families import make_family_hist, spatial_bins
from scripts.instrument import FIRING_WINDOW, majority_baseline, mlp_probe
from scripts.m6_pools import build_pools, run_spont

OUT = _pathlib.Path("sweep_results/m6be_metabolic")
K, SIDE = 4, 32
T_HIST, T_SPONT, T_LATE = 1024, 2048, 512
FAMS = list(range(8))
P_LONG = 0.5
N_BLOCK = 8
N_LEVEL = 8


def block_states(snaps: torch.Tensor) -> list[torch.Tensor]:
    """`(B,N,T_LATE)` → 8 个时间块的均值 `(B,N)`。"""
    step = snaps.shape[2] // N_BLOCK
    return [snaps[:, :, k * step : (k + 1) * step].mean(2) for k in range(N_BLOCK)]


def occupancy_entropy(blocks: list[torch.Tensor]) -> tuple[float, list[float]]:
    """占用熵：**第 0 块标定分位数**，之后每块用同一把尺子量化。返回 `(生产, 逐块熵)`。"""
    coarse = [spatial_bins(b.contiguous()) for b in blocks]  # 每块 (B, 64)
    base = coarse[0]
    qs = torch.quantile(base, torch.linspace(0, 1, N_LEVEL + 1)[1:-1], dim=0)  # (7, 64)
    hs: list[float] = []
    for c in coarse:
        # 每个空间桶用自己的分位数（bucketize 只收 1-D 边界，只能逐桶做）
        idx = torch.stack(
            [torch.bucketize(c[:, b].contiguous(), qs[:, b]) for b in range(c.shape[1])], 1
        )
        h_bins = []
        for b in range(idx.shape[1]):
            cnt = torch.bincount(idx[:, b].reshape(-1), minlength=N_LEVEL).float()
            p = cnt / cnt.sum()
            p = p[p > 0]
            h_bins.append(float(-(p * p.log()).sum()))
        hs.append(sum(h_bins) / len(h_bins))
    ep = sum(hs[k + 1] - hs[k] for k in range(len(hs) - 1)) / (len(hs) - 1)
    return ep, hs


@torch.no_grad()
def collect(seed: int, amp: float, per_fam: int, dev: str):
    net = build_pools(seed, dev, K, 0.0, p_long=P_LONG)
    SNAP, Y, FR = [], [], []
    for fam in FAMS:
        toks = make_family_hist(fam, seed * 809 + fam * 43 + 21, T_HIST, per_fam, dev)
        rates, snaps, _ = run_spont(
            seed,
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
            field_radius=2,
            g_field=1.0,
            g_local=2.0,
            amp_gate=amp,
        )
        SNAP.append(snaps.cpu())
        FR.append(float(rates.mean()))
        Y.append(torch.full((rates.shape[0],), fam))
    return torch.cat(SNAP), torch.cat(Y), sum(FR) / len(FR)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--amps", default="0,0.5,1,2,3,4,6,8")
    ap.add_argument("--per-fam", type=int, default=32)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    res: dict = {"cells": {}}
    for amp in [float(x) for x in args.amps.split(",")]:
        rows = []
        for sd in range(args.seeds):
            snaps, Y, firing = collect(sd, amp, args.per_fam, dev)
            blocks = block_states(snaps)
            ep, hs = occupancy_entropy(blocks)
            perm = torch.randperm(Y.shape[0], generator=torch.Generator().manual_seed(51 + sd))
            cut = int(Y.shape[0] * 0.75)
            per_block = [spatial_bins(b.contiguous()) for b in blocks]
            stacked = torch.cat(per_block, 1)  # 8 块 × 64 桶 = 512 维
            rows.append(
                {
                    "seed": sd,
                    "ep": ep,
                    "h0": hs[0],
                    "h_last": hs[-1],
                    "firing": firing,
                    "mlp": mlp_probe(stacked[perm], Y[perm], cut, len(FAMS))[0],
                    "mlp_first": mlp_probe(per_block[0][perm], Y[perm], cut, len(FAMS))[0],
                    "floor": majority_baseline(Y[perm][:cut], Y[perm][cut:], len(FAMS)),
                }
            )
            print(
                f"  amp={amp:g} seed {sd}: 熵生产 {ep:+.4f} H0 {hs[0]:.3f} H末 {hs[-1]:.3f} "
                f"MLP {rows[-1]['mlp']:.3f} 发放 {firing:.4f}",
                flush=True,
            )
        m = lambda k, _r=rows: sum(x[k] for x in _r) / len(_r)  # noqa: E731
        v = {k: m(k) for k in rows[0]}
        v["rows"] = rows
        v["amp"] = amp
        res["cells"][f"amp={amp:g}"] = v
        print(
            f"  => amp={amp:g}: 熵生产 {v['ep']:+.4f} 个体性 {v['mlp']:.3f}"
            f"（首块 {v['mlp_first']:.3f}，底板 {v['floor']:.3f}）发放 {v['firing']:.4f}",
            flush=True,
        )
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1, default=float),
            encoding="utf-8",
            newline=chr(10),
        )

    print("")
    print("判：")
    c = res["cells"]
    inwin = [k for k, v in c.items() if FIRING_WINDOW[0] <= v["firing"] <= FIRING_WINDOW[1]]
    print(
        f"  MS-0 至少 3 档发放在窗：{len(inwin)} 档 {inwin} => {'过' if len(inwin) >= 3 else '不过 => 作废'}"
    )
    if len(inwin) < 3:
        return 0
    eps = [(c[k]["amp"], c[k]["ep"]) for k in inwin]
    print("  熵生产曲线：" + "  ".join(f"{a:g}:{e:+.3f}" for a, e in eps))
    peak = max(range(len(eps)), key=lambda i: eps[i][1])
    mid = 0 < peak < len(eps) - 1
    print(
        f"  MS-1 非单调（峰在中间）：峰位 {eps[peak][0]:g} => "
        f"{'过：存在中间平台' if mid else '不过：单调 ⇒ 只有冻结与热寂两端'}"
    )
    mls = [(c[k]["amp"], c[k]["mlp"]) for k in inwin]
    peakm = max(range(len(mls)), key=lambda i: mls[i][1])
    print(
        "  个体性曲线："
        + "  ".join(f"{a:g}:{m:.3f}" for a, m in mls)
        + f"  峰位 {mls[peakm][0]:g} => MS-2 "
        + ("过（峰在中间）" if 0 < peakm < len(mls) - 1 else "不过（单调）")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
