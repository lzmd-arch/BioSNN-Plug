"""Z-6：**抗原剂量–反应**——底噪是防塌、还是只是温度？

假说 H-20-1：压到零涨落的系统会塌；底噪是防塌与逃逸的必要条件。
判据（写死）：
  Z-6a **倒 U**：存在中间剂量 σ*，使 `D` 与多峰维**同时高于** σ=0 与最高剂量 ⇒ 抗原成立；
  Z-6b 单调 ⇒ 那不是抗原，是"温度旋钮"，按温度记账；
  Z-6c 全不如 σ=0 ⇒ 我们的工作点已经高于她的最优点，该降温。

剂量以**她自己的 `v_std`** 为单位（Z-5：零点不可借）。
"""

from __future__ import annotations

import math
import sys

import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from scripts.life_run import cloud_bc, spectral  # noqa: E402  同一把尺子
from scripts.m6_pools import build_pools, run_spont  # noqa: E402

FRACS = (0.0, 0.01, 0.03, 0.10, 0.30)
T_HIST, T_SPONT = 512, 256


def measure(net, seed: int, dev: str, sigma: float) -> dict:
    hist = torch.zeros((1, T_HIST), dtype=torch.long, device=dev)
    out = run_spont(
        seed,
        math.exp(-1.0 / 20.0),
        seed,
        1.0,
        0.02,
        dev,
        hist_in=hist,
        t_hist=T_HIST,
        t_spont=T_SPONT,
        net=net,
        record_len=T_SPONT,
        record_phase="spont",
        noise_sigma=sigma,
    )
    snaps = out[1].float()
    x = snaps[0].T  # (T, N)
    p = x / x.norm(dim=1, keepdim=True).clamp(min=1e-24)
    g = p @ p.T / p.shape[0]
    sv = torch.linalg.svdvals(g).clamp(min=0)
    d = float(sv.sum() ** 2 / max(float((sv**2).sum()), 1e-24))
    multi, _bc = cloud_bc(snaps)
    sp = spectral(snaps)
    return {
        "D": d,
        "multi": multi,
        "f_peak": sp["f_peak"],
        "spec_ent": sp["spec_ent"],
        "v_std": float(snaps.std()),
    }


def main() -> int:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = build_pools(7, dev, 1, 0.0, p_long=0.0)
    base = [measure(net, s, dev, 0.0) for s in (1, 2)]
    vstd = sum(b["v_std"] for b in base) / len(base)
    print(f"基线 v_std = {vstd:.5f}")
    print(
        f"{'σ/v_std':>8} {'σ':>9} {'D':>7} {'multi':>6} {'f_peak':>7} {'spec_ent':>9} {'v_std':>8}"
    )
    table = []
    for f in FRACS:
        rows = [measure(net, s, dev, f * vstd) for s in (1, 2)]
        d = sum(r["D"] for r in rows) / 2
        m = sum(r["multi"] for r in rows) / 2
        fp = sum(r["f_peak"] for r in rows) / 2
        se = sum(r["spec_ent"] for r in rows) / 2
        vs = sum(r["v_std"] for r in rows) / 2
        table.append((f, d, m, fp, se, vs))
        print(f"{f:>8.2f} {f * vstd:>9.5f} {d:>7.2f} {m:>6.1f} {fp:>7.3f} {se:>9.3f} {vs:>8.4f}")
    d0, m0 = table[0][1], table[0][2]
    dm, mm = table[-1][1], table[-1][2]
    inner = [r for r in table[1:-1] if r[1] > d0 and r[2] > m0 and r[1] > dm and r[2] > mm]
    if inner:
        best = max(inner, key=lambda r: r[1])
        print(f"Z-6a 成立：σ*/v_std = {best[0]:.2f}，D {best[1]:.2f} > 两端（{d0:.2f}/{dm:.2f}）")
        return 0
    ds = [r[1] for r in table]
    if ds == sorted(ds) or ds == sorted(ds, reverse=True):
        print("Z-6b：D 单调 ⇒ 温度旋钮，不是抗原")
        return 2
    print(f"Z-6c 或无峰：D = {['%.2f' % x for x in ds]}，不满足倒 U")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
