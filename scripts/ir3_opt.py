"""IR-3 的 10 轮优化（2026-11-25）：**预注册网格，不做事后调门槛**。

三条改动（来自 `sweep_results/ir3/README.md`）：

1. α 细扫到 0.08–0.12（效应带很窄）；
2. **只对相位落后的池施加**（`phase_select` 阈值，|δ_k| 小于它的池不动）；
3. 判据四条不变、n=6、门槛 **4/6**（`ceil(2n/3)`）。

**网格是跑之前写死的 10 个配置**；跑完只报"哪一格过/不过"，不改判据、不回头加格。
留出集（`HELD`）只用来验证唯一可能过的那一格；**留出不过就判负**。
"""

from __future__ import annotations

import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.ir3_probe import dim, pool_align, vec_strength
from scripts.m6_pools import N, build_pools, run_spont

torch.set_num_threads(1)

K = 4
SEARCH = (613, 619, 623, 631, 632, 639)
HELD = (662,)  # 标定集之外、同样满足"4 池发放都 ≥0.02"
#: **预注册网格**：10 个配置，跑之前写死
CONFIGS = (
    (0.08, 0.00),
    (0.10, 0.00),
    (0.12, 0.00),
    (0.08, 0.10),
    (0.10, 0.10),
    (0.12, 0.10),
    (0.10, 0.20),
    (0.12, 0.20),
    (0.08, 0.20),
    (0.10, 0.40),
)
NEED = math.ceil(len(SEARCH) * 2 / 3)  # 4/6
OUT = pathlib.Path(__file__).resolve().parents[1] / "sweep_results" / "ir3" / "opt.json"
HIST = torch.zeros((1, 8), dtype=torch.long)


def measure(seed: int, alpha: float, select: float, base: dict | None) -> dict:
    net = build_pools(seed, "cpu", K, 0.0)
    pid = net[3]
    g = torch.Generator().manual_seed(int(seed) + 60601)
    omega = torch.randn(N, generator=g) * 0.02
    kw = {"omega": omega, "inverse_phase": 0 if alpha == 0.0 else 5, "phase_gain": alpha}
    if select:
        kw["phase_select"] = select
    rates, snaps, _ = run_spont(
        seed,
        0.5,
        0,
        1.0,
        0.0,
        "cpu",
        K,
        t_hist=32,
        t_spont=512,
        record_len=256,
        hist_in=HIST,
        net=net,
        **kw,
    )
    per = [float(snaps[0][pid == j].float().mean()) for j in range(K)]
    r = {
        "align": pool_align(snaps, pid, K),
        "R": vec_strength(snaps),
        "firing": float(rates.mean()),
        "D": dim(snaps),
        "min_pool": min(per),
    }
    if base is not None:
        r["align_ratio"] = r["align"] / max(base["align"], 1e-9)
        r["R_ratio"] = r["R"] / max(base["R"], 1e-9)
        r["fire_ratio"] = r["firing"] / max(base["firing"], 1e-9)
        r["dD"] = r["D"] - base["D"]
        r["pass"] = bool(
            r["align_ratio"] >= 1.2
            and r["R_ratio"] >= 0.95
            and abs(r["fire_ratio"] - 1.0) <= 0.10
            and abs(r["dD"]) <= 0.2
        )
    return r


def main() -> int:
    base = {s: measure(s, 0.0, 0.0, None) for s in SEARCH}
    for s, b in base.items():
        if b["min_pool"] < 0.02:
            print(f"⚠ 基线种子 {s} 某池发放 {b['min_pool']:.4f} < 0.02，工作点不合格")
    rows = []
    print("轮  α     θ    通过/6  对齐比中位  R比中位  发放比范围")
    for i, (a, th) in enumerate(CONFIGS, 1):
        res = {s: measure(s, a, th, base[s]) for s in SEARCH}
        ok = sum(1 for r in res.values() if r["pass"])
        al = sorted(r["align_ratio"] for r in res.values())
        rr = sorted(r["R_ratio"] for r in res.values())
        fr = [r["fire_ratio"] for r in res.values()]
        print(
            f"{i:2d}  {a:.2f}  {th:.2f}   {ok}/6    {al[len(al) // 2]:.2f}      "
            f"{rr[len(rr) // 2]:.2f}     {min(fr):.2f}–{max(fr):.2f}"
        )
        rows.append({"alpha": a, "select": th, "pass": ok, "per_seed": res})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps({"need": NEED, "configs": rows}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    best = max(rows, key=lambda r: r["pass"])
    print(
        f"\n门槛 {NEED}/6；最好的一格：α={best['alpha']:.2f} θ={best['select']:.2f} → {best['pass']}/6"
    )
    if best["pass"] < NEED:
        print("判决：**不过**（10 格全部低于门槛）⇒ 照登负结果，不改判据。")
        return 0
    # 留出集验证
    hbase = {s: measure(s, 0.0, 0.0, None) for s in HELD}
    hres = {s: measure(s, best["alpha"], best["select"], hbase[s]) for s in HELD}
    hok = sum(1 for r in hres.values() if r["pass"])
    print(f"留出集（{len(HELD)} 个种子）：{hok}/{len(HELD)} 通过")
    hit = hok >= math.ceil(len(HELD) * 2 / 3)
    print("判决：", "**支持**（训练集与留出集都过）" if hit else "**不过**（留出集未过）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
