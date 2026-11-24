"""IR-3 第三轮优化（2026-11-25）：**只动虚部**，保住驱动。

**AMEND-5（跑之前写死）**：前两轮 20 格全不过，机制是
`Re(inp·e^{-iδ}) = |inp|·cos(ψ−δ)`——旋转削驱动。这一轮把旋转**只施加到虚部**：
实部原样 ⇒ 驱动精确保持 ⇒ 池不会因为装置而失活。

判据与前两轮**完全一致**（五条：align≥1.2、R≥0.95、|fire−1|≤0.10、|ΔD|≤0.2、min_pool≥0.02），
门槛仍 4/6，网格 10 格写死。

**AMEND-4（跑之前写死）**：

1. 新增 `phase_clip`：把每池的旋转角夹到 δ_max。理由（来自第一轮的直接观察）：
   装置把 `−α(φ_k − φ̄)` 施加到输入上，δ=π 时输入被**整翻转** ⇒ 该池失去驱动 ⇒ 静默。
   第一轮的逐种子表里，4/6 个种子至少有一个池发放 <0.02。
2. 判据补上 **`min_pool ≥ 0.02`**（每池都活着）。这不是为了让结果好看，而是第一轮暴露出
   "平均发放比看不见单池静默"；补上后更严。
3. 网格 10 格写死；门槛仍 4/6；**不接受事后加格**。

判据（五条）：
- `align_ratio ≥ 1.2`；`R_ratio ≥ 0.95`；`|fire_ratio − 1| ≤ 0.10`；`|ΔD| ≤ 0.2`；`min_pool ≥ 0.02`。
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
#: **预注册网格**：α × δ_max，10 格
CONFIGS = (
    (0.10, 0.00),
    (0.20, 0.00),
    (0.40, 0.00),
    (0.80, 0.00),
    (0.10, 0.20),
    (0.20, 0.20),
    (0.40, 0.20),
    (0.20, 0.40),
    (0.40, 0.40),
    (0.80, 0.40),
)
NEED = math.ceil(len(SEARCH) * 2 / 3)  # 4/6
OUT = pathlib.Path(__file__).resolve().parents[1] / "sweep_results" / "ir3" / "opt3.json"
HIST = torch.zeros((1, 8), dtype=torch.long)


def measure(seed: int, alpha: float, clip: float, base: dict | None) -> dict:
    net = build_pools(seed, "cpu", K, 0.0)
    pid = net[3]
    g = torch.Generator().manual_seed(int(seed) + 60601)
    omega = torch.randn(N, generator=g) * 0.02
    kw = {"omega": omega, "inverse_phase": 0 if alpha == 0.0 else 5, "phase_gain": alpha}
    kw["phase_axis"] = 1  # 只动虚部
    if clip:
        kw["phase_clip"] = clip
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
            and r["min_pool"] >= 0.02
        )
    return r


def main() -> int:
    base = {s: measure(s, 0.0, 0.0, None) for s in SEARCH}
    rows = []
    print("轮  α     δmax(仅虚部) 通过/6  对齐比中位  R比中位  发放比范围  最小池中位")
    for i, (a, cl) in enumerate(CONFIGS, 1):
        res = {s: measure(s, a, cl, base[s]) for s in SEARCH}
        ok = sum(1 for r in res.values() if r["pass"])
        al = sorted(r["align_ratio"] for r in res.values())
        rr = sorted(r["R_ratio"] for r in res.values())
        fr = [r["fire_ratio"] for r in res.values()]
        mp = sorted(r["min_pool"] for r in res.values())
        print(
            f"{i:2d}  {a:.2f}  {cl:.2f}   {ok}/6    {al[len(al) // 2]:.2f}      "
            f"{rr[len(rr) // 2]:.2f}     {min(fr):.2f}–{max(fr):.2f}   {mp[len(mp) // 2]:.4f}"
        )
        rows.append({"alpha": a, "clip": cl, "pass": ok, "per_seed": res})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps({"need": NEED, "criteria": 5, "configs": rows}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    best = max(rows, key=lambda r: r["pass"])
    print(
        f"\n门槛 {NEED}/6；最好的一格：α={best['alpha']:.2f} δmax={best['clip']:.2f} "
        f"→ {best['pass']}/6"
    )
    print("判决：", "**过**" if best["pass"] >= NEED else "**不过**（照登负结果）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
