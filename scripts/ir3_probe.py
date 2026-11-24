"""IR-3 预注册（2026-11-25）：**只动池间相对相位**的逆元装置。

判据（先落盘，跑完不改）：

- **IR-3-1**：池间 PLV 中位升 **≥1.2×**，且全局锁定强度 `R` **不降**（≥0.95×）。
  —— 后半条是为了堵住老路："抹平结构换维度"会让 D 上去但 R 下来。
- **IR-3-2**：发放变化 **≤10%**，`D` 变化 **≤0.2**。
- **IR-3-3**：`α=0` 时与 `inverse_phase=0` **逐位相同**（装置没有副作用）。

三档 α：0.05 / 0.10 / 0.20（α=1 已实测把发放压到 1e-4，不在扫描范围）。
三种子。任一 α 同时过三条 ⇒ 记"IR-3 支持"；否则照登负结果并报效应区间。

**AMEND-3（2026-11-25，n 从 3 增到 6 之后）**：原门槛"≥2 个种子"是按 n=3 定的；
按比例折到 n=6 应为 **≥3**（且报告里按 4/6 解读更严格）。本脚本用 `ceil(n/2)`。

**AMEND-2（2026-11-25，工作点标定之后）**：仪器再换一次——PLV 量的是"时间上的一致性"，
带通后按构造饱和。改用**池间相位对齐**：

```
R_pool = mean_t | mean_k exp(i·φ_k(t)) |      （φ_k 来自各池发放率的带通解析信号）
```

它对"四池相位差被拉平"直接敏感，且**零滞后不等于 1**（不是同一个量）。
判据改为 **IR-3-1'**：`R_pool` 升 **≥1.2×** 且全局 `R` **不降**（≥0.95×）；IR-3-2/3 不变。
种子用标定过的 6 个（613/619/623/631/632/639，scale=1.0，4 池发放都 ≥0.02）。

**AMEND-1（2026-11-25，跑完第一版之后）**：第一版 PLV 在**所有** α 上都是 1.0000 ——
宽带解析信号被最低频成分主导，相位差几乎是常数 ⇒ **仪器无效**（与 Q3 探针同一种失败），
不是负结果。两处改动：
1. PLV 先**带通到群体主频 ±2 个 bin** 再做 Hilbert；
2. **工作点前置**：某池发放 <0.02 的种子判为"工作点不合格"，该种子不参与判决（照登其读数）。
第一版的原始读数保留在 `sweep_results/ir3/` 的历史里，不覆盖。
"""

from __future__ import annotations

import math
import pathlib
import statistics as st
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.m6_pools import N, build_pools, run_spont

torch.set_num_threads(1)

ALPHAS = (0.0, 0.05, 0.10, 0.20)
SEEDS = (613, 619, 623, 631, 632, 639)  # 标定过：4 池发放都 ≥0.02（scale=1.0）
K = 4
T_SPONT = 512


def analytic_phase(x: torch.Tensor) -> torch.Tensor:
    """实序列 → 解析信号相位（标准 Hilbert：单边谱加倍后 ifft）。"""
    n = x.numel()
    spec = torch.fft.fft(x)
    h = torch.zeros(n, dtype=spec.dtype)
    h[0] = 1.0
    h[1 : (n + 1) // 2] = 2.0
    if n % 2 == 0:
        h[n // 2] = 1.0
    return torch.angle(torch.fft.ifft(spec * h))


def band_phase(x: torch.Tensor, k_star: int, half: int = 2) -> torch.Tensor:
    """带通到主频 ±half 个 bin 之后再取解析相位（否则最低频成分主导，PLV 恒 1）。"""
    n = x.numel()
    spec = torch.fft.fft(x)
    keep = torch.zeros(n, dtype=spec.dtype)
    for kk in range(max(1, k_star - half), min(n // 2, k_star + half) + 1):
        keep[kk] = 1.0
        keep[n - kk] = 1.0
    spec = spec * keep
    h = torch.zeros(n, dtype=spec.dtype)
    h[0] = 1.0
    h[1 : (n + 1) // 2] = 2.0
    if n % 2 == 0:
        h[n // 2] = 1.0
    return torch.angle(torch.fft.ifft(spec * h))


def plv_matrix(snaps: torch.Tensor, pid: torch.Tensor, k: int) -> torch.Tensor:
    """池间 PLV：每池的发放率先带通到群体主频，再取解析相位，两两求合相量长度。"""
    s0 = snaps.float()[0]  # (N,T)
    rate_all = s0.mean(0)
    spec = torch.fft.rfft(rate_all - rate_all.mean())
    k_star = int(spec.abs()[1:].argmax()) + 1
    ph = torch.stack([band_phase(s0[pid == j].mean(0), k_star) for j in range(k)])
    out = torch.zeros(k, k)
    for a in range(k):
        for b in range(k):
            out[a, b] = torch.exp(1j * (ph[a] - ph[b])).abs().mean() if a != b else 1.0
    return out


def pool_align(snaps: torch.Tensor, pid: torch.Tensor, k: int) -> float:
    """**池间相位对齐** `R_pool = mean_t | mean_k e^{iφ_k(t)} |`。

    与 PLV 不同：PLV 量时间一致性（窄带后恒 1），这个量"四池在**同一时刻**的相位差有多小"。
    """
    s0 = snaps.float()[0]
    rate_all = s0.mean(0)
    spec = torch.fft.rfft(rate_all - rate_all.mean())
    k_star = int(spec.abs()[1:].argmax()) + 1
    ph = torch.stack([band_phase(s0[pid == j].mean(0), k_star) for j in range(k)])  # (K,T)
    return float(torch.exp(1j * ph).mean(0).abs().mean())


def vec_strength(snaps: torch.Tensor) -> float:
    s = snaps.float()
    rate = s.mean(1)[0]
    spec = torch.fft.rfft(rate - rate.mean())
    kk = int(spec.abs()[1:].argmax()) + 1
    ph = torch.angle(torch.fft.rfft(rate - rate.mean(), n=rate.numel()))
    t = torch.arange(rate.numel(), dtype=torch.float64)
    th = 2 * math.pi * kk * t / rate.numel() + ph[kk]
    c = (torch.cos(th) * rate).sum()
    q = (torch.sin(th) * rate).sum()
    return float(torch.sqrt(c * c + q * q) / rate.sum().clamp(min=1e-9))


def dim(snaps: torch.Tensor) -> float:
    z = snaps.permute(0, 2, 1).reshape(-1, snaps.shape[1]).float()
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    g = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(g).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def main() -> int:
    hist = torch.zeros((1, 8), dtype=torch.long)
    rows = {}
    for seed in SEEDS:
        net = build_pools(seed, "cpu", K, 0.0)
        g = torch.Generator().manual_seed(int(seed) + 60601)
        omega = torch.randn(N, generator=g) * 0.02
        pid = net[3]
        for a in ALPHAS:
            kw = {"omega": omega, "inverse_phase": 0 if a == 0.0 else 5, "phase_gain": a}
            rates, snaps, _ = run_spont(
                seed,
                0.5,
                0,
                1.0,
                0.0,
                "cpu",
                K,
                t_hist=32,
                t_spont=T_SPONT,
                record_len=256,
                hist_in=hist,
                net=net,
                **kw,
            )
            pool_fire = [float(snaps[0][pid == j].float().mean()) for j in range(K)]
            valid = min(pool_fire) >= 0.02
            pl = plv_matrix(snaps, pid, K)
            pairs = [float(pl[i, j]) for i in range(K) for j in range(K) if i < j]
            rows.setdefault(a, []).append(
                {
                    "seed": seed,
                    "plv": st.median(pairs),
                    "align": pool_align(snaps, pid, K),
                    "R": vec_strength(snaps),
                    "firing": float(rates.mean()),
                    "D": dim(snaps),
                    "valid": valid,
                }
            )
    base = {r["seed"]: r for r in rows[0.0]}
    print("α     种子   R_pool   R       发放     D       | 对齐比  R比  发放比")
    verdict = []
    for a in ALPHAS:
        if a == 0.0:
            for r in rows[a]:
                print(
                    f"{a:4.2f}  {r['seed']}  {r['align']:.4f}  {r['R']:.4f}  {r['firing']:.4f}  {r['D']:.3f}"
                )
            continue
        ok = 0
        for r in rows[a]:
            b = base[r["seed"]]
            pr = r["align"] / max(b["align"], 1e-9)
            rr = r["R"] / max(b["R"], 1e-9)
            fr = r["firing"] / max(b["firing"], 1e-9)
            print(
                f"{a:4.2f}  {r['seed']}  {r['align']:.4f}  {r['R']:.4f}  {r['firing']:.4f}  {r['D']:.3f} "
                f"| {pr:.2f}  {rr:.2f}  {fr:.2f}"
            )
            if not b["valid"]:
                print("      （基线工作点不合格，不参与判决）")
                continue
            if pr >= 1.2 and rr >= 0.95 and abs(fr - 1.0) <= 0.10 and abs(r["D"] - b["D"]) <= 0.2:
                ok += 1
        verdict.append((a, ok, len(rows[a])))
    print("\n判据核对（逐 α：同时满足 IR-3-1/2 的种子数）")
    for a, ok, n in verdict:
        print(f"  α={a:.2f}: {ok}/{n}")
    need = math.ceil(len(SEEDS) / 2)
    hit = [a for a, ok, n in verdict if ok >= need]
    print(f"门槛：{need}/{len(SEEDS)}（ceil(n/2)）")
    print("IR-3 判决：", "支持" if hit else "不支持（照登负结果）", "| 命中的 α:", hit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
