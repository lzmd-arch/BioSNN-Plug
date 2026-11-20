"""T5：**共振曲线**——她的频带在哪里？

用户 2026-11-20：「注意到：频率」，并补了《鸣潮》（以共鸣/残响为世界观）。
如果她的身份是一条谱，那么"读她"就是一次**共振测量**：用一个已知频率的输入推她，
看她在哪个频段回应、回应多大。

**方法**：输入 phase 喂一个**方波**——token 每 `p/2` 步在 0/1 之间切换（基频 `f = 1/p`）。
对照（v2，2026-11-20 修）：**同跳变数的抖动方波**——同样的符号计数**且同样的跳变数**。
原来的随机顺序对照跳变数多两个数量级，"gain"里混着频谱集中度（实测 14.2× → 2.49×）。
读数：输入期最后 512 步的群体发放率，FFT 在 `f` 上的幅度比。

**判据（跑之前写死）**：
  R-1 存在某个 `p` 使 `gain = amp_driven / amp_jitter ≥ 3` ⇒ **她有共振带**，记录中心频率；
  R-2 所有 `p` 的 `gain < 1.5` ⇒ **她对世界的频率是聋的**——F-3 在此之前不可测。
"""

from __future__ import annotations

import math
import sys

import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from scripts.m6_pools import build_pools, run_spont

PERIODS = (256, 128, 64, 32, 16, 8, 4)  # 步；f = 1/p
T_HIST = 1024
REC = 512


def seq_for(period: int, n: int) -> list[int]:
    half = max(1, period // 2)
    return [(i // half) % 2 for i in range(n)]


def seq_jitter(period: int, n: int, seed: int = 5) -> list[int]:
    """**同跳变数的抖动方波**：跳变时刻在 ±p/4 内随机挪动，顺序不变。"""
    g = torch.Generator().manual_seed(seed)
    step = max(1, period // 2)
    sw = list(range(step, n, step))
    off = (torch.rand(len(sw), generator=g) * 2 - 1) * (period / 4)
    sw = [int(min(n - 1, max(0, s + o))) for s, o in zip(sw, off.tolist(), strict=False)]
    out, cur, i = [], 0, 0
    for tt in range(n):
        while i < len(sw) and tt >= sw[i]:
            cur = 1 - cur
            i += 1
        out.append(cur)
    return out


def run(net, seq: list[int], seed: int, dev: str) -> torch.Tensor:
    hist = torch.tensor(seq, dtype=torch.long, device=dev).unsqueeze(0)
    out = run_spont(
        seed,
        math.exp(-1.0 / 20.0),
        seed,
        1.0,
        0.02,
        dev,
        hist_in=hist,
        t_hist=len(seq),
        t_spont=32,
        net=net,
        record_len=REC,
        record_phase="input",
    )
    z = out[1].float()  # (B, N, T)
    return z.mean(dim=1).squeeze(0)  # (T,) 群体发放率


def amp_at(x: torch.Tensor, period: int) -> float:
    x = x - x.mean()
    n = x.shape[0]
    spec = torch.fft.rfft(x).abs()
    k = max(1, round(n / period))
    return float(spec[k])


def main() -> int:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = build_pools(7, dev, 1, 0.0, p_long=0.0)
    print(f"{'period':>7} {'f(1/step)':>10} {'driven':>9} {'jitter':>9} {'gain':>7}")
    best = (0.0, None)
    for p in PERIODS:
        seq = seq_for(p, T_HIST)
        jit = seq_jitter(p, T_HIST)
        ad = sum(amp_at(run(net, seq, s, dev), p) for s in (1, 2)) / 2
        aj = sum(amp_at(run(net, jit, s, dev), p) for s in (1, 2)) / 2
        gain = ad / max(aj, 1e-9)
        if gain > best[0]:
            best = (gain, p)
        print(f"{p:>7} {1.0 / p:>10.4f} {ad:>9.2f} {aj:>9.2f} {gain:>7.2f}")
    if best[0] >= 3.0:
        print(f"R-1 成立：共振带在 period={best[1]}（f=1/{best[1]}），gain={best[0]:.2f}")
        return 0
    if best[0] < 1.5:
        print(f"R-2 成立：全频段聋（最高 gain={best[0]:.2f}）")
        return 2
    print(f"中间：最高 gain={best[0]:.2f} @ period={best[1]}（记『弱』，不算过）")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
