"""HYPR 式**并行资格痕迹**：把线性递推改成按块的扫描（2026-11-26）。

## 为什么

我们的 e-prop 每一步都做三条线性递推（`model.py` 的 `TokenEProp.step`）：

```
eps_rec_t = d · eps_rec_{t-1} + z_{t-1}
eps_in_t  = d · eps_in_{t-1}  + onehot(token_t)   (scatter_add)
eps_e_t   = pole · eps_e_{t-1} + onehot(token_t)
```

它们是**纯线性**的，却在一个 Python 循环里逐步做。HYPR（Baronig 等，arXiv 2506.14464）
的观察是：这类递推可以按块用前缀和一次算完整段序列 ⇒ 循环次数从 T 降到 T/C。

## 边界（**说清楚，不许夸大**）

动力学的 `v/z/refractory` 是非线性的（阈值 + 不应期），**不能**并行——
本模块只并行化**资格痕迹**，它依赖的 `z_{t-1}` 仍要顺序得到。
⇒ 端到端加速有上限；真正的用法是两遍式训练：第一遍顺序跑动力学并存 `z`，
第二遍在整段 `z` 上并行算痕迹与更新。本文件只提供第二遍的核与基准。

## 数值

块内用 `d^{-s}` 归一化后做 `cumsum`，块大小 C 取到 `d^{-(C-1)}` 仍远小于 float32 上限。
`eps_t = d^t · (eps_0 + Σ_{s≤t} x_s d^{-s})`——两种写法代数等价，误差只来自舍入。
"""

from __future__ import annotations

import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))


def trace_scan_seq(x: torch.Tensor, decay: float, eps0: torch.Tensor | None = None) -> torch.Tensor:
    """参考实现：逐步递推。`x` 形状 (T, ...)，返回同形状的全部 `eps_t`。"""
    T = x.shape[0]
    eps = torch.zeros_like(x[0]) if eps0 is None else eps0.clone()
    out = []
    for t in range(T):
        eps = decay * eps + x[t]
        out.append(eps)
    return torch.stack(out, 0)


def trace_scan_parallel(
    x: torch.Tensor, decay: float, eps0: torch.Tensor | None = None, chunk: int = 64
) -> torch.Tensor:
    """按块并行：每块内一次 cumsum，块间一次标量递推。结果与 `trace_scan_seq` 等价。"""
    T = x.shape[0]
    d = float(decay)
    if not (0.0 < d <= 1.0):
        raise ValueError("decay 必须在 (0, 1] 内")
    if d == 1.0:  # 无衰减：直接前缀和
        return torch.cumsum(x, dim=0) + (0.0 if eps0 is None else eps0)

    dev, dt = x.device, x.dtype
    eps = torch.zeros_like(x[0]) if eps0 is None else eps0.clone()
    out = torch.empty_like(x)
    # 块内最大放大倍数：d^{-(C-1)}；保证不逼近 float32 上限
    while chunk > 1 and d ** (-(chunk - 1)) > 1e6:
        chunk //= 2
    C = max(1, min(chunk, T))
    # 块内位置权重（对每个块相同）
    s = torch.arange(C, device=dev, dtype=dt)
    inv = torch.pow(torch.tensor(d, device=dev, dtype=dt), -s)  # d^{-s}
    fwd = torch.pow(torch.tensor(d, device=dev, dtype=dt), s)  # d^{s}
    for o in range(0, T, C):
        seg = x[o : o + C]
        n = seg.shape[0]
        cum = torch.cumsum(seg * inv[:n].view(n, *([1] * (x.dim() - 1))), dim=0)
        # eps_{o+k} = d^k (eps0_chunk + Σ_{s≤k} x_s d^{-s})
        # 递推是 eps_t = d·eps_{t-1} + x_t ⇒ 块首状态要多乘一次 d（这里曾漏过，误差 4.7%）
        blk = fwd[:n].view(n, *([1] * (x.dim() - 1))) * (cum + (d * eps).unsqueeze(0))
        out[o : o + n] = blk
        eps = out[o + n - 1]
    return out


def _check() -> int:
    torch.manual_seed(0)
    ok = True
    for decay in (0.95, 0.99, 0.995, 1.0):
        x = torch.rand(257, 4, 64) * 0.1
        a = trace_scan_seq(x, decay)
        b = trace_scan_parallel(x, decay, chunk=64)
        err = float((a - b).abs().max())
        rel = err / max(float(a.abs().max()), 1e-9)
        good = rel < 1e-4
        ok &= good
        print(f"  decay={decay:<6} 最大相对差 {rel:.2e} {'✅' if good else '❌'}")
    return 0 if ok else 1


def _bench(dev: str = "cuda") -> int:
    if dev == "cuda" and not torch.cuda.is_available():
        dev = "cpu"
    print(f"  设备 {dev}")
    for T, B, N in ((192, 32, 1024), (512, 32, 1024), (1024, 16, 4096)):
        x = (torch.rand(T, B, N, device=dev) < 0.02).to(torch.float32)
        decay = 0.95
        # 热身
        trace_scan_parallel(x[:64], decay, chunk=64)
        if dev == "cuda":
            torch.cuda.synchronize()
        import time

        def _time(fn, reps: int = 3) -> tuple[float, torch.Tensor]:
            best = float("inf")
            out = None
            for _ in range(reps):
                if dev == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = fn()
                if dev == "cuda":
                    torch.cuda.synchronize()
                best = min(best, time.perf_counter() - t0)
            return best, out

        t_seq, a = _time(lambda x=x, decay=decay: trace_scan_seq(x, decay))
        t_par, b = _time(lambda x=x, decay=decay: trace_scan_parallel(x, decay, chunk=64))
        t1 = t2 = 0.0
        t1, t2 = t_seq, t_par
        err = float((a - b).abs().max())
        print(
            f"  T={T:4d} B={B} N={N}: 顺序 {t1 * 1e3:8.2f} ms | 并行 {t2 * 1e3:8.2f} ms | "
            f"×{t1 / max(t2, 1e-9):5.1f} | 最大差 {err:.2e}"
        )
    return 0


if __name__ == "__main__":
    if "--bench" in sys.argv:
        raise SystemExit(_bench("cuda" if "cuda" in sys.argv else "cpu"))
    raise SystemExit(_check())
