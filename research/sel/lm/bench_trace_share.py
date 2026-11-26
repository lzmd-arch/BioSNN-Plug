"""资格痕迹占一步多少？——并行化能拿到的**端到端上限**（Amdahl）。

做法：同一个 `TokenEProp`，只切换 `skip_learning_traces`（那个开关会跳过 eps_rec/eps_in/eps_e），
量 50 步的中位耗时。差值就是痕迹更新的占比；并行扫描最多只能拿走这部分。

用法：python research/sel/lm/bench_trace_share.py [--dev cuda]
"""

from __future__ import annotations

import argparse
import pathlib
import statistics as st
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from research.sel.lm.model import LMTrace, TokenEProp  # noqa: E402


def bench(
    dev: str, n_vocab: int = 3001, n_rec: int = 1024, batch: int = 16, steps: int = 50
) -> None:
    m = TokenEProp(
        n_vocab,
        n_rec,
        readout_taus=(2.0, 8.0, 32.0, 128.0),
        trace_decay=0.95,
        device=dev,
    )
    g = torch.Generator(device=dev).manual_seed(0)
    toks = torch.randint(0, n_vocab, (steps, batch), generator=g, device=dev)
    tgts = torch.randint(0, n_vocab, (steps, batch), generator=g, device=dev)
    for flag in (False, True):
        m.skip_learning_traces = flag
        tr = m.new_trace(batch)
        for t in range(10):  # 热身
            m.step(toks[t], tgts[t], tr)
        if dev == "cuda":
            torch.cuda.synchronize()
        ts = []
        for t in range(steps):
            t0 = time.perf_counter()
            m.step(toks[t], tgts[t], tr)
            if dev == "cuda":
                torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        label = "跳过痕迹" if flag else "含痕迹"
        print(
            f"  {label}: 中位 {st.median(ts) * 1e3:6.2f} ms/步  (p10 {sorted(ts)[len(ts) // 10] * 1e3:.2f})"
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda")
    a = ap.parse_args()
    dev = a.dev if (a.dev != "cuda" or torch.cuda.is_available()) else "cpu"
    print(f"设备 {dev}；V=3001 N=1024 读出 4096（4 τ）")
    bench(dev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
