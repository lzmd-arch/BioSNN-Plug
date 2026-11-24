"""语言层内核的判据脚本（plan-rust-language-v1.md 的 L-1 / L-2）。

用法：`python scripts/lang_bench.py [--v 31999] [--d 15624] [--rows-chunk 2000]`

- L-1：同一份 int8 权重，Rust 内核与 torch（逐块反量化）的 top-1 一致率；
- L-2：同形状下 Rust int8 与 torch f32 的单 token 耗时比。
"""

from __future__ import annotations

import argparse
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "rust" / "lang_kernel" / "target" / "release" / "lang_kernel.exe"
if not BIN.exists():
    BIN = ROOT / "rust" / "lang_kernel" / "target" / "release" / "lang_kernel"


def rust_scores(w: np.ndarray, scale: np.ndarray, bias: np.ndarray, r: np.ndarray) -> np.ndarray:
    v, d = w.shape
    setup = b"\x01" + struct.pack("<II", v, d) + w.tobytes() + scale.tobytes() + bias.tobytes()
    proc = subprocess.Popen([str(BIN), "--stdio"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        proc.stdin.write(struct.pack("<I", len(setup)) + setup)
        proc.stdin.flush()
        proc.stdout.read(4)  # v
        tick = b"\x02" + r.astype(np.float32).tobytes()
        proc.stdin.write(struct.pack("<I", len(tick)) + tick)
        proc.stdin.flush()
        n = struct.unpack("<I", proc.stdout.read(4))[0]
        return np.frombuffer(proc.stdout.read(n), np.float32).copy()
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)


def torch_scores(w, scale, bias, r, chunk=2000):
    import torch

    rt = torch.from_numpy(r)
    out = []
    for s in range(0, w.shape[0], chunk):
        wq = torch.from_numpy(w[s : s + chunk].astype(np.float32)) * torch.from_numpy(
            scale[s : s + chunk]
        ).unsqueeze(1)
        out.append(wq @ rt + torch.from_numpy(bias[s : s + chunk]))
    return torch.cat(out).numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v", type=int, default=31999)
    ap.add_argument("--d", type=int, default=15624)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    v, d = a.v, a.d
    print(f"形状 V={v} D={d}（权重 {v * d / 1e9:.3f} G 参数，int8 {v * d / 1e6:.0f} MB）")
    w = rng.integers(-127, 128, size=(v, d), dtype=np.int8)
    scale = (rng.random(v).astype(np.float32) * 0.01 + 1e-4).astype(np.float32)
    bias = rng.normal(0, 0.1, v).astype(np.float32)
    r = rng.normal(0, 1, d).astype(np.float32)

    t0 = time.perf_counter()
    s_rust = rust_scores(w, scale, bias, r)
    t_rust = time.perf_counter() - t0
    # **公平对照**：torch 侧用**已经反量化好的 f32 权重**（真实 mouth 就是这样常驻显存/内存的），
    # 只计时那次 matvec，不含反量化。
    import torch

    wf = torch.from_numpy(w.astype(np.float32)) * torch.from_numpy(scale).unsqueeze(1)
    bw = torch.from_numpy(bias)
    rt = torch.from_numpy(r)
    with torch.no_grad():
        _ = wf @ rt  # 预热
        t0 = time.perf_counter()
        s_torch = (wf @ rt + bw).numpy()
        t_torch = time.perf_counter() - t0

    top1 = int(np.argmax(s_rust)) == int(np.argmax(s_torch))
    k = 5
    a5 = set(np.argsort(-s_rust)[:k].tolist()) == set(np.argsort(-s_torch)[:k].tolist())
    print(
        f"L-1 top-1 一致 {top1} | top-5 一致 {a5} | max|Δ|={float(np.abs(s_rust - s_torch).max()):.3e}"
    )
    print(
        f"L-2 Rust {t_rust * 1000:.1f} ms | torch {t_torch * 1000:.1f} ms | {t_torch / t_rust:.2f}×"
    )
    return 0 if (top1 and a5) else 1


if __name__ == "__main__":
    raise SystemExit(main())
