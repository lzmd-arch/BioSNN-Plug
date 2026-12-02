# ruff: noqa: N812, C408
"""步进内核的**主基准**：一次内核启动的 µs/步。

## 主基准的配置（写死在这里，别在别处另立一套）

- **`cplx = 1`**（`omega` 非空）：她的个体天生带 σ_ω，真实路径就是复值引擎。
  2026-11-30 之前主基准一直是 `cplx = 0`，两者差 0.6 µs（约 10%）——
  拿 `cplx = 0` 的数去判断"还剩多少可拿"会偏。
- b = 8（`PER_FAM`，一块一行、集群同步），n = 1024，3024 步自发 + 32 步输入。
- 其余取 `life_run` 的实际工作点（见 `CFG`）。

## 为什么要"逐轮配对"

这颗卡的空闲时钟在 2610–3090 MHz 之间游走，跨秒比较会把 ±0.15 µs 的漂移当成信号。
这里的做法是：**每一轮先量基线、再量变体，用同一轮内的差当样本**，最后报中位数。
噪声地板用"两个一模一样的 cubin"自比来标定（`--ab` 指自己即可）。

## 用法

    python research/sel/gpu/bench_step.py                  # 只量当前内核
    python research/sel/gpu/bench_step.py --ab old.cu      # 与另一份 .cu 交替 A/B
    python research/sel/gpu/bench_step.py --rounds 15
"""

from __future__ import annotations

import argparse
import ctypes
import pathlib
import statistics
import sys

_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import scripts.hybrid_engine as HE  # noqa: E402
import scripts.m6_pools as M  # noqa: E402
from scripts import gpu_step  # noqa: E402

SEED = 613
HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE / "life_step.cu"


def make_cfg(n: int) -> dict:
    """`life_run` 的工作点。**`omega` 必须在**：主基准是复值引擎。"""
    n_slow = round(0.15 * n)
    cfg = dict(
        scale=0.12, gf=0.2, g_local=0.1, theta=0.5, reset=0.5, r=3.0, rho=1.0, decay=0.9,
        tgain=0.3, fat_rho=0.9, pown=0.3, pfat=0.3, pcross=0.1, f_target=0.08,
        ref_mode=0, t_spont=3024, seed=SEED, p_pace=0.02, i_pace=0.5,
        hetero_tau=0.0016, field_scope="all", eta_gain=2.0, conv_radius=3,
        conv_gain=-0.307, basin_depth=0.08, basins=2.0, glia_gain=0.2,
        glia_target=0.06, glia_mode=3, slow_frac=0.15, slow_tau=120.0,
        slow_bias=0.02, noise_sigma=0.01, pool_tau_kappa=0.36,
        pool_tau_target=0.08, _k=4, law={},
    )  # fmt: skip
    cfg["leak"] = HE.make_leak(SEED, n, cfg["hetero_tau"], n_slow, cfg["slow_tau"])
    cfg["near_idx"] = np.ascontiguousarray(HE.make_near_idx(6, 32, 0.25), np.uint32)
    cfg["omega"] = np.asarray(
        (torch.randn(n, generator=torch.Generator().manual_seed(SEED + 60601)) * 0.15).numpy(),
        np.float32,
    )
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ab", type=pathlib.Path, help="另一份 .cu；与它交替 A/B")
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--b", type=int, default=8)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("没有 CUDA")

    net = M.build_pools(SEED, "cpu", 4)
    n = int(net[3].numel())
    cfg = make_cfg(n)
    hist = torch.randint(
        0, net[0].shape[0], (args.b, 32), generator=torch.Generator().manual_seed(7)
    )
    steps = 32 + 3024

    mods = {"当前": SRC}
    if args.ab is not None:
        mods["对照"] = args.ab
    handles = {}
    for name, src in mods.items():
        gpu_step._CU_SRC = src
        gpu_step._FN.clear()
        handles[name] = gpu_step._load()

    gpu_step._CU_SRC = SRC
    gpu_step._FN.clear()
    gpu_step.run_epoch(net, hist, dict(cfg))  # 建会话
    torch.cuda.synchronize()
    # **会话是按键存的**（2026-11-30 起）：基准只建一个，取那一个即可。
    # 原来写死 `_SESS["s"]`，那次改成按 `_session_key` 分桶之后这里就 KeyError 了。
    sess = next(iter(gpu_step._SESS.values()))
    st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    def once(which: str) -> float:
        cu, fn = handles[which]
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        gpu_step._launch(cu, fn, args.b, n, st, sess["arr"])
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) * 1e3 / steps

    base, other = [], []
    for _ in range(args.rounds):
        base.append(min(once("当前") for _ in range(2)))
        if args.ab is not None:
            other.append(min(once("对照") for _ in range(2)))
    print(f"cplx=1  b={args.b}  n={n}  steps={steps}")
    print(f"当前内核  中位 {statistics.median(base):.3f}  最小 {min(base):.3f}  µs/步")
    if args.ab is not None:
        d = sorted(x - y for x, y in zip(base, other, strict=True))
        print(
            f"对照      中位 {statistics.median(other):.3f}  最小 {min(other):.3f}\n"
            f"当前−对照 中位 {statistics.median(d):+.3f}  最小 {d[0]:+.3f}  最大 {d[-1]:+.3f}"
        )


if __name__ == "__main__":
    main()
