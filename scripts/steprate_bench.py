# ruff: noqa: N812, C408
"""**步频仪器**（MILESTONE 判据用）：量"每秒多少步"，不是"每纪元几秒"。

判据（`research/sel/hypothesis-ledger.md` 的 MHz 一节，写于 2026-11-28）：

- 目标：`steps/s ≥ 1e6`（N=1024、B=8、含 glia/conv/basin 分支）；
- 中间里程碑：CPU + 线程 + SIMD 到 `≥1e5`；
- **现状（2026-11-28，v17 并行之后）**：内核 **4.13 kHz**（B=8、16 线程、全机制），
  1 线程 2.16 kHz；py 路径 ~0.7 kHz。地板是 Rayon 在 Windows 上的**区域开销 ~18 µs**
  ⇒ 这条路的上限约 8–10 kHz，见台账「内核并行化落地」一节。

用法::

    python scripts/steprate_bench.py                    # 默认 py vs rust，B=8
    python scripts/steprate_bench.py --batch 1 8 32 --rust-only
    python scripts/steprate_bench.py --seg 512          # 拉长段长，量纯步进率

**段长**：生产路径是 `hybrid_engine.SEG = 4`（每 4 步一次往返），
所以默认读数里含大量往返开销；`--seg 512` 只用于量内核本身，**不是生产动力学**。
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

import scripts.hybrid_engine as HE
import scripts.m6_pools as M
from scripts.hybrid_engine import run_epoch

torch.set_num_threads(1)

TARGET = 1_000_000.0
MILESTONE = 100_000.0


def _cfg(
    seed: int,
    ts: int,
    conv: bool = True,
    noise: bool = True,
    glia: bool = True,
    basin: bool = True,
    rec: bool = True,
) -> dict:
    """她的工作点上的一套代表性机制（glia/conv/basin/按池 τ 都在）。"""
    return dict(
        scale=0.12, gf=0.2, g_local=0.1, theta=0.5, reset=0.5, r=1.0, rho=0.8,
        decay=0.9, tgain=0.3, fat_rho=0.9, pown=0.3, pfat=0.3, pcross=0.1,
        f_target=0.08, ref_mode=0, t_spont=ts, seed=seed, p_pace=0.02, i_pace=0.5,
        # **按她真实基因组的量级取**（2026-11-28 从出生档案读的：conv_radius=3、
        # basin_depth=0.052、hetero_tau≈0.0016、pool_tau_kappa≈0.36、slow_tau=10.75）。
        # 之前这里写的是 r=1，把卷积的账少算了 5 倍多。
        hetero_tau=0.0016, field_scope="all", eta_gain=2.0,
        noise_sigma=0.02 if noise else 0.0,
        glia_gain=0.2 if glia else 0.0, glia_target=0.06, glia_tau=100.0, glia_mode=3,
        conv_radius=3 if conv else 0, conv_gain=-0.307 if conv else 0.0,
        basin_depth=0.052 if basin else 0.0, basins=2.0,
        slow_frac=0.08, slow_tau=10.75, slow_bias=-0.416, pool_tau_kappa=0.361,
    )  # fmt: skip


def bench_rust(net, hist, cfg, steps: int, reps: int = 3) -> float:
    run_epoch(net, hist, cfg)  # 预热（含内核进程与编译产物）
    t0 = time.perf_counter()
    for _ in range(reps):
        run_epoch(net, hist, cfg)
    return (time.perf_counter() - t0) / reps / steps


def bench_py(net, hist, cfg, steps: int, reps: int = 1) -> float:
    kw = dict(
        hist_in=hist, net=net, ref_mode=0, g_field=cfg["gf"], g_local=cfg["g_local"],
        theta=cfg["theta"], reset_coupling=cfg["reset"],
        pool_own=cfg["pown"], pool_fat=cfg["pfat"], pool_cross=cfg["pcross"],
        hetero_tau=cfg["hetero_tau"], noise_sigma=cfg["noise_sigma"],
        glia_gain=cfg["glia_gain"], glia_target=cfg["glia_target"],
        glia_tau=cfg["glia_tau"], glia_mode=cfg["glia_mode"],
        conv_radius=cfg["conv_radius"], conv_gain=cfg["conv_gain"],
        basin_depth=cfg["basin_depth"], basins=cfg["basins"],
        slow_frac=cfg["slow_frac"], slow_tau=cfg["slow_tau"],
        slow_bias=cfg["slow_bias"], pool_tau_kappa=cfg["pool_tau_kappa"],
    )  # fmt: skip
    M.run_spont(cfg["seed"], 0.5, 0, cfg["scale"], 0.02, "cpu", 4, "all", 0.0, 0.0,
                2.0, t_spont=cfg["t_spont"], record_len=cfg["t_spont"], **kw)  # fmt: skip
    t0 = time.perf_counter()
    for _ in range(reps):
        M.run_spont(cfg["seed"], 0.5, 0, cfg["scale"], 0.02, "cpu", 4, "all", 0.0, 0.0,
                    2.0, t_spont=cfg["t_spont"], record_len=cfg["t_spont"], **kw)  # fmt: skip
    return (time.perf_counter() - t0) / reps / steps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, nargs="+", default=[8])
    ap.add_argument("--spont", type=int, default=128)
    ap.add_argument("--seed", type=int, default=613)
    ap.add_argument("--no-conv", action="store_true", help="关掉卷积（定位耗时用）")
    ap.add_argument("--no-noise", action="store_true", help="关掉底噪（定位耗时用）")
    ap.add_argument("--no-glia", action="store_true", help="关掉胶质（定位耗时用）")
    ap.add_argument("--no-basin", action="store_true", help="关掉多井（定位耗时用）")
    ap.add_argument("--rust-only", action="store_true")
    ap.add_argument(
        "--seg",
        type=int,
        default=None,
        help="**只用于测量**：把 hybrid_engine.SEG 改成这个值（默认 4）。"
        "段越长、每步摊到的往返开销越小；但增益每 SEG 步才更新一次 ⇒ "
        "这一项的读数不是生产动力学，只用来量内核的纯步进率。",
    )
    a = ap.parse_args()
    if a.seg:
        HE.SEG = int(a.seg)
        print(f"（测量模式：hybrid_engine.SEG = {a.seg}，不是生产动力学）")
    net = M.build_pools(a.seed, "cpu", 4)
    n = int(net[3].numel())
    steps = 1 + int(a.spont)
    print(f"N={n}  steps={steps}  目标 {TARGET:.0e} 步/秒（中间里程碑 {MILESTONE:.0e}）")
    print(
        f"{'B':>4}{'py µs/步':>12}{'py 步/秒':>12}{'rust µs/步':>13}{'rust 步/秒':>13}{'还差':>10}"
    )
    for b in a.batch:
        hist = torch.randint(0, M.V, (b, 1), generator=torch.Generator().manual_seed(7))
        cfg = _cfg(
            a.seed,
            a.spont,
            conv=not a.no_conv,
            noise=not a.no_noise,
            glia=not a.no_glia,
            basin=not a.no_basin,
        )
        if a.rust_only:
            tpy = float("nan")
        else:
            try:
                tpy = bench_py(net, hist, cfg, steps)
            except Exception as e:  # py 臂挂了不影响 rust 的读数
                print(f"  py 臂失败：{type(e).__name__}: {e}")
                tpy = float("nan")
        tr = bench_rust(net, hist, cfg, steps)
        print(
            f"{b:>4}{tpy * 1e6:>12.1f}{1 / tpy:>12.0f}{tr * 1e6:>13.1f}{1 / tr:>13.0f}"
            f"{TARGET / (1 / tr):>12.0f}×"
        )
    print("\n（rust/目标 = 还差多少倍才到 1 MHz；>1 表示到了。）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
