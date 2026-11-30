# ruff: noqa: N812, C408
"""**给 `ncu` 用的单次启动入口**：只跑**一个纪元 = 一次内核启动**，不做任何计时/回读。

用法::

    "C:/Program Files/NVIDIA Corporation/Nsight Compute 2026.4.0/target/windows-desktop-win7-x64/ncu.exe" \
        --section SpeedOfLight --section SchedulerStats --section WarpStateStats \
        --section Occupancy --section LaunchStats --section InstructionStats \
        python scripts/gpu_prof.py

**为什么要单独一个入口**：`gpu_parity.run_case` 会启动 10 次（1 次对拍 + 9 次计时），
`ncu` 对每次启动都要重放，白等；这里只启动一次。

配置 = 她真实基因组那一套（卷积 r=3、多井、胶质 mode3、慢层、池项、按池 τ、底噪）。
`QS_PROF_BARE=1` 换成"空载地板"（关掉全部机制），用来看 2 µs 那一档的构成。
"""

from __future__ import annotations

import os
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import scripts.gpu_step as GS
import scripts.hybrid_engine as HE
import scripts.m6_pools as M

FULL = dict(
    conv_radius=3,
    conv_gain=-0.307,
    basin_depth=0.052,
    basins=2.0,
    glia_gain=0.2,
    glia_target=0.06,
    glia_mode=3,
    slow_frac=0.08,
    slow_tau=10.75,
    slow_bias=-0.416,
    pown=0.3,
    pfat=0.3,
    pcross=0.1,
    g_local=0.1,
    field_scope="pool",
    pool_tau_kappa=0.361,
    noise_sigma=0.02,
)


def main() -> int:
    bare = os.environ.get("QS_PROF_BARE") == "1"
    # **步数可调**：ncu 要对每一次内核启动重放多遍，264 步的内核在 Windows 上
    # 一次剖析要十几分钟；剖析 stall 归因用 16 步就够（稳态趋势一致）。
    seed = 613
    ti = int(os.environ.get("QS_PROF_TI", "8"))
    ts = int(os.environ.get("QS_PROF_TS", "256"))
    net = M.build_pools(seed, "cpu", 4)
    n = int(net[3].numel())
    over = (
        dict(
            conv_radius=0,
            conv_gain=0.0,
            basin_depth=0.0,
            pown=0.0,
            pfat=0.0,
            pcross=0.0,
            noise_sigma=0.0,
            glia_gain=0.0,
            slow_frac=0.0,
            pool_tau_kappa=0.0,
            g_local=0.0,
        )
        if bare
        else FULL
    )
    cfg = dict(
        scale=0.12,
        gf=0.2,
        theta=0.5,
        reset=0.5,
        r=2.0,
        rho=1.0,
        decay=0.9,
        tgain=0.3,
        fat_rho=0.9,
        f_target=0.08,
        ref_mode=0,
        t_spont=ts,
        seed=seed,
        p_pace=0.02,
        i_pace=0.5,
        hetero_tau=0.0016,
        leak=HE.make_leak(seed, n, 0.0016, round(0.08 * n), 10.75),
        **over,
    )
    hist = torch.randint(0, net[0].shape[0], (1, ti), generator=torch.Generator().manual_seed(7))
    os.environ["QS_STEP_BACKEND"] = "gpu"
    GS.run_epoch(net, hist, cfg)  # 恰好一次启动
    print("launched:", "bare" if bare else "full", f"{ti + ts} steps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
