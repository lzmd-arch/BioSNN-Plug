"""Hybrid 段执行：状态进、状态出，中间走 Rust 步进内核（`rust/step_kernel`）。

分工（规格 §八）：
- **Rust**：一步的膜/脉冲/不应期/池项/场；
- **Python**：增益更新（`exp` 位级不一致，只能在 torch 里算）、STDP、读数、档案。

增益每 4 步更新一次 ⇒ **段长必须整除 4**，段边界把新 `gain` 打进头部。

与 `run_spont` 的逐位关系由 `scripts/hybrid_parity.py` 守住（8 个配置）。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.rust_step_io import pack_p337, unpack_p337_out

KERNEL = Path(
    os.environ.get(
        "QS_STEP_KERNEL", str(Path(__file__).resolve().parents[1] / "rust" / "step_kernel")
    )
)
SEG = 4  # 增益更新的周期；段长必须整除它


def make_leak(
    seed: int, n: int, hetero_tau: float = 0.0, n_slow: int = 0, slow_tau: float = 500.0
) -> np.ndarray:
    """与 `run_spont` 逐位同形的漏电系数（同一个生成器、同一个表达式）。"""
    tg = torch.Generator().manual_seed(seed + 9091)
    tau = (20.0 * torch.exp(hetero_tau * torch.randn(n, generator=tg))).clamp(5.0, 200.0)
    if n_slow > 0:
        tau = tau.clone()
        tau[:n_slow] = float(slow_tau)
    return (1.0 - 1.0 / tau).numpy().astype(np.float32)


def make_near_idx(radius: int, l_size: int, aniso: float = 0.0) -> np.ndarray:
    """与 `run_spont` 逐项同形的邻域索引表（`N > 4096` 时它用的就是这张表）。

    点的收集顺序、`aniso` 的写法、环面回绕都照抄；顺序不同会让 `mean(2)` 的和序不同。
    """
    n = l_size * l_size
    ii = np.arange(n)
    xi, yi = ii % l_size, ii // l_size
    r = int(radius)
    ax = 1.0 + max(0.0, float(aniso))
    offs = [
        (a, b)
        for a in range(-r, r + 1)
        for b in range(-r, r + 1)
        if (a * a) / (ax * ax) + b * b <= r * r
    ]
    nb = np.empty((n, len(offs)), dtype=np.int64)
    for k, (a, b) in enumerate(offs):
        nb[:, k] = ((yi + a) % l_size) * l_size + ((xi + b) % l_size)
    return nb


def make_pace(seed: int, n: int, p: float, i_pace: float) -> np.ndarray:
    """自发期那条常数电流（`run_spont` 的 `pace`）。"""
    gen = torch.Generator().manual_seed(seed + 31337)
    return ((torch.rand(n, generator=gen) < p).float() * i_pace).numpy().astype(np.float32)


def run_segment(net_s, hist_u32, state, scal, *, scope_pool: bool = False, kernel=KERNEL) -> dict:
    """跑一段（≤4 步），返回新的状态（`fat`/`f_run` 一并带出）。"""
    hist = np.ascontiguousarray(hist_u32, np.uint32)
    blob = pack_p337(net_s, hist, state, scal, scope_pool=scope_pool)
    (kernel / "in.bin").write_bytes(blob)
    subprocess.run(
        ["cargo", "run", "--release", "--quiet"], cwd=kernel, check=True, stdout=subprocess.DEVNULL
    )
    n = int(state["leak"].size)
    b = int(np.asarray(state["v"]).size) // max(n, 1)
    steps = int(hist.size) // max(b, 1) + int(scal["steps_sp"])
    return unpack_p337_out((kernel / "out.bin").read_bytes(), n, steps, b)


def run_epoch(net, hist, cfg: dict, state: dict | None = None, *, kernel=KERNEL) -> dict:
    """跑一个纪元（输入期 + 自发期），返回与 `run_spont` 对齐的读数。

    `cfg` 需要：scale, gf, theta, reset, r, rho, decay, tgain, fat_rho, pown, pfat,
    pcross, f_target, ref_mode, t_spont, seed, p_pace, i_pace, hetero_tau[, n_slow, slow_tau]。
    `net` 是 `(w_in, pre, wrec, pid)`；**`w_in` 在内部乘 `scale`**（与 `run_spont` 同处）。
    """
    w_in, pre, wrec, pid = net
    n = int(pid.numel())
    k_pools = int(pid.max().item()) + 1
    hist_np = hist.detach().cpu().numpy() if torch.is_tensor(hist) else np.asarray(hist)
    b = int(hist_np.shape[0]) if hist_np.ndim == 2 else 1
    bn = b * n
    if "leak" not in cfg:
        cfg = dict(cfg)
        cfg["leak"] = make_leak(
            cfg["seed"],
            n,
            cfg.get("hetero_tau", 0.0),
            cfg.get("n_slow", 0),
            cfg.get("slow_tau", 500.0),
        )
    if state is None:
        state = {
            "v": np.zeros(bn, np.float32),
            "ref": np.zeros(bn, np.float32),
            "z": np.zeros(bn, np.uint8),
            "thr": np.zeros(bn, np.float32),
            "gain": np.ones(n, np.float32),
            "leak": cfg["leak"],
            "pace": make_pace(cfg["seed"], n, cfg["p_pace"], cfg["i_pace"]),
            "f_run": np.float64(cfg["f_target"]),
            "fat": np.zeros(b * k_pools, np.float32),
        }
    if cfg.get("near_idx") is not None:
        state["nidx"] = np.ascontiguousarray(cfg["near_idx"], np.uint32)
    f_target = np.float32(cfg["f_target"])
    _eta = float(cfg.get("eta_gain", -1.0))
    eta_hist = 2.0 if _eta < 0.0 else _eta
    # **`exp` 必须用 torch**：`np.exp` 与 `torch.exp` 在 40% 的 f32 输入上位级不同，
    # 而 `run_spont` 用的是 torch.exp ⇒ 这里换成同一实现，否则增益会悄悄分叉。
    f_target_t = torch.tensor(float(f_target), dtype=torch.float32)
    f_i = torch.full((n,), float(f_target), dtype=torch.float32)
    net_s = ((w_in.to(torch.float32) * float(cfg["scale"])).contiguous(), pre, wrec, pid)
    hp = {
        "gf": np.float32(cfg["gf"]),
        "f_target": f_target,
        "theta": np.float32(cfg["theta"]),
        "reset": np.float32(cfg["reset"]),
        "r": np.float32(cfg["r"]),
        "rho": np.float32(cfg["rho"]),
        "decay": np.float32(cfg["decay"]),
        "tgain": np.float32(cfg["tgain"]),
        "fat_rho": np.float32(cfg["fat_rho"]),
        # 规则 2：`1 - fat_rho` 在这里算成 f32，Rust 侧不许自己减
        "om_fat": np.float32(1.0 - cfg["fat_rho"]),
        "pown": np.float32(cfg["pown"]),
        "pfat": np.float32(cfg["pfat"]),
        "pcross": np.float32(cfg["pcross"]),
        "glocal": np.float32(cfg.get("g_local", 0.0)),
        "ref_mode": int(cfg["ref_mode"]),
        # `eta_gain >= 0` ⇒ 自发期 cur 也乘增益；更新率 `eta_hist` 见下（Python 侧）
        "gain_spont": 1 if float(cfg.get("eta_gain", -1.0)) >= 0.0 else 0,
        "steps_sp": 0,
    }
    scope_pool = str(cfg.get("field_scope", "all")) == "pool"
    snaps_in: list[np.ndarray] = []
    snaps_sp: list[np.ndarray] = []
    for phase, nsteps, outlist in (
        ("in", int(hist_np.shape[-1]), snaps_in),
        ("sp", int(cfg["t_spont"]), snaps_sp),
    ):
        # **增益时钟每个循环各自从 0 起**（run_spont 两个 for 各自 `t % 4 == 3`）
        t_local = 0
        s0 = 0
        while s0 < nsteps:
            seg = min(SEG, nsteps - s0)
            scal = dict(hp)
            scal["steps_sp"] = seg if phase == "sp" else 0
            hseg = (
                hist_np[..., s0 : s0 + seg].reshape(-1).astype(np.uint32)
                if phase == "in"
                else np.zeros(0, np.uint32)
            )
            out = run_segment(net_s, hseg, state, scal, scope_pool=scope_pool, kernel=kernel)
            state.update(
                v=out["v"], ref=out["ref"], thr=out["thr"], f_run=out["f_run"], fat=out["fat"]
            )
            for j in range(seg):
                zj = out["snaps"][j]
                state["z"] = zj.copy()
                # 增益更新必须在 Python（torch.exp 与 Rust f32::exp 位级不同）
                # `f_i = 0.9*f_i + 0.1*z.mean(0)`：对 B 取均值，仍是逐神经元的 (N,)
                zj2 = zj.reshape(b, n).astype(np.float32)
                f_i = 0.9 * f_i + 0.1 * torch.from_numpy(zj2.mean(0))
                if (t_local + j) % SEG == SEG - 1:
                    state["gain"] = torch.clamp(
                        torch.as_tensor(state["gain"], dtype=torch.float32)
                        * torch.exp(eta_hist * (f_target_t - f_i)),
                        0.2,
                        5.0,
                    )
                outlist.append(zj.copy())
            t_local += seg
            s0 += seg
    snaps_in_a = np.stack(snaps_in, 1) if snaps_in else np.zeros((n, 0), np.uint8)
    snaps_sp_a = np.stack(snaps_sp, 1) if snaps_sp else np.zeros((n, 0), np.uint8)
    return {
        "snaps_in": snaps_in_a,
        "snaps_sp": snaps_sp_a,
        "state": state,
        "f_i": f_i,
    }


if __name__ == "__main__":
    # 冒烟：自带极小配置（不碰 life_run 的语义守卫）
    from scripts.m6_pools import build_pools

    K, seed = 4, 1234
    net = build_pools(seed, "cpu", K)
    hist = torch.randint(0, net[0].shape[0], (1, 8), generator=torch.Generator().manual_seed(7))
    cfg = {
        "scale": 0.5,
        "gf": 1.0,
        "theta": 0.5,
        "reset": 0.5,
        "r": 2.0,
        "rho": 1.0,
        "decay": 0.9,
        "tgain": 0.3,
        "fat_rho": 0.9,
        "pown": 0.0,
        "pfat": 0.0,
        "pcross": 0.0,
        "f_target": 0.08,
        "ref_mode": 1,
        "t_spont": 8,
        "seed": seed,
        "p_pace": 0.02,
        "i_pace": 0.5,
        "hetero_tau": 0.0,
    }
    out = run_epoch(net, hist, cfg)
    print(
        "[hybrid_engine] 输入期",
        out["snaps_in"].shape,
        "| 自发期",
        out["snaps_sp"].shape,
        "| 发放",
        round(float(out["snaps_sp"].mean()), 4),
    )
