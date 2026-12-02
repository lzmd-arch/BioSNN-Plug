"""M6p：多池竞争 —— 给"图案"一个能存在的地方。

预注册：`research/sel/prereg-m6-pools-v1.md`

## 改什么（都不是调参，是加结构）

1. **多池**：32×32 环面切成 K 个**连续**域，同池候选的接线分数 ×(1+β)；
2. **交叉抑制**：`cur_i += g_inh·(φ_{k(i)} − φ)` —— 经典 WTA；
3. **慢增益**：内增益更新率 `eta_gain` 可调（-1 = 自发期不施加，= M6 原样）。

`K=1, β=0, g_inh=0, eta_gain=-1` 时逐项退化成 M6。
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

# 本文件先改 sys.path 再 import，顺序不能动
import os as _os

import torch
import torch.nn.functional as F  # noqa: N812

from scripts.bio_all import make_task
from scripts.m7_history import A_HIGH, A_LOW, T_HIST

OUT = _pathlib.Path("sweep_results/m6_pools")

#: **格点边长可配置**（`SIG_LATTICE`）。默认 32 ⇒ N=1024，与旧行为逐位相同。
#: 12 000 神经元的极端测试用 `SIG_LATTICE=110`（110²=12100）。
L = int(_os.environ.get("SIG_LATTICE", "32"))
RAD, V, DEG = 8, 64, 8
N = L * L
T_SPONT = 256
T_LATE = 64
I_PACE = 0.5
G_FIELD = 1.0
B_BATCH = 32


def _dims4d(n: int) -> tuple[int, int, int, int]:
    """把 N 分解成四个尽量接近的因子（N=1024 → 4×4×8×8）。"""
    best = None
    for a in range(2, 17):
        if n % a:
            continue
        for b in range(2, 17):
            if (n // a) % b:
                continue
            for c in range(2, 17):
                if (n // a // b) % c:
                    continue
                d = n // a // b // c
                if d < 2:
                    continue
                spread = max(a, b, c, d) / min(a, b, c, d)
                if best is None or spread < best[0]:
                    best = (spread, (a, b, c, d))
    return best[1] if best else (2, 2, 2, n // 8)


def build_pools_4d(
    seed: int,
    dev: str,
    K: int = 1,
    beta: float = 0.0,
    p_long: float = 0.0,
    dims: tuple[int, int, int, int] | None = None,
    r: int = 2,
):
    """**四维环面上的接线**（2026-11-25 用户提案：拓扑 4 维、内外互通）。

    与 `build_pools` 的唯一差别是**邻域的定义**：坐标从 2 维变成 4 维，
    每个轴都在环面上回绕 ⇒ "内"与"外"通过第四个轴直接相连。
    `dims` 默认由 N 自动分解（N=1024 → 4×4×8×8）；`r` 是四维半径（r=2 时 80 个候选）。

    池号按**后两个轴**分成 K 份（inner/outer × 另一轴），因此"池"在 4 维里是相邻的块。
    """
    a, b, c, d4 = dims or _dims4d(N)
    assert a * b * c * d4 == N, f"dims {dims} 与 N={N} 不符"
    dev_t = lambda t: t.to(dev)  # noqa: E731
    gen = torch.Generator().manual_seed(seed)
    idx = torch.arange(N)
    c0 = idx % a
    c1 = (idx // a) % b
    c2 = (idx // (a * b)) % c
    c3 = (idx // (a * b * c)) % d4
    offs = [
        (o0, o1, o2, o3)
        for o0 in range(-r, r + 1)
        for o1 in range(-r, r + 1)
        for o2 in range(-r, r + 1)
        for o3 in range(-r, r + 1)
        if 0 < (o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3) <= r * r
    ]
    C = len(offs)
    oo = dev_t(torch.tensor(offs, dtype=torch.float32))
    dist = oo.pow(2).sum(1).sqrt()
    lin = torch.empty((N, C), dtype=torch.long, device=dev)
    for k, (o0, o1, o2, o3) in enumerate(offs):
        lin[:, k] = (
            ((c3 + o3) % d4) * (a * b * c)
            + ((c2 + o2) % c) * (a * b)
            + ((c1 + o1) % b) * a
            + ((c0 + o0) % a)
        )
    dist2 = dist.unsqueeze(0).expand(N, C)
    w = torch.exp(-dist2 / 4.0)
    score = w * (1.0 + 0.5 * torch.rand(N, C, generator=gen).to(dev))
    pid4 = ((c3 >= d4 // 2).long() + 2 * (c2 >= c // 2).long()).to(dev)
    if K == 1:
        pid4 = torch.zeros_like(pid4)
    elif K == 2:
        pid4 = (c3 >= d4 // 2).long().to(dev)
    elif K == 8:
        pid4 = ((c3 >= d4 // 2).long() + 2 * (c2 >= c // 2).long() + 4 * (c1 >= b // 2).long()).to(
            dev
        )
    if beta > 0.0 and K > 1:
        same = pid4.unsqueeze(1) == pid4[lin]
        score = score * torch.where(same, 1.0 + beta, 1.0)
    idx_top = score.topk(DEG, dim=1).indices
    pre = lin.gather(1, idx_top)
    if p_long > 0.0:
        nl = max(1, round(DEG * p_long))
        far = (dist2 > float(r)).float()
        rnd = torch.rand(N, C, generator=gen).to(dev) * far
        far_idx = rnd.topk(nl, dim=1).indices
        pre[:, -nl:] = lin.gather(1, far_idx)
    wrec = torch.rand(N, DEG, generator=gen).to(dev)
    wrec = wrec * (1.2 / wrec.sum(1, keepdim=True))
    w_in = (torch.randn(V, N, generator=gen) / N**0.5).to(dev)
    return w_in, pre, wrec, pid4


def pool_id(dev: str, K: int):
    """连续空间分区。K=1/2/4/8，池大小均分。"""
    idx = torch.arange(N)
    if K <= 1:
        q = torch.zeros(N, dtype=torch.long)
    elif K == 2:
        q = (idx % L >= L // 2).long()
    elif K == 4:
        q = (idx % L >= L // 2).long() + 2 * (idx // L >= L // 2).long()
    else:
        q = (idx % L // (L // 4)).long() + 4 * (idx // L >= L // 2).long()
    return q.to(dev)


def build_pools(seed: int, dev: str, K: int = 1, beta: float = 0.0, p_long: float = 0.0):
    """按环面距离建接线；同池候选分数 ×(1+β)。

    β=0 时 RNG 消耗与 `turnover.build_net` 逐项相同（可复现 M6 的图）。
    """
    gen = torch.Generator().manual_seed(seed)
    idx = torch.arange(N)
    x = (idx % L).float().to(dev)
    y = (idx // L).float().to(dev)
    ax = torch.arange(-RAD, RAD + 1).float()
    ox, oy = torch.meshgrid(ax, ax, indexing="ij")
    ox, oy = ox.reshape(-1).to(dev), oy.reshape(-1).to(dev)
    C = ox.numel()
    cx = (x.unsqueeze(1) + ox.unsqueeze(0)) % L
    cy = (y.unsqueeze(1) + oy.unsqueeze(0)) % L
    d = torch.sqrt((ox.unsqueeze(0) ** 2 + oy.unsqueeze(0) ** 2).expand(N, C))
    w = torch.exp(-d / 4.0)
    w[:, (ox == 0) & (oy == 0)] = 0.0
    score = w * (1.0 + 0.5 * torch.rand(N, C, generator=gen).to(dev))
    lin = (cy * L + cx).long()
    pid = pool_id(dev, K)
    if beta > 0.0 and K > 1:
        same = pid.unsqueeze(1) == pid[lin]
        score = score * torch.where(same, 1.0 + beta, 1.0)
    idx_top = score.topk(DEG, dim=1).indices
    pre = lin.gather(1, idx_top)
    # **长程兴奋性投射**：把每行尾部的一部分入边换成远距离目标。
    # 整合如果只能靠全局标量，维度就必然被压死；长程连接是"用接线买整合"的那条路。
    # `p_long=0` 时**不消耗任何随机数**，与原来逐位相同。
    if p_long > 0.0:
        nl = max(1, round(DEG * p_long))
        far = (d > 8.0).float()  # 候选偏移只到 ±8，max 距离 11.3；12.0 是死条件
        rnd = torch.rand(N, C, generator=gen).to(dev) * far
        far_idx = rnd.topk(nl, dim=1).indices
        pre[:, -nl:] = lin.gather(1, far_idx)
    wrec = torch.rand(N, DEG, generator=gen).to(dev)
    wrec = wrec * (1.2 / wrec.sum(1, keepdim=True))
    w_in = (torch.randn(V, N, generator=gen) / N**0.5).to(dev)
    return w_in, pre, wrec, pid


def within_frac(pre, pid) -> float:
    return float((pid[pre] == pid.unsqueeze(1)).float().mean())


#: **逆元 I-1/I-2 的诊断**（2026-11-25）：每次 `run_spont` 重置，结束后由 `inv_diag()` 读。
#: 存的是**逐步累加的标量张量**，最后一次转 float —— 不在热循环里做 host 同步。
INV_DIAG: dict = {"res": None, "dev": None, "n": 0}


def inv_diag() -> dict:
    """返回最近一次 `run_spont` 的逆元诊断：被压掉的幅度 / 偏离幅度 / 两者之比。"""
    n = max(1, int(INV_DIAG["n"]))
    if INV_DIAG["res"] is None:
        return {"res": 0.0, "dev": 0.0, "ratio": 0.0, "n": 0}
    r = float(INV_DIAG["res"]) / n
    d = float(INV_DIAG["dev"]) / n
    return {"res": r, "dev": d, "ratio": r / max(d, 1e-12), "n": int(INV_DIAG["n"])}


#: **内核共享的 sinf**（2026-11-28）：`torch.sin` 在 f32 上走 SLEEF，与任何手写实现差 1 ulp，
#: Rust 移植就**永远**逐位对不上。多井项改用下面这个多项式——它只由乘/加/取整组成，
#: 两边按同一顺序算 ⇒ **构造上逐位相同**。精度：π 分裂成 3.140625 + 0.00096765…，
#: 区间 [-π/2, π/2] 上 9 次项，相对误差 ~1e-7（f32 的一个 ulp 量级）。
_SIN_INV_PI = 0.3183098861837907
_SIN_PI_A = 3.140625
_SIN_PI_B = 0.0009676535897932385
_SIN_C3 = -1.0 / 6.0
_SIN_C5 = 1.0 / 120.0
_SIN_C7 = -1.0 / 5040.0
_SIN_C9 = 1.0 / 362880.0


def sinf_poly(t: torch.Tensor) -> torch.Tensor:
    """与 Rust 内核**同一串运算**的 sinf（见 `rust/step_kernel` 的 `sinf_poly`）。"""
    k = torch.round(t * _SIN_INV_PI)
    r = t - k * _SIN_PI_A - k * _SIN_PI_B
    r2 = r * r
    p = 1.0 + r2 * (_SIN_C3 + r2 * (_SIN_C5 + r2 * (_SIN_C7 + r2 * _SIN_C9)))
    s = r * p
    return s * (1.0 - 2.0 * torch.remainder(k, 2.0))


# `e^t` 泰勒系数：**必须用 f32 除法得到**（`np.float32(1)/np.float32(c)` 是单次舍入，
# 与 Rust 的 `1.0f32 / c` 逐位相同；`1.0/c` 是 f64 再降型 = 双重舍入，个别情形会差一位）
def _f32_div(a: float, b: float) -> float:
    """**f32 除法**得到的系数（单次舍入，与 Rust 的 `1.0f32 / c` 逐位相同）。"""
    return float(torch.tensor(a, dtype=torch.float32) / torch.tensor(b, dtype=torch.float32))


_EXP_C8 = _f32_div(1.0, 40320.0)
_EXP_C7 = _f32_div(1.0, 5040.0)
_EXP_C6 = _f32_div(1.0, 720.0)
_EXP_C5 = _f32_div(1.0, 120.0)
_EXP_C4 = _f32_div(1.0, 24.0)
_EXP_C3 = _f32_div(1.0, 6.0)


# **宽范围 exp**（`e^y`，y ∈ [−16, 16]）：`tanh` 要用到 `e^{2v}`，而 `v` 可以到 ±8，
# 原来的 `expf_poly` 在 ±8 就截断 ⇒ `tanh` 会停在 0.99933（与真值差 6.7e-4）。
# 这里把范围放到 ±16（4 次平方），泰勒取到 10 阶。
_EXP16_C10 = _f32_div(1.0, 3628800.0)
_EXP16_C9 = _f32_div(1.0, 362880.0)
_EXP16_C8 = _f32_div(1.0, 40320.0)
_EXP16_C7 = _f32_div(1.0, 5040.0)
_EXP16_C6 = _f32_div(1.0, 720.0)
_EXP16_C5 = _f32_div(1.0, 120.0)
_EXP16_C4 = _f32_div(1.0, 24.0)
_EXP16_C3 = _f32_div(1.0, 6.0)


def exp16_poly(y):
    """`e^y`（y ∈ [−16, 16]），与 Rust / CUDA 内核**同一串运算**。"""
    t = torch.clamp(y, -16.0, 16.0) * 0.0625
    p = torch.full_like(t, _EXP16_C10)
    for c in (_EXP16_C9, _EXP16_C8, _EXP16_C7, _EXP16_C6, _EXP16_C5, _EXP16_C4, _EXP16_C3):
        p = p * t + c
    p = p * t + 0.5
    p = p * t + 1.0
    p = p * t + 1.0
    p2 = p * p
    p4 = p2 * p2
    p8 = p4 * p4
    return p8 * p8


def tanhf_poly(x):
    """`tanh(x)` = `sign(x)·(1 − 2/(1 + e^{2|x|}))`，**三边共用**。

    为什么不用原生的：CUDA 的 `tanhf` 与 CPU 的不是同一实现（16% 的输入差 1–2 ulp），
    她一写 `tanh` 项就会被踢出 GPU 通道（0.04 s/纪元 → 1.7 s）。
    换成这条只由 `abs / clamp / + − × / 一次 IEEE 除法` 构成的式子，
    三边逐位相同 —— 与 `sinf_poly` / `expf_poly` 同一个理由。
    """
    a = torch.abs(x)
    e = exp16_poly(a * 2.0)
    r = 1.0 - 2.0 / (e + 1.0)
    return torch.sign(x) * r


def expf_poly(x):
    """`e^x` 的多项式实现，**与 Rust 内核 `expf_poly` 逐位相同**。

    只由 `+ − ×` 与 `clamp` 构成，不调用任何库函数。增益是乘性递推，
    `torch.exp` 与 libm 的 `expf` 在 [−2, 0.2] 上有 3.4% 的点差 1 ulp ⇒ 会把轨迹分开，
    所以两边必须共用一份实现（与 `sinf_poly` 同一个理由）。

    `t = clamp(x,−8,8)/8`（|t| ≤ 1）取 8 阶泰勒，再平方三次得 `e^(8t) = e^x`。
    """
    t = torch.clamp(x, -8.0, 8.0) / 8.0
    # 系数用 **f32 除法** 得到（`1.0/c` 是 f64 除法再降型 = 双重舍入，
    # 与 Rust 的 `1.0f32/c` 不保证同一位）
    p = torch.full_like(t, _EXP_C8)
    for c in (_EXP_C7, _EXP_C6, _EXP_C5, _EXP_C4, _EXP_C3):
        p = p * t + c
    p = p * t + 0.5
    p = p * t + 1.0
    p = p * t + 1.0
    p2 = p * p
    p4 = p2 * p2
    return p4 * p4


@torch.no_grad()
def run_spont(
    seed: int,
    alpha: float,
    hist_seed: int,
    scale: float,
    p: float,
    dev: str,
    K: int = 1,
    field_scope: str = "all",  # "all" = 跨池共模（旧行为）；"pool" = 只留池内共模（裂脑类比）
    beta: float = 0.0,
    g_inh: float = 0.0,
    eta_gain: float = -1.0,
    t_hist: int = T_HIST,
    gain_route: str = "field",
    t_spont: int = T_SPONT,
    v0: torch.Tensor | None = None,
    hist_in: torch.Tensor | None = None,
    net: tuple | None = None,
    stdp: float = 0.0,
    alive: torch.Tensor | None = None,
    record_len: int = T_LATE,
    v_add: torch.Tensor | None = None,
    noise_sigma: float = 0.0,
    law: dict | None = None,  # 她的更新律项集（2026-11-20）：{项名: 系数}；None ⇒ 旧行为
    refractory: float = 2.0,  # 不应期强度 R（2026-11-20）：2 = 旧行为
    ref_rho: float = 1.0,  # **恢复速率 ρ**：有效不应期 = R/ρ 步，**可以是小数**
    ref_mode: int = 0,  # 0 = 计数器（默认）；1 = **阈值动力学**（RPLIF 式：发放后抬高阈值）
    thr_gain: float = 0.3,  # 阈值抬高幅度（mode 1）
    thr_decay: float = 0.9,  # 阈值回落速率（mode 1）
    counter_mode: int = 0,  # 逆元场（L-11）：0=关；2=减共模；3=**频域陷波**；4=**自模型回拉**
    # **外部共模驱动**（2026-11-26，H-22 用）：均匀加在所有神经元上的一股外来电流。
    # 它模拟"世界在推她"，是**相消臂要抵消的东西**；默认 0 ⇒ 旧路径逐位不变。
    common_bias: float = 0.0,
    # **胶质·局部增益缓冲**（G1，2026-11-26，`design-glia-v1.md`）：
    # 每个神经元按**自己**的慢发放（EMA，τ=glia_tau）压自己的输入电流。
    # 生物对应：星形胶质细胞在三方突触上吸收过量递质。0 = 关（逐位不变）。
    glia_gain: float = 0.0,
    glia_tau: float = 100.0,
    # **设定点**（>0 时启用稳态式）：胶质按 (自己的慢发放/目标 − 1) 压输入。
    # 0 = 固定增益（按比例打折，实测压不住强驱动）；>0 = 朝目标回拉。
    glia_target: float = 0.0,
    # **作用位置**（2026-11-26 实测决定）：1 = 兴奋性输入；2 = 膜泄漏（K⁺ 缓冲，改 v_ss 的分母）；
    # 3 = 复发回路增益。1 已实测无权威，2/3 是接下来该试的。
    glia_mode: int = 1,
    counter_gain: float = 0.3,  # 逆元场强度 a（mode 3/4 用）
    counter_lag: int = 1,  # 陷波对准的**周期**（步）：1 = 周期 2（旧）；3 = 对准 T=1 那位的钟
    inverse_beta: float = 0.0,  # **逆元 I-1**：主模态收缩强度（0 = 关，逐位不变）
    inverse_modes: int = 8,  # 收缩几个主方向
    inverse_every: int = 8,  # 每几步重估一次主方向
    inverse_window: int = 64,  # 估协方差用多少步
    inv_eta: float = 0.0,  # **I-2 发育耦合**：用逆元残差驱动 w_rec（0 = 关，逐位不变）
    inv_eta_n: float = 0.0,  # **I-2n 归一化版**：两因子各自归一后驱动 w_rec（0 = 关）
    inh_gain: float = 0.0,  # **I-3 慢抑制**：强度（0 = 关，逐位不变）
    inh_tau: float = 20.0,  # 抑制的低通时间常数（步）
    conv_radius: int = 0,  # **卷积场**半径（0 = 关）；在 32×32 环面上做高斯平滑
    conv_gain: float = 0.0,  # 卷积场强度：负 = 空间高通（减掉局部均值，保留全局驱动）
    reset_coupling: float = 0.5,  # 复位耦合（默认 0.5 = 旧行为）；0 = 不复位
    inh_frac: float = 0.0,  # 抑制性神经元比例（PING 的前提）：0 = 全兴奋（旧行为）
    delay: int = 0,  # 延迟负反馈的步数（延迟诱导振荡）：0 = 无
    delay_gain: float = 0.5,  # 延迟项的强度
    drive_freq: float = 0.0,  # 唤醒音：周期驱动频率（步⁻¹）；0 = 无
    drive_amp: float = 0.0,  # 唤醒音幅度
    drive_phase: float = 0.0,  # 相位（弧度）
    drive_noise: int = 0,  # 1 = 白噪驱动（负对照）
    drive_signal: torch.Tensor | None = None,  # 任意外部驱动序列（逐步电流偏移）；None ⇒ 旧行为
    cur_add: torch.Tensor | None = None,
    # **逐步变化的外置驱动**（AMEND-29 / 真 PSK 对照）：(B, N, T) 或可广播。
    # 用于给**实值**基线一个正交的第二通道；默认 None ⇒ 逐位不变。
    cur_add_seq: torch.Tensor | None = None,
    basins: float = 1.0,
    basin_depth: float = 0.0,
    g_field: float = G_FIELD,
    field_radius: int = 32,
    hetero_tau: float = 0.0,
    g_local: float = 0.0,
    gate_w: float = 0.0,
    gate_phi0: float = 0.08,
    gate_tau: float = 0.0,
    gate_hyst: float = 0.0,
    hormone_tau: float = 0.0,
    hormone_gain: float = 1.0,
    hormone_shift: float = 0.0,
    hormone_sweep: float = 0.0,
    i_pace: float = I_PACE,
    f_target: float = 0.08,  # law=measured:m6ax 稳态目标发放率（**由基因组给**）
    stoch_hold: int = 0,
    amp_gate: float = 0.0,
    return_state: bool = False,
    stdp_norm_every: int = 1,
    stdp_spont: bool = False,
    stdp_trace_tau: float = 0.0,
    stdp_in: float = 0.0,
    v_init: str = "zeros",
    # **只读调试出口**（2026-11-28）：给了 list 就逐步 append `v`。默认 None ⇒ 主路径逐位不变。
    debug_trace: list | None = None,
    debug_trace_z: list | None = None,
    debug_trace_p: list | None = None,
    # **自适应基线（B 方案，2026-11-23）**：每个神经元减掉自己**输入驱动**的慢均值，
    # 让驱动只保留相对近期水平的变化（"输入永远是新的"）。0 = 关 ⇒ 旧路径逐位不变。
    adapt_base: float = 0.0,
    v_start: torch.Tensor | None = None,
    record_phase: str = "spont",
    early_out: list | None = None,  # 早读旁路：调用方给的 list，收前 early_len 步的快照
    field_modes: int = 1,  # 1 = 旧的**标量**场（逐位不变）；k>1 = 沿 k 个**正交方向**回投（逆元 I-4）
    field_mode_gain: float = 1.0,  # 多模场的幅度（1 = 与标量场逐神经元 RMS 相同）
    slow_frac: float = 0.0,  # **慢层**（I-5）：这一比例的神经元用慢时间常数，且**不进共模场**
    slow_tau: float = 500.0,  # 慢层的膜时间常数
    slow_isolated: int = 0,  # 1 = 慢层**不参与递推**（纯积分器）
    slow_bias: float = 0.0,  # 慢层的常数偏置（mode 2：把积分器推到阈值附近）
    gain_start: torch.Tensor | None = None,  # **逆元装置**的状态：逐神经元增益（None = 全 1）
    gain_out: list | None = None,  # 逆元装置的**新状态**：调用方给 list 就收
    field_mode_seed: int = 4242,
    early_len: int = 0,
    # **多实体（H-21 / E-1，2026-11-20）**：池间相互抑制 + 各自疲劳。
    # 默认 0 ⇒ 旧行为**逐位不变**。
    pool_cross: float = 0.0,  # 来自其他池的抑制（winner-take-all 强度）
    pool_fat: float = 0.0,  # 自己池的疲劳（主导会衰减）
    pool_fat_rho: float = 0.9,  # 疲劳的慢时间常数（每步）
    pool_own: float = 0.0,  # **每个池自己的场**：用本池均值压本池（打破全局场的同步）
    aniso: float = 0.0,  # **器 31 `anisotropy` 接线**：局部场的各向异性（x 半径缩放 1/(1+a)）
    # **L4：方程本身**（2026-11-21）：一个**已过 AST 白名单**的闭包 `f(env)->Tensor`。
    # `law` 是"从菜单里挑项"，这个是"自己写式子的形状"。默认 None ⇒ 旧路径逐位相同。
    law_expr=None,
    law_expr_stats: dict | None = None,
    # **合并在状态更新处分叉**（2026-11-22，design-merge-engines.md）：
    # omega=None（默认）⇒ 执行原来那一行，**逐位不变**；给定 ⇒ 复值路径。
    omega: torch.Tensor | None = None,
    # **第三个旋钮**（AMEND-21）：阈值。它改的是"多大的膜电位算发放"，
    # 不碰输入、也不碰递推——这是拆开"σ 的账"与"工作点的账"唯一干净的办法。
    theta: float = 0.5,
    # **相位感知的场**（AMEND-23）：0=现状（标量场只压 x）；
    # 1=复数共模（共模相量，实部进 x、虚部进 y）；2=复数局部场。
    field_phase: int = 0,
    # **相位写进输入**（AMEND-25）：给 (B,T) 的相位序列时，输入变成 |I|·e^{iθ}。
    # 默认 None ⇒ 逐位不变。**注意**：与引擎原有的 `drive_phase`（外源驱动的相位）不是一回事。
    input_phase: torch.Tensor | None = None,
    # **相量归一化的分母**（AMEND-34）：0 = |z|（现行，逐位不变）；1 = |x|。
    # 用来检验"相位是否只是通过 |z| 调了有效增益"。
    phasor_norm: int = 0,
    inverse_phase: int = 0,
    liquid_tau: float = 0.0,  # **液态时间常数**（LNN）：τ_i(t)=τ_i·exp(−η|cur|)；0 = 关
    liquid_mode: int = 0,  # 0 = 快；1 = 慢；2 = **完整 LTC**（含 f·A 项）
    liquid_bias: float = -1.0,  # 完整 LTC 的门控偏置 b（f = σ(η·cur + b)）
    liquid_A: float = 1.0,  # 完整 LTC 的翻转电位 A
    liquid_kappa: float = 0.0,  # mode 3：**按池的发放差**调 τ 的强度
    liquid_target: float = 0.06,  # mode 3：每池的目标发放
    # **反事实臂**（2026-12-01）：1 = 让按池 τ 也作用于**复值**分支（历史上它只作用于
    # 实值分支，等于对复值配置是死代码）。默认 0 ⇒ 与全部历史结果逐位相同。
    liquid_complex: int = 0,
    # **步进中的沉默守卫**（2026-12-01）：纪元末的检查救不了"一个纪元内掉到零"的塌陷
    # （台账 v127：第 169 纪元的改写让发放一个纪元内归零，撤回时状态已被钉在 ±50 钳位）。
    # 给一个 dict ⇒ 每 `guard_every` 步算一次本窗发放，低于 `guard_below` 就**提前中止**
    # 这一纪元，并把 `{aborted, at_step, rate}` 写进 dict。**不给 ⇒ 旧行为逐位不变。**
    silence_guard: dict | None = None,
    guard_every: int = 32,
    guard_below: float = 0.0,
    phase_gain: float = 1.0,  # **SiG8 草案**：反向旋转的幅度（1 = 现状；0 = 等于不开）
    phase_select: float = 0.0,  # 选择性：只有 |δ_k| ≥ 该阈值（弧度）的池才旋转；0 = 全部
    phase_clip: float = 0.0,  # 幅度上限：|δ_k| 夹到该值（弧度）；0 = 不夹
    phase_axis: int = 0,  # 0 = 实部与虚部都动（现状）；1 = **只动虚部**（保住驱动）
    phase_compensate: int = 0,  # 1 = 旋转后按 1/cos δ **放大输入**（驱动补齐；代价另行记账）
    w_start: torch.Tensor | None = None,
    w_out: list | None = None,
    phasor_out: list | None = None,
    phasor_snaps: list | None = None,
    state_snaps: list | None = None,  # **模拟态快照**：每步 (v[, w])；默认 None ⇒ 逐位不变
):
    """历史 → 零输入自发。返回 `(每个体后期发射率 (B,N), 后期快照 (B,N,T_LATE))`。"""
    INV_DIAG["res"] = None  # 诊断只在本次调用里有意义（β=0 时保持空，不沿用上一个体）
    INV_DIAG["dev"] = None
    INV_DIAG["n"] = 0
    if net is None:
        w_in, pre, wrec, pid = build_pools(seed, dev, K, beta)
    else:
        w_in, pre, wrec, pid = net
    # **可塑的必须是调用方那张**：`w_in = w_in * scale` 会重新绑定一个新张量，
    # 在副本上做输入可塑性等于没做（当场踩过）。
    w_base = w_in
    w_in = w_in * scale
    alive = torch.ones(N, device=dev) if alive is None else alive
    gen = torch.Generator().manual_seed(seed + 31337)
    pace = (torch.rand(N, generator=gen) < p).float().to(dev) * i_pace

    counts = torch.bincount(pid, minlength=K).float().clamp(min=1.0)
    # **膜时间常数的异质性**：`tau_i = 20·exp(hetero_tau·N(0,1))`，`leak_i = 1 − 1/tau_i`。
    # `hetero_tau=0` 时 `leak≡0.95`，与原来的标量行为逐位相同。
    tg = torch.Generator().manual_seed(seed + 9091)
    tau = (20.0 * torch.exp(hetero_tau * torch.randn(N, generator=tg))).clamp(5.0, 200.0)
    leak = (1.0 - 1.0 / tau).to(dev)
    # **慢层**（I-5，2026-11-22）：前 n_slow 个神经元用慢时间常数。
    # 关键不是"慢"（`hetero_tau` 早就能到 200 步且无效），是**把它们排除在共模阈值之外**：
    # 慢积累在被读出之前会被那个公共阈值削平，所以慢必须发生在阈值体系之外。
    _n_slow = round(float(slow_frac) * N) if slow_frac > 0.0 else 0
    _tgt_keep = None
    if _n_slow > 0:
        tau = tau.clone()
        tau[:_n_slow] = float(slow_tau)
        leak = (1.0 - 1.0 / tau).to(dev)
        if int(slow_isolated) == 2:
            # **带偏置的积分器**（I-5b）：只收 `w_in`（带符号、零均值），加偏置推到阈值附近。
            # 积分量 ≈ sqrt(T)·w_in·(历史占比)，不同世界的**长期比例**把它推到不同位置。
            _src = pre.clone()
            _bad = _src < _n_slow
            _src[_bad] = _src[_bad] + _n_slow
            pre = _src
            wrec = wrec * (pre >= _n_slow).to(wrec.dtype)
            _tgt_keep = (torch.arange(N, device=dev) >= _n_slow).to(wrec.dtype)
        if int(slow_isolated) == 1:
            # **纯积分器**：慢层只收**快层的发放**（非负汇聚），不往快层发。
            # 第一版让慢层只收 `w_in`（零均值、带符号）⇒ 慢层几乎不发（0.0098），秩 1.58。
            # 生理上该积分的是**群体活动**（整流后的、非负的），不是原始输入。
            _src = pre.clone()
            _bad = _src < _n_slow
            _src[_bad] = _src[_bad] + _n_slow  # 来自慢层的旧边改指快层，其余不动
            _gm2 = torch.Generator(device=dev).manual_seed(field_mode_seed + 31)
            _n_fast = N - _n_slow
            _src[:_n_slow] = torch.randint(
                0, _n_fast, (int(_n_slow), _src.shape[1]), generator=_gm2, device=dev
            )
            _w = wrec.clone()
            _w[:_n_slow] = 1.2 / max(1, _src.shape[1])
            pre, wrec = _src, _w
            _tgt_keep = None
    lam = 0.0  # 门控的慢变量（gate_tau>0 时才有记忆）
    # **I-3 慢抑制**：抑制是**滞后的池级均值**，不是同一刻的标量负反馈。
    _r_inh = torch.zeros((1, K), device=dev)
    _inh_a = 1.0 / max(1.0, float(inh_tau))
    # **随机门控**（用户 2026-11-17）：regime 从分布里采样，不设阈值 ⇒ 锁不死。
    lam_s = 0.0
    _sg = torch.Generator().manual_seed(seed + 7777)
    # **两模振幅**（用户 2026-11-17）：全局/局部是同一个两模态的两种投影。
    # 振幅做**连续旋转**，λ=|a_g|² 是连续量 ⇒ 结构上不会饱和。
    ag, al = 1.0, 0.0
    # **激素**：比门控再慢一个量级。它不改场本身，改的是**哪一层占主导**。
    # 三层时间尺度：基因（一生）> 激素（分钟）> 场（毫秒）。
    horm = 0.0
    onehot = torch.zeros(N, K, device=dev)
    onehot[torch.arange(N, device=dev), pid] = 1.0 / counts[pid]
    # **多模场**（2026-11-22，逆元 I-4）：旧场是 `mean(z)` 广播到全体 —— **秩 1**，
    # 相当于给所有人一个公共阈值；任何增益都只是把这个秩 1 项放大。
    # k>1 时沿 k 个两两正交的方向各自取投影、各自回投 ⇒ 反馈不再是秩 1。
    # `field_modes=1` 走原路径，逐位不变。
    _P = None
    if field_modes > 1:
        # **保留共模**：第一行就是 `ones/√N`（旧的标量场），其余 k−1 行与它正交。
        # 只把方向全换成随机会把共模也拿掉 ⇒ 直接掉进 g=0 的饱和区（实测秩 1.00）。
        _gp = torch.Generator(device=dev).manual_seed(field_mode_seed)
        _ones = torch.ones((N, 1), device=dev)
        _rnd = torch.randn((N, field_modes - 1), generator=_gp, device=dev)
        _q, _ = torch.linalg.qr(torch.cat([_ones, _rnd], dim=1))
        _P = _q.T.contiguous()[1:]  # (k−1, N)，与共模正交
    # **局部场**：`field_radius < L` 时，每个神经元被自己邻域的平均活动压住，
    # 而不是被全网络的标量压住。全局标量只允许一个活动水平 ⇒ 状态必然低维。
    fmat = None
    near_idx = None
    _fmat_c = None  # AMEND-23：局部场的复值副本（只在 field_phase=2 时建，避免每步转换）
    if field_radius < L:
        # **局部场统一走索引**（2026-11-28）：原来 N ≤ 4096 用稠密 `fmat`（N×N）、
        # 大 N 用索引。**两种写法在环面上数学等价**（行和处处相等 ⇒ fmat 就是邻居均值，
        # 实测同一 z 上只差 ≤3e-8、179/8192 个元素），但稠密那条走 BLAS 分块，
        # **无法与任何手写内核逐位对上**（Rust 移植的死结）。
        # 统一成索引：省 4 MB×N²，模型只有一套数值身份，Rust 内核已有这条分支。
        # 代价：历史档案的数值身份**变了一次**（≤1 ulp），台账已记。
        if True:
            ii = torch.arange(N, device=dev)
            xi, yi = ii % L, ii // L
            r = int(field_radius)
            _ax = 1.0 + max(0.0, float(aniso))  # 各向异性：x 方向被压窄
            offs = [
                (a, b)
                for a in range(-r, r + 1)
                for b in range(-r, r + 1)
                if (a * a) / (_ax * _ax) + b * b <= r * r
            ]
            nb = torch.empty((N, len(offs)), dtype=torch.long, device=dev)
            for k, (a, b) in enumerate(offs):
                nb[:, k] = ((yi + a) % L) * L + ((xi + b) % L)
            near_idx = nb
        else:
            ii = torch.arange(N, device=dev)
            xi, yi = (ii % L).float(), (ii // L).float()
            dx = (xi.unsqueeze(1) - xi.unsqueeze(0)).abs()
            dx = torch.minimum(dx, L - dx)
            dy = (yi.unsqueeze(1) - yi.unsqueeze(0)).abs()
            dy = torch.minimum(dy, L - dy)
            _ax = 1.0 + max(0.0, float(aniso))
            near = (torch.sqrt((dx / _ax) ** 2 + dy * dy) <= float(field_radius)).float()
            fmat = near / near.sum(1, keepdim=True).clamp(min=1.0)
            if int(field_phase) == 2:
                _fmat_c = fmat.to(torch.complex64)

    # **底噪（抗原）**（2026-11-20，Z-6）：以膜电位的绝对单位注入。
    # 调用方用**她自己的 `v_std`** 定标（Z-5：零点不可借）。默认 0 = 旧行为逐位不变。
    _ng = torch.Generator(device=dev).manual_seed(seed + 977) if noise_sigma > 0.0 else None
    # 历史期的增益更新率固定 2.0（= M6/M7 的 `run_seg`），
    # `eta_gain` 只支配**自发期**；-1 = 自发期不施加增益（M6 原样）
    eta_hist = 2.0 if eta_gain < 0.0 else eta_gain
    hist = hist_in
    if hist is None and t_hist > 0:
        hist, _ = make_task(B_BATCH, t_hist, 8, hist_seed, dev, alpha)
    if hist is not None:
        t_hist = hist.shape[1]  # **外部历史的长度说了算**
    # **batch 必须跟着历史走** —— 写死 32 时外部给 8 条历史会形状不匹配
    B = hist.shape[0] if hist is not None else B_BATCH
    if v_start is not None:
        # **跨纪元延续**（`--carry-state`）：上一纪元的末态就是这一纪元的初值。
        # ⇒ 她的一生从"一串独立模拟"变成**一条轨迹**。形状必须对齐 (B, N)。
        v = v_start.to(dev).clone()
        if v.shape != (B, N):
            v = torch.zeros((B, N), device=dev)
    elif v_init == "randn":
        _gv = torch.Generator().manual_seed(seed + 7717)
        v = (torch.randn((B, N), generator=_gv) * 0.25).to(dev)
    else:
        v = torch.zeros((B, N), device=dev)
    z = torch.zeros((B, N), device=dev)
    _abase = None  # 自适应基线的慢均值（B 方案）；`adapt_base=0` 时恒为 None
    # 复值路径的第二个分量；omega=None 时全是 None，下面每个分支都不会进。
    # **守卫写在分支外面**：写在 `if omega is not None:` 里面时 `_cwx` 已被赋值，
    # 条件恒假——这个 bug 是反例测试抓出来的（tests/test_complex_guards.py）。
    if input_phase is not None and omega is None:
        raise SystemExit("[input_phase] 需要 omega——实值引擎没有 y 分量")
    if int(field_phase) and omega is None:
        raise SystemExit("[field_phase] 需要 omega——实值引擎没有相位可取")
    if float(theta) <= 0.0:
        raise SystemExit("[theta] 必须 > 0（发放判据里要除以它）")
    if int(inverse_phase) and omega is None:
        raise SystemExit("[complex] inverse_phase 需要 omega——实值引擎没有相位可逆")
    _cwx = _swx = w = pxs = pys = None
    if omega is not None:
        _om = torch.as_tensor(omega, dtype=torch.float32, device=dev).reshape(-1)
        _cwx, _swx = torch.cos(_om), torch.sin(_om)
        w = (
            torch.zeros((B, N), device=dev)
            if w_start is None or tuple(w_start.shape) != (B, N)
            else w_start.to(dev).clone()
        )  # 换档后尺寸不符 ⇒ 重置（2026-11-27）
        pxs = torch.zeros((B, N), device=dev)
        pys = torch.zeros((B, N), device=dev)
    # **逆元装置的相位分支**（设计 §5，默认关）：
    # 用她自己脉冲相量的滑动平均估计每个神经元的系统性相位 φ_i，输入按 e^{-iφ_i} 反向转。
    # φ≡0 时 cos=1、sin=0 ⇒ 注入恰好为 0，与不开**逐位相同**（IR-0）。
    _gpx, _gpy = 1.0, 0.0
    _use_phase = int(inverse_phase) in (2, 3, 4, 5)
    _zema = torch.zeros(N, dtype=torch.complex64, device=dev) if int(inverse_phase) == 2 else None
    ref = torch.zeros((B, N), device=dev)
    # 池级疲劳状态 (B, K)：只有开启实体机制时才更新（默认不出现 ⇒ 旧行为不变）
    fat = torch.zeros((B, K), device=dev)
    # **逆元装置**的四件之一：逐神经元增益。它是**状态**，不是参数 ⇒ 必须能存档、能接回。
    gain = torch.ones(N, device=dev) if gain_start is None else gain_start.to(dev).clone()
    if gain.shape != (N,):
        gain = torch.ones(N, device=dev)  # 换档后形状不符 ⇒ 按新档重建
    # **资格痕迹**：`tau>0` 时启用，跨历史期与自发期累积 ——
    # 后果发生在自发期时，按"最近谁一起放电"结算，而不是按"此刻"。
    tr = torch.zeros_like(wrec) if stdp_trace_tau > 0.0 else None
    # **抑制性亚群（PING 的前提）**：一部分神经元收反相输入、并对下游反相投递。
    if inh_frac > 0.0:
        _g = torch.Generator(device=w_in.device).manual_seed(seed + 991)
        _mask = torch.rand(w_in.shape[1], generator=_g, device=w_in.device) < float(inh_frac)
        _sign_in = torch.where(_mask, -1.0, 1.0)
        w_in = w_in * _sign_in.unsqueeze(0)
        _sign_pre = torch.where(_mask[pre], -1.0, 1.0)
        wrec = wrec * _sign_pre
    # **延迟负反馈**：保留最近 `delay` 步的发放，用来做延迟项。
    _z_hist: list = []
    _r_hist: list = []  # 群体发放率历史（陷波用，长度 = lag+2）
    _thr_x = torch.zeros_like(v) if ref_mode == 1 else None  # 阈值动力学：额外阈值
    _v_slow = None  # 她自己的慢态（EMA），自模型回拉的参考
    _g_slow = None  # 胶质的慢增益状态（G1）：逐神经元的发放 EMA

    def _glia_factor(z_now: torch.Tensor) -> torch.Tensor:
        """胶质的乘性因子（只给**兴奋性输入**用）。

        2026-11-26 实测两点：①把它乘在**总电流**上是错的——电流有负项，
        乘 <1 反而削弱抑制（发放 0.174→0.192）；②膜是积分器（α=0.95 ⇒ v≈20·I），
        固定增益对超过阈值十几倍的驱动没有权威性。所以它只调兴奋性释放，
        目标设为 >0 时按"自己的慢发放/目标 − 1"回拉。
        """
        nonlocal _g_slow
        if _g_slow is None:
            _g_slow = torch.zeros_like(z_now)
        else:
            _g_slow = _g_slow + (z_now - _g_slow) / max(float(glia_tau), 1.0)
        if glia_target > 0.0:
            # **稳态式**：高于目标压、低于目标**提**（星形胶质也会增强传递，D-丝氨酸/谷氨酸）。
            # 上限 2.0 防正反馈失控；目标=0（固定增益）时仍然只压不提。
            _ratio = (_g_slow / float(glia_target)).clamp(0.0, 20.0)
            return (1.0 - float(glia_gain) * (_ratio - 1.0)).clamp(min=0.05, max=2.0)
        return (1.0 - float(glia_gain) * _g_slow.clamp(0.0, 1.0)).clamp(min=0.05)

    _dg = torch.Generator(device=dev).manual_seed(seed + 1231)  # 白噪驱动专用
    f_i = torch.full((N,), f_target, device=dev)  # law=genome 稳态参照
    f_run = f_target  # law=genome 稳态参照

    # **逆元 I-1**（2026-11-25）：主模态去相关——只压"偏离"里最强的几个方向，不碰共模。
    _inv_on = float(inverse_beta) > 0.0
    _inv_dirs = None
    _inv_lam = None
    _inv_mu = None
    _inv_buf: list = []
    _inv_n = 0
    _inv_res = None  # 本步被压掉的部分（I-2 用它做可塑性）
    _inv_w = max(8, int(inverse_window))
    _inv_every = max(1, int(inverse_every))

    def _inv_apply(t_now, vv):
        """每步对状态做功：把偏离的**主方向**按 λ_min/λ_j 收缩。β=0 时整段不执行。"""
        nonlocal _inv_dirs, _inv_lam, _inv_mu, _inv_n, _inv_res
        if not _inv_on:
            return vv

        _inv_buf.append(vv.detach().clone())
        if len(_inv_buf) > _inv_w:
            _inv_buf.pop(0)
        _inv_n += 1
        if _inv_n % _inv_every == 0 and len(_inv_buf) >= 8:
            V = torch.stack(_inv_buf[-_inv_w:])  # (W, B, N)
            V2 = V.reshape(-1, V.shape[-1])
            mu = V2.mean(0, keepdim=True)
            Dm = V2 - mu
            try:
                _u, _sv, _vh = torch.linalg.svd(Dm, full_matrices=False)
                m = min(int(inverse_modes), _vh.shape[0])
                _inv_dirs = _vh[:m]
                _inv_lam = (_sv[:m] ** 2) / max(1, Dm.shape[0])
                _inv_mu = mu
            except Exception:
                return vv
        if _inv_dirs is None:
            return vv
        dev = vv - _inv_mu
        _dev_before = dev
        lam_min = float(_inv_lam.min())
        for j in range(_inv_dirs.shape[0]):
            u = _inv_dirs[j]
            shrink = float(inverse_beta) * max(0.0, 1.0 - lam_min / max(float(_inv_lam[j]), 1e-12))
            c = (dev @ u).unsqueeze(1)
            dev = dev - shrink * c * u.unsqueeze(0)
        _inv_res = _dev_before - dev
        if _inv_n == 1:  # 本次 run_spont 的第一步：清空上一个体的诊断
            INV_DIAG["res"] = None
            INV_DIAG["dev"] = None
            INV_DIAG["n"] = 0
        _rd = _inv_res.abs().mean()
        _dd = _dev_before.abs().mean()
        INV_DIAG["res"] = _rd if INV_DIAG["res"] is None else INV_DIAG["res"] + _rd
        INV_DIAG["dev"] = _dd if INV_DIAG["dev"] is None else INV_DIAG["dev"] + _dd
        INV_DIAG["n"] += 1
        return _inv_mu + dev

    snaps_in: list = []  # law=instrument 输入期记录（`record_phase=input`）
    t = 0  # `t_hist == 0` 时历史循环不执行，但自发期仍会读它（既有缺口）
    for t in range(t_hist):
        if _cwx is None:
            rec = torch.zeros_like(z)
            for j in range(pre.shape[1]):
                rec = rec + z[:, pre[:, j]] * wrec[:, j].unsqueeze(0)
            if _tgt_keep is not None:
                rec = rec * _tgt_keep.unsqueeze(0)
        else:
            rec = torch.zeros_like(z)
            rec_y = torch.zeros_like(z)
            for j in range(pre.shape[1]):
                rec = rec + pxs[:, pre[:, j]] * wrec[:, j].unsqueeze(0)
                rec_y = rec_y + pys[:, pre[:, j]] * wrec[:, j].unsqueeze(0)
            if _tgt_keep is not None:
                rec = rec * _tgt_keep.unsqueeze(0)
                rec_y = rec_y * _tgt_keep.unsqueeze(0)
        phk = z @ onehot
        if pool_fat > 0.0 or pool_cross > 0.0:
            fat = pool_fat_rho * fat + (1.0 - pool_fat_rho) * phk
        # **共模只由快层决定**：慢层不进阈值体系（I-5）。`_n_slow=0` 时逐位等于 `phk.mean()`
        phi_g = z[:, _n_slow:].mean() if _n_slow > 0 else phk.mean()
        if eta_hist >= 0.0 and gain_route == "all":
            rec = rec * gain.unsqueeze(0)  # 增益乘**总**输入，不止 w_in
            if _cwx is not None:
                rec_y = rec_y * gain.unsqueeze(0)
        # **全局与局部可以同时存在**：全局给长程相干，局部给空间分化
        # **索引优先**（2026-11-28）：统一走索引之后 `fmat` 永远是 None，
        # 而 `near_idx` 才是有值的那一个——旧写法会悄悄退回标量 phi_g。
        loc = (
            z[:, near_idx].mean(2)
            if near_idx is not None
            else (phi_g if fmat is None else z @ fmat)
        )
        # **状态门控**（用户 2026-11-17）：两种场按当前活动交替，不静态混合。
        # 高活动 ⇒ λ→1 ⇒ 走局部；低活动 ⇒ λ→0 ⇒ 走全局。
        # **激素：自己的释放/清除动力学**（不是固定乘性系数）
        if hormone_sweep > 0.0:
            # **自主节律**：锯齿波扫过两个 regime。
            # 用 φ 做门控必然锁死（两个 regime 的发放范围不相交），
            # 交替必须有独立于被切换对象的节律源。
            horm = horm + 1.0 / hormone_sweep
            if horm > 1.0:
                horm = 0.0
            horm = 2.0 * horm - 1.0  # 映射到 [-1, 1]
        elif hormone_tau > 0.0:
            horm += ((float(phi_g) - 0.09) - horm) / hormone_tau
            horm = min(max(horm, -1.0), 1.0)
        w_g, w_l = 1.0, 1.0  # **不开门控时两场各自全额**（向后兼容）
        if amp_gate > 0.0:
            import math as _m

            th = amp_gate * (float(phi_g) - 0.08)
            ag, al = ag * _m.cos(th) - al * _m.sin(th), ag * _m.sin(th) + al * _m.cos(th)
            w_g, w_l = ag * ag, al * al
        elif gate_w > 0.0:
            # **施密特触发**：阈值随 λ 自己移动 ⇒ λ 高时阈值升高（压低 λ）、
            # λ 低时阈值降低（抬高 λ）⇒ 产生弛豫振荡，而不是收敛到不动点。
            # **级联**：激素移动门控阈值 ⇒ 门控在激素设定的语境里工作
            phi0_eff = gate_phi0 + gate_hyst * (2.0 * lam - 1.0) + hormone_shift * horm
            lam_t = min(max((float(phi_g) - phi0_eff) / gate_w, 0.0), 1.0)
            lam = lam + (lam_t - lam) / gate_tau if gate_tau > 0.0 else lam_t
            if stoch_hold > 0 and (t % stoch_hold == 0):
                # Born 规则采样：p 由当前活动给出，但**结果由随机数决定** ⇒ 不会锁死在饱和值
                u = float(torch.rand(1, generator=_sg))
                lam_s = 1.0 if u < lam_t else 0.0
            if stoch_hold > 0:
                lam = lam_s
            w_g, w_l = 1.0 - lam, lam
        # k 个正交方向各自取投影再回投；`_P=None` 时退回标量场。
        # **幅度对齐**：随机方向的逐神经元 RMS 比"全体同加一个标量"小 √N 倍；
        # 不归到同一幅度就测成了"没有场"（实测直接掉到秩 1）。这里把 RMS 钉到 |phi_g|，
        # 于是 k 之间只差**秩**，不差**大小**。
        # 共模 + (k−1) 个额外正交方向；`_P=None` ⇒ 只有共模，逐位不变
        _fld = (
            phi_g + float(field_mode_gain) * ((z @ _P.T).mean(0) @ _P) if _P is not None else phi_g
        )
        if str(field_scope) == "pool" and K > 1:
            # **裂脑类比**：切掉跨池共模，只留每个池自己的共模；局部场完全不动。
            # phk 是 (B, K) 的逐池发放/活动，pid 把每个神经元映射回自己的池。
            _fld = phk[:, pid]
        _inp = w_in[hist[:, t]] * gain.unsqueeze(0)
        # **AMEND-24**：mode 2 时局部场整个换成复数版（实部替代 loc，虚部进 y）。
        _loc_c = None
        if int(field_phase) == 2:
            _pcx0 = torch.complex(pxs, pys)
            _loc_c = (
                _pcx0.mean()
                if fmat is None
                else (
                    _pcx0[:, near_idx].mean(2)
                    if near_idx is not None
                    else _pcx0 @ (_fmat_c if _fmat_c is not None else fmat.to(_pcx0.dtype))
                )
            )
        _loc_eff = _loc_c.real if _loc_c is not None else loc
        _loc_k = float(g_local) * w_l * max(1.0 - hormone_gain * horm, 0.0) * (f_run / f_target)
        # **相位输入**（AMEND-25）：把驱动转成 |I|·e^{iθ}
        _dph = None if input_phase is None else input_phase[:, t].unsqueeze(1)
        _syn = w_in[hist[:, t]] * gain.unsqueeze(0)
        _gf = _glia_factor(z) if glia_gain > 0.0 else None
        if _gf is not None:
            if int(glia_mode) == 2:
                # **K⁺ 缓冲**：提高膜电导 ⇒ leak 变大（α 变小）⇒ v_ss = I/(1−α) 的分母变大
                leak = (leak * _gf).clamp(max=0.999)
            elif int(glia_mode) == 3:
                rec = rec * _gf
            else:
                _syn = _syn * _gf
        cur = (
            _syn
            - g_field * w_g * max(1.0 + hormone_gain * horm, 0.0) * (f_run / f_target) * _fld
            - _loc_k * _loc_eff
        )
        if _n_slow > 0 and float(slow_bias) != 0.0:
            cur = cur.clone()
            cur[:, :_n_slow] = cur[:, :_n_slow] + float(slow_bias)
        if g_inh != 0.0:
            cur = cur + g_inh * (phk[:, pid] - phk.mean(1, keepdim=True))
        if pool_fat > 0.0:
            # **自疲劳**：当前主导的池越活跃，越把自己的输入压低（主导会衰减）
            cur = cur - pool_fat * fat[:, pid]
        if pool_cross > 0.0:
            # **相互抑制**：减掉"其他池的疲劳总和" ⇒ 赢家被其余实体联手推翻
            cur = cur - pool_cross * (fat.sum(1, keepdim=True) - fat)[:, pid]
        if pool_own > 0.0:
            # **各自的场**：全局场 `g_field·phi_g` 把所有池绑在一起（同步器）；
            # 这一项给每个池自己的负反馈，让实体能独立呼吸。
            cur = cur - pool_own * phk[:, pid]
        if float(inh_gain) > 0.0:
            # **I-3**：`r_inh` 是池级活动的低通（滞后），再按池投递回去。
            _r_inh = (1.0 - _inh_a) * _r_inh + _inh_a * phk
            cur = cur - float(inh_gain) * _r_inh[:, pid]
        if cur_add is not None:
            cur = cur + cur_add  # 外置机体的驱动（器 119）；默认 None ⇒ 旧行为
        if cur_add_seq is not None:
            cur = cur + cur_add_seq[:, :, t]
        if basin_depth > 0.0:
            # **器 113 多井**：井数由基因组给；默认 0 ⇒ 旧行为逐位不变
            cur = cur - basin_depth * sinf_poly(math.pi * basins * v)
        # **任意外部驱动**（2026-11-22）：`drive_signal[t]` 是一个标量电流偏移，
        # 广播到所有神经元；默认 None ⇒ 这一整块不执行、旧路径逐位相同。
        if drive_signal is not None and int(t) < drive_signal.shape[0]:
            cur = cur + float(drive_signal[int(t)])
        if drive_amp > 0.0 and drive_noise:
            # **负对照**：同幅度白噪——如果它也"有效"，说明不是频率在起作用。
            cur = cur + float(drive_amp) * torch.randn(cur.shape, generator=_dg, device=cur.device)
        elif drive_amp > 0.0 and drive_freq > 0.0:
            # **唤醒音**（2026-11-20）：一个频率可选的外部扰动。
            # 生物上低频/高频都能把人从睡眠里叫起来——**关键在频率，不只是幅度**。
            cur = cur + float(drive_amp) * math.sin(
                2.0 * math.pi * float(drive_freq) * float(t) + float(drive_phase)
            )
        if counter_mode == 3 and len(_r_hist) > int(counter_lag) + 1:
            # **逆元场·频域陷波**（L-11 / B 案）：抵消**周期 = lag+1** 的集体模式。
            # lag=1 是旧的周期 2；若她的钟是周期 3（f=0.334），就该用 lag=2/3 对准。
            _lg = max(1, int(counter_lag))
            cur = cur - float(counter_gain) * (_r_hist[-_lg] - _r_hist[-_lg - 1])
        if counter_mode == 4 and _v_slow is not None:
            # **逆元场·慢态回拉**（C 案）：把她拉向**自己的慢态**（EMA）。
            # 参考是她自己，不是外物（L-11）；作用是把快速偏离按 a 压回去。
            v = v + float(counter_gain) * (_v_slow - v)
        if conv_gain != 0.0 and conv_radius > 0:
            # **卷积场**（2026-11-21）：在环面上对发放做高斯平滑，得到**局部**活动场。
            # `conv_gain < 0` 时是**空间高通**：`cur += g·(z − smooth)`，
            # 只压局部同步，**全局驱动原样保留**——这正是 C1（减全局均值）做不到的。
            _side = round(math.sqrt(z.shape[1]))
            if _side * _side == z.shape[1]:
                _r = max(1, int(conv_radius))
                _ax = torch.arange(-_r, _r + 1, device=z.device).float()
                _k = torch.exp(-(_ax**2) / (2.0 * (_r / 2.0) ** 2))
                _k = _k / _k.sum()
                _kb = (_k[:, None] * _k[None, :]).view(1, 1, 2 * _r + 1, 2 * _r + 1)
                _zz = z.view(z.shape[0], 1, _side, _side)
                _sm = F.conv2d(F.pad(_zz, (_r, _r, _r, _r), mode="circular"), _kb).view(
                    z.shape[0], -1
                )
                cur = cur + float(conv_gain) * (z - _sm)
        if common_bias != 0.0:
            # **外来驱动**：均匀加到每个神经元 ⇒ 只加共模，不加任何结构。
            # 放在相消/衰减之前，两臂看到的是同一股驱动。
            cur = cur + float(common_bias)
        if counter_mode == 2:
            # **逆元场·共模消除**（L-11）：把她**自己的共模输入**减掉，只留差分部分。
            # 秩 1 的驱动（所有神经元同一个 token）会让群体完全锁相——
            # 这一项就是对着它来的：参考锚在她自己的群体活动上，不是外物。
            cur = cur - cur.mean(dim=1, keepdim=True)
        if adapt_base > 0.0:
            # **B 方案**：驱动减慢均值 ⇒ 常数驱动不产生持续电流，输入只以"变化"的形式进入。
            # 首次以当前 cur 为基线（否则第一步会看到一个巨大的负跳变）。
            if _abase is None:
                _abase = cur.detach().clone()
            else:
                _abase = (1.0 - adapt_base) * _abase + adapt_base * cur.detach()
            cur = cur - _abase
        if _cwx is None:
            if int(liquid_mode) == 3 and float(liquid_kappa) > 0.0:
                # **按池自适应 τ**（2026-11-25，唯一没被文献覆盖的组合）：
                # 目标不是"输入大小"，而是**池的发放与目标的差**——
                # 太快的池加快漏电（压回去），太慢的池放慢（攒得起）。
                _ratio = (phk - float(liquid_target)) / max(float(liquid_target), 1e-6)
                # 符号约定：**发得少的池要"变慢"（leak_eff 更大、攒得上）**，
                # 发得多的池要"变快"。ratio = (rate−target)/target ⇒ scale = 1 − κ·ratio。
                _sc = (1.0 - float(liquid_kappa) * _ratio).clamp(0.5, 2.0)
                _lk = (leak.unsqueeze(0) * _sc[:, pid]).clamp(max=0.999)
                nv = _lk * v + cur + rec - z * float(reset_coupling)
            elif float(liquid_tau) != 0.0:
                # **LNN 的液态时间常数**（2026-11-25）：τ_i(t) = τ_i · exp(−η|cur_i|)
                # ⇒ leak_eff = 1 − (1 − leak) · exp(η|cur|)。η=0 时整段不执行 ⇒ 逐位不变。
                # 指数要**夹住**：|cur| 可以很大，不夹会把 leak 推到负值 ⇒ 膜电位爆炸。
                # 夹到 4 ⇒ τ_eff ∈ [τ/4, τ]，即"输入大时最多快 4 倍"，与 LTC 的有界形式一致。
                if int(liquid_mode) == 2:
                    # **完整 LTC**（Hasani 2021）：dx/dt = −[1/τ + f]·x + f·A，
                    # f = σ(η·I + b)。离散成 leak_eff = leak − f，另加 f·A 的驱动项。
                    _f = torch.sigmoid(float(liquid_tau) * cur + float(liquid_bias))
                    _f = _f.clamp(max=leak)  # 保证 leak_eff ≥ 0（否则 v 会发散）
                    _lk = leak - _f
                    _add = _f * float(liquid_A)
                else:
                    _e = torch.exp(float(liquid_tau) * cur.abs()).clamp(min=1.0, max=4.0)
                    _lk = (
                        1.0 - (1.0 - leak) / _e
                        if int(liquid_mode) == 1
                        else 1.0 - (1.0 - leak) * _e
                    )
                    _add = 0.0
                nv = _lk * v + cur + rec - z * float(reset_coupling) + _add
            else:
                nv = leak * v + cur + rec - z * float(reset_coupling)
        else:
            # **按池 τ 在复值路径上一直没生效**（2026-12-01 查实）：这一支原来写的是裸
            # `leak`，而实值分支写的是 `_lk` ⇒ `liquid_mode=3` 对复值配置是**死代码**
            # （她的 `omega` 非零，所以 `pool_tau_kappa=0.0838` 在她身上从未生效）。
            # `liquid_complex=1` 是**显式的反事实臂**；默认 0 ⇒ 与历史逐位相同。
            if int(liquid_complex) and int(liquid_mode) == 3 and float(liquid_kappa) > 0.0:
                _ratio_c = (phk - float(liquid_target)) / max(float(liquid_target), 1e-6)
                _sc_c = (1.0 - float(liquid_kappa) * _ratio_c).clamp(0.5, 2.0)
                _lk_c = (leak.unsqueeze(0) * _sc_c[:, pid]).clamp(max=0.999)
            else:
                _lk_c = leak
            nw = _lk_c * (_swx * v + _cwx * w) + rec_y - pys * float(reset_coupling) + _inp * _gpy
            nv = (
                _lk_c * (_cwx * v - _swx * w)
                + cur
                + rec
                - pxs * float(reset_coupling)
                + _inp * (_gpx - 1.0)
            )
            # **相位感知的场**（AMEND-23）：只把**虚部**加进 y。
            # 实部已经在 `cur` 的标量场里以 `mean|p|` 的形式存在；
            # 这里隔离的是"共同相位/相位梯度"这一个自由度，正好对应 P1/P2。
            if int(field_phase) == 1:
                _pm = torch.complex(pxs, pys).mean()
                nw = nw - float(g_field) * _pm.imag
            elif int(field_phase) == 2 and _loc_c is not None:
                nw = nw - _loc_k * _loc_c.imag
            # **相位输入**（AMEND-25）：驱动从实数换成 |I|·e^{iθ}，用"加差值"实现
            # ⇒ θ=0 时 cos−1=0、sin=0 ⇒ **逐位不变**。
            if _dph is not None:
                nv = nv + _inp * (torch.cos(_dph) - 1.0)
                nw = nw + _inp * torch.sin(_dph)
        if law:
            # **她的更新律项**（`--dyn-law 1`）：`nv += Σ αᵢ·gᵢ(v, cur)`。
            # 默认 `law=None` 时**这一整块不执行** ⇒ 旧路径逐位相同。
            # 每一项都带固定尺度（sq/cub ×0.1），免得系数一上调就炸。
            _lt = None
            for _k, _a in law.items():
                if _k == "tanh":
                    _term = tanhf_poly(nv)
                elif _k == "sq":
                    _term = 0.1 * nv * nv
                elif _k == "cub":
                    _term = -0.1 * nv * nv * nv
                elif _k == "drive2":
                    _term = tanhf_poly(cur) ** 2
                elif _k == "bias":
                    _term = torch.ones_like(nv)
                else:
                    continue
                _lt = _a * _term if _lt is None else _lt + _a * _term
            if _lt is not None:
                nv = torch.clamp(nv + _lt, -50.0, 50.0)
        if law_expr is not None:
            # **她改的方程**（L4）：表达式已过 `ast_sandbox` 白名单。
            # 失败**不炸**——记一次，避免一条坏式子把整条命杀掉。
            try:
                _le = law_expr(
                    {
                        "v": nv,
                        "cur": cur,
                        "drive": cur,
                        "z": z,
                        "t": float(t),
                        "theta": 0.5,
                        "dt": 1.0,
                    }
                )
                if _le is not None:
                    nv = torch.clamp(nv + _le, -50.0, 50.0)
            except Exception:
                if law_expr_stats is not None:
                    law_expr_stats["fail"] = int(law_expr_stats.get("fail", 0)) + 1
            else:
                if law_expr_stats is not None:
                    law_expr_stats["ok"] = int(law_expr_stats.get("ok", 0)) + 1
        if noise_sigma > 0.0:
            # **底噪**：绝对单位；默认 0 时这一行不存在 ⇒ 旧行为逐位不变。
            nv = nv + noise_sigma * torch.randn(nv.shape, generator=_ng, device=nv.device)
        if delay > 0 and len(_z_hist) >= int(delay):
            nv = nv - float(delay_gain) * _z_hist[-int(delay)]
        # **RPLIF 式**（ref_mode=1）：发放后抬高阈值、按 thr_decay 回落——连续且依赖活动。
        fresh = (
            (nv > (float(theta) + _thr_x)).float()
            if ref_mode == 1
            else ((nv - float(theta)) / float(theta) > 0).float()
        )
        nz = torch.where(ref > 0, torch.zeros_like(fresh), fresh) * alive
        if _cwx is not None:
            _mag = (
                torch.sqrt(nv * nv + nw * nw).clamp(min=1e-9)
                if int(phasor_norm) == 0
                else nv.abs().clamp(min=1e-9)
            )
            pxs = nv / _mag * nz
            pys = nw / _mag * nz
            if debug_trace_p is not None:
                debug_trace_p.append((pxs.detach().clone(), pys.detach().clone()))
            if _use_phase:
                if int(inverse_phase) == 5:
                    # **mode 5（2026-11-25，IR-3）：只动池间相对相位**。
                    # φ_k = arg⟨v+iw⟩_k；δ_k = α(φ_k − φ̄)；按 e^{-iδ_k} 旋。
                    # α=0 ⇒ 全部 δ=0 ⇒ e^0−1=0 ⇒ **与不开逐位相同**（IR-3-3 的守卫）。
                    _pc5 = torch.complex(v, w) @ onehot.to(torch.complex64)  # (B,K) 每池平均相量
                    _ang = torch.angle(_pc5)  # (B,K)
                    _bar = torch.angle(
                        torch.complex(torch.cos(_ang), torch.sin(_ang)).mean(1, keepdim=True)
                    )  # (B,1) 圆均值
                    _d = (_ang - _bar) * float(phase_gain)  # (B,K)
                    if float(phase_clip) > 0.0:
                        # **夹住旋转幅度**（2026-11-25 第四改）：δ=π 时输入被整翻转 ⇒ 池被打哑。
                        # 夹到 δ_max 只"拧一下"，不翻转。
                        _d = _d.clamp(-float(phase_clip), float(phase_clip))
                    if float(phase_select) > 0.0:
                        # **只对相位落后的池施加**（2026-11-25 第三改）：差值小于阈值的池不动，
                        # 避免把已经对齐的池也拽一下（实测会把 R 压下去）。
                        _d = torch.where(_d.abs() >= float(phase_select), _d, torch.zeros_like(_d))
                    _c5, _s5 = torch.cos(_d), -torch.sin(_d)
                    _gpx, _gpy = _c5[:, pid], _s5[:, pid]  # (B,N)
                    if int(phase_compensate) == 1:
                        # **补偿**（2026-11-25 用户提案）：旋转后按 1/cos δ 放大，
                        # 让 `Re(inp·e^{-iδ})` 回到原值（对齐时精确；失配时是放大）。
                        # 这份"多出来的功"不在动力学里白给——调用方按 Σ|Δ| 记到端粒/账本上。
                        _k5 = 1.0 / _d.cos().clamp(min=0.25)  # (B,K)
                        _gpx = _gpx * _k5[:, pid]
                        _gpy = _gpy * _k5[:, pid]
                    if int(phase_axis) == 1:
                        # **只动虚部**（2026-11-25 第五改）：实部原样 ⇒ 驱动
                        # `Re(inp·e^{iθ})` 不被削，池不会因为旋转而失活。
                        _gpx = torch.ones_like(_gpx)
                elif int(inverse_phase) == 4:
                    # **mode 4（2026-11-24）：瞬时场相位**——直接取当前状态均值相量的相位，
                    # 不做脉冲 EMA（AMEND-15 怀疑 EMA 在锁相态上把 φ 抹平）。
                    _ph = torch.atan2(w.mean(), v.mean())
                    _gpx, _gpy = torch.cos(_ph), -torch.sin(_ph)
                else:
                    _pc = torch.complex(pxs, pys).mean(0)
                    if _zema is not None:
                        # mode 2：EMA（AMEND-15 怀疑它在锁相态上把 φ 抹平了）
                        _zema = 0.9 * _zema + 0.1 * _pc
                        _pc = _zema
                    _ph = torch.angle(_pc)
                    _gpx, _gpy = torch.cos(_ph), -torch.sin(_ph)
                if float(phase_gain) != 1.0:
                    # **幅度可调**：g=0 ⇒ 修正为零（与 `inverse_phase=0` 逐位同），g=1 ⇒ 现状
                    _gpx = 1.0 + float(phase_gain) * (_gpx - 1.0)
                    _gpy = float(phase_gain) * _gpy
        if ref_mode == 1:
            _thr_x = _thr_x * float(thr_decay) + float(thr_gain) * nz
        ref = torch.clamp(ref + float(refractory) * nz - float(ref_rho), 0.0, float(refractory))
        v, z = nv, nz
        if debug_trace is not None:
            debug_trace.append(v.detach().clone())
        if debug_trace_z is not None:
            debug_trace_z.append(z.detach().clone())
        v = _inv_apply(t, v)
        if float(inv_eta_n) > 0.0 and _inv_res is not None:
            # **I-2n（2026-11-25）**：两个因子各自按**本步幅度**归一 ⇒ 信号与活动强度解耦。
            # 预算见 design-i2-signal-budget.md：活体信号比探针小 ~190×（发放 36×、残差 5.4×），
            # 加 η 只会同等放大噪声；归一化才动信噪比。`inv_eta_n=0` 时整段不执行。
            _rn = _inv_res / _inv_res.abs().mean().clamp(min=1e-12)
            _zn = z / z.mean().clamp(min=1e-9)
            _d = (_rn.unsqueeze(2) * _zn[:, pre]).mean(0)
            wrec.add_(float(inv_eta_n) * _d).clamp_(min=0.0)
            wrec.mul_(1.2 / wrec.sum(1, keepdim=True).clamp(min=1e-9))
        elif float(inv_eta) > 0.0 and _inv_res is not None:
            # **I-2**：把"被压掉的那部分"通过 w_rec 写进机体（有界 + 同口径归一化）。
            _zp = z[:, pre]
            _d = (_inv_res.unsqueeze(2) * _zp).mean(0)
            wrec.add_(float(inv_eta) * _d).clamp_(min=0.0)
            wrec.mul_(1.2 / wrec.sum(1, keepdim=True).clamp(min=1e-9))
        if _cwx is not None:
            w = nw
        _r_hist.append(z.mean(dim=1, keepdim=True).detach().clone())
        if len(_r_hist) > 16:
            _r_hist.pop(0)
        _v_slow = v.detach().clone() if _v_slow is None else 0.99 * _v_slow + 0.01 * v.detach()
        if delay > 0:
            _z_hist.append(z)
            if len(_z_hist) > int(delay):
                _z_hist.pop(0)
        if record_phase == "input" and t >= t_hist - record_len:
            snaps_in.append(z)  # **输入期最后 record_len 步**：她还在被驱动时量
        if stdp_in > 0.0:
            # **输入可塑性**：`w_in` 原来是冻的 ⇒ 符号进身体的那条路所有人共用，
            # **符号不属于她**。这一条让 token 的投影向它唤起的活动靠拢 ——
            # 那正是"这个符号对我意味着什么"的生长点。
            tok = hist[:, t]
            cnt = torch.bincount(tok, minlength=w_in.shape[0]).float()
            acc = torch.zeros_like(w_in)
            acc.index_add_(0, tok, z)
            m = cnt > 0
            w_base[m] += stdp_in * (acc[m] / cnt[m].unsqueeze(1) - w_base[m])
        if stdp > 0.0:
            # STDP 原地改写 wrec —— 调用方传入同一张量即可跨阶段累积
            from scripts.m7_history import a_minus, a_plus

            e = a_plus * (nz.unsqueeze(2) * z[:, pre]).mean(0) - a_minus * (
                z.unsqueeze(2) * nz[:, pre]
            ).mean(0)
            if tr is not None:
                tr = stdp_trace_tau * tr + (1.0 - stdp_trace_tau) * e
                e = tr
            upd = (wrec + stdp * e).clamp(min=0.0)
            # **归一化是稳态突触缩放**：生物里是小时到天级，这里原来是**每毫秒**。
            # `stdp_norm_every=1` 与旧行为逐位相同。
            if stdp_norm_every > 0 and t % stdp_norm_every == 0:
                upd = upd * (1.2 / upd.sum(1, keepdim=True).clamp(min=1e-9))
            wrec.copy_(upd)
        if eta_hist >= 0.0:
            f_i = 0.9 * f_i + 0.1 * z.mean(0)
            if t % 4 == 3:
                gain = torch.clamp(gain * expf_poly(eta_hist * (f_target - f_i)), 0.2, 5.0)
        f_run = 0.9 * f_run + 0.1 * float(z.mean())

    if v0 is not None and tuple(v0.shape) == tuple(v.shape):
        v = v0.clone()  # 吸引子计数用：绕过历史，直接给初值
    elif v0 is not None:
        # **换档后旧初值尺寸不符**（2026-11-27）：丢掉它，用本纪元刚跑出来的 v。
        pass
    if v_add is not None:
        v = v + v_add  # 扰动（M10 用）：在输入停止的那一刻加

    rates = torch.zeros((B, N), device=dev)
    early = torch.zeros((B, N), device=dev)  # 自发期**前** T_LATE 步（Q-4 的"停没停"）
    snaps = []
    _gsum = 0.0  # 沉默守卫的窗口累加（不给 silence_guard 时不用）
    for step in range(t_spont):
        if _cwx is None:
            rec = torch.zeros_like(z)
            for j in range(pre.shape[1]):
                rec = rec + z[:, pre[:, j]] * wrec[:, j].unsqueeze(0)
            if _tgt_keep is not None:
                rec = rec * _tgt_keep.unsqueeze(0)
        else:
            rec = torch.zeros_like(z)
            rec_y = torch.zeros_like(z)
            for j in range(pre.shape[1]):
                rec = rec + pxs[:, pre[:, j]] * wrec[:, j].unsqueeze(0)
                rec_y = rec_y + pys[:, pre[:, j]] * wrec[:, j].unsqueeze(0)
            if _tgt_keep is not None:
                rec = rec * _tgt_keep.unsqueeze(0)
                rec_y = rec_y * _tgt_keep.unsqueeze(0)
        phk = z @ onehot
        if pool_fat > 0.0 or pool_cross > 0.0:
            fat = pool_fat_rho * fat + (1.0 - pool_fat_rho) * phk
        phi_g = z[:, _n_slow:].mean() if _n_slow > 0 else phk.mean()
        # **索引优先**（2026-11-28）：统一走索引之后 `fmat` 永远是 None，
        # 而 `near_idx` 才是有值的那一个——旧写法会悄悄退回标量 phi_g。
        loc = (
            z[:, near_idx].mean(2)
            if near_idx is not None
            else (phi_g if fmat is None else z @ fmat)
        )
        if hormone_sweep > 0.0:
            # **自主节律**：锯齿波扫过两个 regime。
            # 用 φ 做门控必然锁死（两个 regime 的发放范围不相交），
            # 交替必须有独立于被切换对象的节律源。
            horm = horm + 1.0 / hormone_sweep
            if horm > 1.0:
                horm = 0.0
            horm = 2.0 * horm - 1.0  # 映射到 [-1, 1]
        elif hormone_tau > 0.0:
            horm += ((float(phi_g) - 0.09) - horm) / hormone_tau
            horm = min(max(horm, -1.0), 1.0)
        w_g, w_l = 1.0, 1.0
        if amp_gate > 0.0:
            import math as _m

            th = amp_gate * (float(phi_g) - 0.08)
            ag, al = ag * _m.cos(th) - al * _m.sin(th), ag * _m.sin(th) + al * _m.cos(th)
            w_g, w_l = ag * ag, al * al
        elif gate_w > 0.0:
            # **施密特触发**：阈值随 λ 自己移动 ⇒ λ 高时阈值升高（压低 λ）、
            # λ 低时阈值降低（抬高 λ）⇒ 产生弛豫振荡，而不是收敛到不动点。
            # **级联**：激素移动门控阈值 ⇒ 门控在激素设定的语境里工作
            phi0_eff = gate_phi0 + gate_hyst * (2.0 * lam - 1.0) + hormone_shift * horm
            lam_t = min(max((float(phi_g) - phi0_eff) / gate_w, 0.0), 1.0)
            lam = lam + (lam_t - lam) / gate_tau if gate_tau > 0.0 else lam_t
            if stoch_hold > 0 and (step % stoch_hold == 0):
                # Born 规则采样：p 由当前活动给出，但**结果由随机数决定** ⇒ 不会锁死在饱和值
                u = float(torch.rand(1, generator=_sg))
                lam_s = 1.0 if u < lam_t else 0.0
            if stoch_hold > 0:
                lam = lam_s
            w_g, w_l = 1.0 - lam, lam
        # 共模 + (k−1) 个额外正交方向；`_P=None` ⇒ 只有共模，逐位不变
        _fld = (
            phi_g + float(field_mode_gain) * ((z @ _P.T).mean(0) @ _P) if _P is not None else phi_g
        )
        if str(field_scope) == "pool" and K > 1:
            # **裂脑类比**：切掉跨池共模，只留每个池自己的共模；局部场完全不动。
            # phk 是 (B, K) 的逐池发放/活动，pid 把每个神经元映射回自己的池。
            _fld = phk[:, pid]
        _inp = pace.unsqueeze(0)
        # **AMEND-24**：mode 2 时局部场整个换成复数版（实部替代 loc，虚部进 y）。
        _loc_c = None
        if int(field_phase) == 2:
            _pcx0 = torch.complex(pxs, pys)
            _loc_c = (
                _pcx0.mean()
                if fmat is None
                else (
                    _pcx0[:, near_idx].mean(2)
                    if near_idx is not None
                    else _pcx0 @ (_fmat_c if _fmat_c is not None else fmat.to(_pcx0.dtype))
                )
            )
        _loc_eff = _loc_c.real if _loc_c is not None else loc
        _loc_k = float(g_local) * w_l * max(1.0 - hormone_gain * horm, 0.0)
        _dph = None  # 自发期没有输入，也就没有输入相位
        _syn = pace.unsqueeze(0)
        _gf = _glia_factor(z) if glia_gain > 0.0 else None
        if _gf is not None:
            if int(glia_mode) == 2:
                leak = (leak * _gf).clamp(max=0.999)
            elif int(glia_mode) == 3:
                rec = rec * _gf
            else:
                _syn = _syn * _gf
        cur = _syn - g_field * w_g * max(1.0 + hormone_gain * horm, 0.0) * _fld - _loc_k * _loc_eff
        if _n_slow > 0 and float(slow_bias) != 0.0:
            cur = cur.clone()
            cur[:, :_n_slow] = cur[:, :_n_slow] + float(slow_bias)
        if eta_gain >= 0.0:
            cur = cur * gain.unsqueeze(0)
            if gain_route == "all":
                rec = rec * gain.unsqueeze(0)
                if _cwx is not None:
                    rec_y = rec_y * gain.unsqueeze(0)
        if g_inh != 0.0:
            cur = cur + g_inh * (phk[:, pid] - phk.mean(1, keepdim=True))
        if pool_fat > 0.0:
            # **自疲劳**：当前主导的池越活跃，越把自己的输入压低（主导会衰减）
            cur = cur - pool_fat * fat[:, pid]
        if pool_cross > 0.0:
            # **相互抑制**：减掉"其他池的疲劳总和" ⇒ 赢家被其余实体联手推翻
            cur = cur - pool_cross * (fat.sum(1, keepdim=True) - fat)[:, pid]
        if pool_own > 0.0:
            # **各自的场**：全局场 `g_field·phi_g` 把所有池绑在一起（同步器）；
            # 这一项给每个池自己的负反馈，让实体能独立呼吸。
            cur = cur - pool_own * phk[:, pid]
        if float(inh_gain) > 0.0:
            # **I-3**：`r_inh` 是池级活动的低通（滞后），再按池投递回去。
            _r_inh = (1.0 - _inh_a) * _r_inh + _inh_a * phk
            cur = cur - float(inh_gain) * _r_inh[:, pid]
        if cur_add is not None:
            cur = cur + cur_add  # 外置机体的驱动（器 119）；默认 None ⇒ 旧行为
        if cur_add_seq is not None:
            cur = cur + cur_add_seq[:, :, step]
        if basin_depth > 0.0:
            # **器 113 多井**：井数由基因组给；默认 0 ⇒ 旧行为逐位不变
            cur = cur - basin_depth * sinf_poly(math.pi * basins * v)
        # **任意外部驱动**（2026-11-22）：`drive_signal[step]` 是一个标量电流偏移，
        # 广播到所有神经元；默认 None ⇒ 这一整块不执行、旧路径逐位相同。
        if drive_signal is not None and int(step) < drive_signal.shape[0]:
            cur = cur + float(drive_signal[int(step)])
        if drive_amp > 0.0 and drive_noise:
            # **负对照**：同幅度白噪——如果它也"有效"，说明不是频率在起作用。
            cur = cur + float(drive_amp) * torch.randn(cur.shape, generator=_dg, device=cur.device)
        elif drive_amp > 0.0 and drive_freq > 0.0:
            # **唤醒音**（2026-11-20）：一个频率可选的外部扰动。
            # 生物上低频/高频都能把人从睡眠里叫起来——**关键在频率，不只是幅度**。
            cur = cur + float(drive_amp) * math.sin(
                2.0 * math.pi * float(drive_freq) * float(step) + float(drive_phase)
            )
        if counter_mode == 3 and len(_r_hist) > int(counter_lag) + 1:
            # **逆元场·频域陷波**（L-11 / B 案）：抵消**周期 = lag+1** 的集体模式。
            # lag=1 是旧的周期 2；若她的钟是周期 3（f=0.334），就该用 lag=2/3 对准。
            _lg = max(1, int(counter_lag))
            cur = cur - float(counter_gain) * (_r_hist[-_lg] - _r_hist[-_lg - 1])
        if counter_mode == 4 and _v_slow is not None:
            # **逆元场·慢态回拉**（C 案）：把她拉向**自己的慢态**（EMA）。
            # 参考是她自己，不是外物（L-11）；作用是把快速偏离按 a 压回去。
            v = v + float(counter_gain) * (_v_slow - v)
        if conv_gain != 0.0 and conv_radius > 0:
            # **卷积场**（2026-11-21）：在环面上对发放做高斯平滑，得到**局部**活动场。
            # `conv_gain < 0` 时是**空间高通**：`cur += g·(z − smooth)`，
            # 只压局部同步，**全局驱动原样保留**——这正是 C1（减全局均值）做不到的。
            _side = round(math.sqrt(z.shape[1]))
            if _side * _side == z.shape[1]:
                _r = max(1, int(conv_radius))
                _ax = torch.arange(-_r, _r + 1, device=z.device).float()
                _k = torch.exp(-(_ax**2) / (2.0 * (_r / 2.0) ** 2))
                _k = _k / _k.sum()
                _kb = (_k[:, None] * _k[None, :]).view(1, 1, 2 * _r + 1, 2 * _r + 1)
                _zz = z.view(z.shape[0], 1, _side, _side)
                _sm = F.conv2d(F.pad(_zz, (_r, _r, _r, _r), mode="circular"), _kb).view(
                    z.shape[0], -1
                )
                cur = cur + float(conv_gain) * (z - _sm)
        if common_bias != 0.0:
            # **外来驱动**：均匀加到每个神经元 ⇒ 只加共模，不加任何结构。
            # 放在相消/衰减之前，两臂看到的是同一股驱动。
            cur = cur + float(common_bias)
        if counter_mode == 2:
            # **逆元场·共模消除**（L-11）：把她**自己的共模输入**减掉，只留差分部分。
            # 秩 1 的驱动（所有神经元同一个 token）会让群体完全锁相——
            # 这一项就是对着它来的：参考锚在她自己的群体活动上，不是外物。
            cur = cur - cur.mean(dim=1, keepdim=True)
        if adapt_base > 0.0:
            # **B 方案**：驱动减慢均值 ⇒ 常数驱动不产生持续电流，输入只以"变化"的形式进入。
            # 首次以当前 cur 为基线（否则第一步会看到一个巨大的负跳变）。
            if _abase is None:
                _abase = cur.detach().clone()
            else:
                _abase = (1.0 - adapt_base) * _abase + adapt_base * cur.detach()
            cur = cur - _abase
        if _cwx is None:
            if int(liquid_mode) == 3 and float(liquid_kappa) > 0.0:
                # **按池自适应 τ**（2026-11-25，唯一没被文献覆盖的组合）：
                # 目标不是"输入大小"，而是**池的发放与目标的差**——
                # 太快的池加快漏电（压回去），太慢的池放慢（攒得起）。
                _ratio = (phk - float(liquid_target)) / max(float(liquid_target), 1e-6)
                # 符号约定：**发得少的池要"变慢"（leak_eff 更大、攒得上）**，
                # 发得多的池要"变快"。ratio = (rate−target)/target ⇒ scale = 1 − κ·ratio。
                _sc = (1.0 - float(liquid_kappa) * _ratio).clamp(0.5, 2.0)
                _lk = (leak.unsqueeze(0) * _sc[:, pid]).clamp(max=0.999)
                nv = _lk * v + cur + rec - z * float(reset_coupling)
            elif float(liquid_tau) != 0.0:
                # **LNN 的液态时间常数**（2026-11-25）：τ_i(t) = τ_i · exp(−η|cur_i|)
                # ⇒ leak_eff = 1 − (1 − leak) · exp(η|cur|)。η=0 时整段不执行 ⇒ 逐位不变。
                # 指数要**夹住**：|cur| 可以很大，不夹会把 leak 推到负值 ⇒ 膜电位爆炸。
                # 夹到 4 ⇒ τ_eff ∈ [τ/4, τ]，即"输入大时最多快 4 倍"，与 LTC 的有界形式一致。
                if int(liquid_mode) == 2:
                    # **完整 LTC**（Hasani 2021）：dx/dt = −[1/τ + f]·x + f·A，
                    # f = σ(η·I + b)。离散成 leak_eff = leak − f，另加 f·A 的驱动项。
                    _f = torch.sigmoid(float(liquid_tau) * cur + float(liquid_bias))
                    _f = _f.clamp(max=leak)  # 保证 leak_eff ≥ 0（否则 v 会发散）
                    _lk = leak - _f
                    _add = _f * float(liquid_A)
                else:
                    _e = torch.exp(float(liquid_tau) * cur.abs()).clamp(min=1.0, max=4.0)
                    _lk = (
                        1.0 - (1.0 - leak) / _e
                        if int(liquid_mode) == 1
                        else 1.0 - (1.0 - leak) * _e
                    )
                    _add = 0.0
                nv = _lk * v + cur + rec - z * float(reset_coupling) + _add
            else:
                nv = leak * v + cur + rec - z * float(reset_coupling)
        else:
            # **按池 τ 在复值路径上一直没生效**（2026-12-01 查实）：这一支原来写的是裸
            # `leak`，而实值分支写的是 `_lk` ⇒ `liquid_mode=3` 对复值配置是**死代码**
            # （她的 `omega` 非零，所以 `pool_tau_kappa=0.0838` 在她身上从未生效）。
            # `liquid_complex=1` 是**显式的反事实臂**；默认 0 ⇒ 与历史逐位相同。
            if int(liquid_complex) and int(liquid_mode) == 3 and float(liquid_kappa) > 0.0:
                _ratio_c = (phk - float(liquid_target)) / max(float(liquid_target), 1e-6)
                _sc_c = (1.0 - float(liquid_kappa) * _ratio_c).clamp(0.5, 2.0)
                _lk_c = (leak.unsqueeze(0) * _sc_c[:, pid]).clamp(max=0.999)
            else:
                _lk_c = leak
            nw = _lk_c * (_swx * v + _cwx * w) + rec_y - pys * float(reset_coupling) + _inp * _gpy
            nv = (
                _lk_c * (_cwx * v - _swx * w)
                + cur
                + rec
                - pxs * float(reset_coupling)
                + _inp * (_gpx - 1.0)
            )
            # **相位感知的场**（AMEND-23）：只把**虚部**加进 y。
            # 实部已经在 `cur` 的标量场里以 `mean|p|` 的形式存在；
            # 这里隔离的是"共同相位/相位梯度"这一个自由度，正好对应 P1/P2。
            if int(field_phase) == 1:
                _pm = torch.complex(pxs, pys).mean()
                nw = nw - float(g_field) * _pm.imag
            elif int(field_phase) == 2 and _loc_c is not None:
                nw = nw - _loc_k * _loc_c.imag
            # **相位输入**（AMEND-25）：驱动从实数换成 |I|·e^{iθ}，用"加差值"实现
            # ⇒ θ=0 时 cos−1=0、sin=0 ⇒ **逐位不变**。
            if _dph is not None:
                nv = nv + _inp * (torch.cos(_dph) - 1.0)
                nw = nw + _inp * torch.sin(_dph)
        if law:
            # **她的更新律项**（`--dyn-law 1`）：`nv += Σ αᵢ·gᵢ(v, cur)`。
            # 默认 `law=None` 时**这一整块不执行** ⇒ 旧路径逐位相同。
            # 每一项都带固定尺度（sq/cub ×0.1），免得系数一上调就炸。
            _lt = None
            for _k, _a in law.items():
                if _k == "tanh":
                    _term = tanhf_poly(nv)
                elif _k == "sq":
                    _term = 0.1 * nv * nv
                elif _k == "cub":
                    _term = -0.1 * nv * nv * nv
                elif _k == "drive2":
                    _term = tanhf_poly(cur) ** 2
                elif _k == "bias":
                    _term = torch.ones_like(nv)
                else:
                    continue
                _lt = _a * _term if _lt is None else _lt + _a * _term
            if _lt is not None:
                nv = torch.clamp(nv + _lt, -50.0, 50.0)
        if law_expr is not None:
            # **她改的方程**（L4）：表达式已过 `ast_sandbox` 白名单。
            # 失败**不炸**——记一次，避免一条坏式子把整条命杀掉。
            try:
                _le = law_expr(
                    {
                        "v": nv,
                        "cur": cur,
                        "drive": cur,
                        "z": z,
                        "t": float(step),
                        "theta": 0.5,
                        "dt": 1.0,
                    }
                )
                if _le is not None:
                    nv = torch.clamp(nv + _le, -50.0, 50.0)
            except Exception:
                if law_expr_stats is not None:
                    law_expr_stats["fail"] = int(law_expr_stats.get("fail", 0)) + 1
            else:
                if law_expr_stats is not None:
                    law_expr_stats["ok"] = int(law_expr_stats.get("ok", 0)) + 1
        if noise_sigma > 0.0:
            # **底噪**：绝对单位；默认 0 时这一行不存在 ⇒ 旧行为逐位不变。
            nv = nv + noise_sigma * torch.randn(nv.shape, generator=_ng, device=nv.device)
        if delay > 0 and len(_z_hist) >= int(delay):
            nv = nv - float(delay_gain) * _z_hist[-int(delay)]
        # **RPLIF 式**（ref_mode=1）：发放后抬高阈值、按 thr_decay 回落——连续且依赖活动。
        fresh = (
            (nv > (float(theta) + _thr_x)).float()
            if ref_mode == 1
            else ((nv - float(theta)) / float(theta) > 0).float()
        )
        nz = torch.where(ref > 0, torch.zeros_like(fresh), fresh) * alive
        if _cwx is not None:
            _mag = (
                torch.sqrt(nv * nv + nw * nw).clamp(min=1e-9)
                if int(phasor_norm) == 0
                else nv.abs().clamp(min=1e-9)
            )
            pxs = nv / _mag * nz
            pys = nw / _mag * nz
            if debug_trace_p is not None:
                debug_trace_p.append((pxs.detach().clone(), pys.detach().clone()))
            if _use_phase:
                if int(inverse_phase) == 5:
                    # **mode 5（2026-11-25，IR-3）：只动池间相对相位**。
                    # φ_k = arg⟨v+iw⟩_k；δ_k = α(φ_k − φ̄)；按 e^{-iδ_k} 旋。
                    # α=0 ⇒ 全部 δ=0 ⇒ e^0−1=0 ⇒ **与不开逐位相同**（IR-3-3 的守卫）。
                    _pc5 = torch.complex(v, w) @ onehot.to(torch.complex64)  # (B,K) 每池平均相量
                    _ang = torch.angle(_pc5)  # (B,K)
                    _bar = torch.angle(
                        torch.complex(torch.cos(_ang), torch.sin(_ang)).mean(1, keepdim=True)
                    )  # (B,1) 圆均值
                    _d = (_ang - _bar) * float(phase_gain)  # (B,K)
                    if float(phase_clip) > 0.0:
                        # **夹住旋转幅度**（2026-11-25 第四改）：δ=π 时输入被整翻转 ⇒ 池被打哑。
                        # 夹到 δ_max 只"拧一下"，不翻转。
                        _d = _d.clamp(-float(phase_clip), float(phase_clip))
                    if float(phase_select) > 0.0:
                        # **只对相位落后的池施加**（2026-11-25 第三改）：差值小于阈值的池不动，
                        # 避免把已经对齐的池也拽一下（实测会把 R 压下去）。
                        _d = torch.where(_d.abs() >= float(phase_select), _d, torch.zeros_like(_d))
                    _c5, _s5 = torch.cos(_d), -torch.sin(_d)
                    _gpx, _gpy = _c5[:, pid], _s5[:, pid]  # (B,N)
                    if int(phase_compensate) == 1:
                        # **补偿**（2026-11-25 用户提案）：旋转后按 1/cos δ 放大，
                        # 让 `Re(inp·e^{-iδ})` 回到原值（对齐时精确；失配时是放大）。
                        # 这份"多出来的功"不在动力学里白给——调用方按 Σ|Δ| 记到端粒/账本上。
                        _k5 = 1.0 / _d.cos().clamp(min=0.25)  # (B,K)
                        _gpx = _gpx * _k5[:, pid]
                        _gpy = _gpy * _k5[:, pid]
                    if int(phase_axis) == 1:
                        # **只动虚部**（2026-11-25 第五改）：实部原样 ⇒ 驱动
                        # `Re(inp·e^{iθ})` 不被削，池不会因为旋转而失活。
                        _gpx = torch.ones_like(_gpx)
                elif int(inverse_phase) == 4:
                    # **mode 4（2026-11-24）：瞬时场相位**——直接取当前状态均值相量的相位，
                    # 不做脉冲 EMA（AMEND-15 怀疑 EMA 在锁相态上把 φ 抹平）。
                    _ph = torch.atan2(w.mean(), v.mean())
                    _gpx, _gpy = torch.cos(_ph), -torch.sin(_ph)
                else:
                    _pc = torch.complex(pxs, pys).mean(0)
                    if _zema is not None:
                        # mode 2：EMA（AMEND-15 怀疑它在锁相态上把 φ 抹平了）
                        _zema = 0.9 * _zema + 0.1 * _pc
                        _pc = _zema
                    _ph = torch.angle(_pc)
                    _gpx, _gpy = torch.cos(_ph), -torch.sin(_ph)
                if float(phase_gain) != 1.0:
                    # **幅度可调**：g=0 ⇒ 修正为零（与 `inverse_phase=0` 逐位同），g=1 ⇒ 现状
                    _gpx = 1.0 + float(phase_gain) * (_gpx - 1.0)
                    _gpy = float(phase_gain) * _gpy
        if stdp_spont and stdp > 0.0:
            # **自发期也要可塑性**：原来 STDP 只在历史期跑，而"后果"发生在自发期
            # ⇒ **后果对权重没有直接通道**。默认关 ⇒ 旧行为逐位不变。
            from scripts.m7_history import a_minus as _am
            from scripts.m7_history import a_plus as _ap

            es = _ap * (nz.unsqueeze(2) * z[:, pre]).mean(0) - _am * (
                z.unsqueeze(2) * nz[:, pre]
            ).mean(0)
            if tr is not None:
                tr = stdp_trace_tau * tr + (1.0 - stdp_trace_tau) * es
                es = tr
            upd = (wrec + stdp * es).clamp(min=0.0)
            if stdp_norm_every > 0 and step % stdp_norm_every == 0:
                upd = upd * (1.2 / upd.sum(1, keepdim=True).clamp(min=1e-9))
            wrec.copy_(upd)
        if ref_mode == 1:
            _thr_x = _thr_x * float(thr_decay) + float(thr_gain) * nz
        ref = torch.clamp(ref + float(refractory) * nz - float(ref_rho), 0.0, float(refractory))
        v, z = nv, nz
        if debug_trace is not None:
            debug_trace.append(v.detach().clone())
        if debug_trace_z is not None:
            debug_trace_z.append(z.detach().clone())
        v = _inv_apply(t, v)
        if float(inv_eta_n) > 0.0 and _inv_res is not None:
            # **I-2n（2026-11-25）**：两个因子各自按**本步幅度**归一 ⇒ 信号与活动强度解耦。
            # 预算见 design-i2-signal-budget.md：活体信号比探针小 ~190×（发放 36×、残差 5.4×），
            # 加 η 只会同等放大噪声；归一化才动信噪比。`inv_eta_n=0` 时整段不执行。
            _rn = _inv_res / _inv_res.abs().mean().clamp(min=1e-12)
            _zn = z / z.mean().clamp(min=1e-9)
            _d = (_rn.unsqueeze(2) * _zn[:, pre]).mean(0)
            wrec.add_(float(inv_eta_n) * _d).clamp_(min=0.0)
            wrec.mul_(1.2 / wrec.sum(1, keepdim=True).clamp(min=1e-9))
        elif float(inv_eta) > 0.0 and _inv_res is not None:
            # **I-2**：把"被压掉的那部分"通过 w_rec 写进机体（有界 + 同口径归一化）。
            _zp = z[:, pre]
            _d = (_inv_res.unsqueeze(2) * _zp).mean(0)
            wrec.add_(float(inv_eta) * _d).clamp_(min=0.0)
            wrec.mul_(1.2 / wrec.sum(1, keepdim=True).clamp(min=1e-9))
        if _cwx is not None:
            w = nw
        _r_hist.append(z.mean(dim=1, keepdim=True).detach().clone())
        if len(_r_hist) > 16:
            _r_hist.pop(0)
        _v_slow = v.detach().clone() if _v_slow is None else 0.99 * _v_slow + 0.01 * v.detach()
        if delay > 0:
            _z_hist.append(z)
            if len(_z_hist) > int(delay):
                _z_hist.pop(0)
        if eta_gain >= 0.0:
            f_i = 0.9 * f_i + 0.1 * z.mean(0)
            if step % 4 == 3:
                gain = torch.clamp(gain * expf_poly(eta_gain * (f_target - f_i)), 0.2, 5.0)
        # **步进中的沉默守卫**：`silence_guard` 不给就整段不执行（逐位不变）。
        if silence_guard is not None:
            _gsum = _gsum + float(z.sum())
            if (int(step) + 1) % max(1, int(guard_every)) == 0:
                _gwin = max(1, int(guard_every))
                _grate = _gsum / float(int(z.shape[0]) * N * _gwin)
                if _grate < float(guard_below):
                    silence_guard["aborted"] = True
                    silence_guard["at_step"] = int(step)
                    silence_guard["rate"] = _grate
                    break
                _gsum = 0.0
        if step < record_len:
            early += z
            # **早读旁路**（KRL-1）：调用方自带一个 list 时，把前 `early_len` 步的快照塞进去。
            # **不碰 `snaps` / `rates`** —— 旧路径逐位不变，D 也不会被它改。
            if early_out is not None and step < early_len:
                early_out.append(z)
        if step >= t_spont - T_LATE:
            rates += z
        if record_phase == "spont" and step >= t_spont - record_len:
            snaps.append(z)  # 默认 T_LATE；M9–M12 要更长的记录就调 `record_len`
            # **逐时刻的复相量**（AMEND-16）：奇偶拆分是给二相锁定用的间接办法，
            # 复值引擎的相位本来就在 (v,w) 里。只在调用方要的时候收。
            if phasor_snaps is not None and pxs is not None:
                phasor_snaps.append(torch.complex(pxs.detach(), pys.detach()))
            if state_snaps is not None:
                # **组合引擎的模拟态**：实部 v 与（若在复值路径上）虚部 w
                state_snaps.append(
                    torch.stack([v.detach(), w.detach()], 0)
                    if w is not None
                    else v.detach().unsqueeze(0)
                )
    del w_in, pre, wrec, hist
    torch.cuda.empty_cache()
    # 第三个返回是自发期**前** T_LATE 步的率，用于 Q-4（窗口内停没停）
    if record_phase == "input":
        snaps = snaps_in
    if not snaps:
        # **提前中止**（沉默守卫，2026-12-01）：还没走到记录窗口就停了。
        # 按"零发放"补齐——那是诚实的读数（她确实是静着的），不是缺值。
        snaps = [torch.zeros_like(z) for _ in range(max(1, min(int(record_len), int(t_spont))))]
    out = (
        rates / T_LATE,
        torch.stack(snaps, 2),
        early / max(record_len, 1),
    )  # (B,N,T_LATE)，dim=1 会变 (B,T,N)
    # **子纪元要接着跑**：把末态带出去，下一段从它开始（用户 2026-11-18 的尺度问题）。
    if gain_out is not None:
        gain_out.append(gain.detach().clone())
    if w_out is not None and w is not None:
        w_out.append(w.detach().clone())
    if phasor_out is not None and pxs is not None:
        phasor_out.append(torch.complex(pxs.detach(), pys.detach()))  # 逆元装置的末态（写档案用）
    return (*out, v.clone()) if return_state else out


def pool_rates(r: torch.Tensor, pid, K: int) -> torch.Tensor:
    """(B,N) -> (B,K)"""
    idx = pid.unsqueeze(0).expand(r.shape[0], -1)
    out = torch.zeros(r.shape[0], K, device=r.device)
    out.scatter_add_(1, idx, r)
    counts = torch.bincount(pid, minlength=K).float().clamp(min=1.0)
    return out / counts


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / (0.5 * (a.norm() + b.norm()) + 1e-12))


def pr_of(cov: torch.Tensor) -> float:
    ev = torch.linalg.eigvalsh(cov.double().cpu()).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--ks", default="1,4,8")
    ap.add_argument("--betas", default="0")
    ap.add_argument("--ginhs", default="0,2,4")
    ap.add_argument("--etas", default="-1,0.2,2.0")
    ap.add_argument("--p", type=float, default=0.02)
    ap.add_argument("--scale", type=float, default=0.7)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    Ks = [int(x) for x in args.ks.split(",")]
    betas = [float(x) for x in args.betas.split(",")]
    ginhs = [float(x) for x in args.ginhs.split(",")]
    etas = [float(x) for x in args.etas.split(",")]

    arms = []
    for K in Ks:
        for beta in betas:
            if K == 1 and beta != 0.0:
                continue
            for g in ginhs:
                if K == 1 and g != 0.0:
                    continue  # K=1 时 g_inh 是恒等零算子
                for e in etas:
                    arms.append((K, beta, g, e))

    res: dict = {"arms": {}, "n_seeds": args.seeds, "p": args.p, "scale": args.scale}
    for K, beta, g, e in arms:
        key = f"K={K}/b={beta:g}/g={g:g}/eta={e:g}"
        d_hist, d_null, wins, winners, dom, frs, sds, agree = [], [], [], [], [], [], [], []
        cov_b, cov_i, n_b, n_i = None, None, 0, 0
        pid = pool_id(dev, K)
        for sd in range(args.seeds):
            ra, za, _ = run_spont(sd, A_LOW, 100 + sd, args.scale, args.p, dev, K, beta, g, e)
            rb, zb, _ = run_spont(sd, A_HIGH, 100 + sd, args.scale, args.p, dev, K, beta, g, e)
            rn, zn, _ = run_spont(sd, A_LOW, 900 + sd, args.scale, args.p, dev, K, beta, g, e)
            frs.append(float(ra.mean()))
            sds.append(float((ra - ra.mean(1, keepdim=True)).std()))
            if K > 1:
                # **个体** = 一个网络；batch 的 32 条只是同一个体的 32 个样本 ⇒
                # 状态取 batch 均值，个体内的分散度另记（若胜者随样本乱跳，那是噪声不是状态）
                Ra, Rb, Rn = (
                    pool_rates(ra.mean(0, keepdim=True), pid, K)[0],
                    pool_rates(rb.mean(0, keepdim=True), pid, K)[0],
                    pool_rates(rn.mean(0, keepdim=True), pid, K)[0],
                )
                d_hist.append(rel(Ra - Ra.mean(), Rb - Rb.mean()))
                d_null.append(rel(Ra - Ra.mean(), Rn - Rn.mean()))
                wins.append(1 if d_hist[-1] > d_null[-1] else 0)
                win = int(Ra.argmax())
                winners.append(win)
                others = float((Ra.sum() - Ra[win]) / max(K - 1, 1))
                dom.append(float(Ra[win]) / max(others, 1e-12))
                per_b = pool_rates(ra, pid, K).argmax(1)
                agree.append(float((per_b == win).float().mean()))
            # 线性谱：时间轴残余参与比。**按神经元中心化**（M6 的 `za.mean(0)`）
            zmb = za.mean(0)
            for zz, which in ((zmb, "b"), (za, "i")):
                zc = (zz - zz.mean(-2, keepdim=True)).reshape(-1, T_LATE).double()
                c = zc.T @ zc
                if which == "b":
                    cov_b = c if cov_b is None else cov_b + c
                    n_b += zc.shape[0]
                else:
                    cov_i = c if cov_i is None else cov_i + c
                    n_i += zc.shape[0]
            del ra, rb, rn, za, zb, zn
        mh, mn = sum(d_hist) / max(len(d_hist), 1), sum(d_null) / max(len(d_null), 1)
        ratio = mh / max(mn, 1e-12) if K > 1 else float("nan")
        w = sum(wins)
        res["arms"][key] = {
            "K": K,
            "beta": beta,
            "g_inh": g,
            "eta_gain": e,
            "firing": sum(frs) / len(frs),
            "spatial_sd": sum(sds) / len(sds),
            "d_hist": mh,
            "d_null": mn,
            "ratio_pattern": ratio,
            "wins_pattern": w,
            "n": args.seeds,
            "winners": winners,
            "distinct_winners": len(set(winners)),
            "dominance": sum(dom) / max(len(dom), 1),
            "winner_agreement": sum(agree) / max(len(agree), 1),
            "pr_time_batch": pr_of(cov_b / max(n_b, 1)) if cov_b is not None else None,
            "pr_time_indiv": pr_of(cov_i / max(n_i, 1)) if cov_i is not None else None,
        }
        v0 = res["arms"][key]
        print(
            f"  {key:24s} 发放 {v0['firing']:.4f}  SD {v0['spatial_sd']:.4f}  "
            f"图案比 {ratio:.2f}x({w}/{args.seeds})  胜者 {winners}  "
            f"支配 {v0['dominance']:.1f}x  PR(b) {v0['pr_time_batch']:.2f}  "
            f"PR(i) {v0['pr_time_indiv']:.2f}",
            flush=True,
        )
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline=chr(10)
        )

    print("")
    print("判：")
    cc = res["arms"]
    base = cc.get("K=1/b=0/g=0/eta=-1")
    if base is None:
        print("  P-0 缺基线 => 作废")
        return 0
    p0 = abs(base["firing"] - 0.1420) <= 0.010
    print(
        f"  P-0 仪器复现 M6 (0.1420±0.010)：{base['firing']:.4f} => {'过' if p0 else '不过 => 作废'}"
    )
    if not p0:
        return 0
    ok1 = [k for k, v in cc.items() if v["K"] > 1 and 0.01 <= v["firing"] <= 0.20]
    print(f"  P-1 存在自发活动（K>1）：{len(ok1)} 档 => {'过' if ok1 else '不过 => 作废'}")
    if not ok1:
        return 0
    kb = max(ok1, key=lambda k: cc[k]["dominance"])
    v = cc[kb]
    p2 = v["dominance"] >= 2.0
    print(
        f"  P-2 竞争发生（支配 ≥2×）：{kb} 支配 {v['dominance']:.2f}x => {'过' if p2 else '不过'}"
    )
    n_ok3 = sum(1 for k2 in ok1 if cc[k2]["distinct_winners"] > 1)
    p3 = v["distinct_winners"] > 1 and n_ok3 >= 4 * len(ok1) / 6
    print(
        f"  P-3 胜者不恒定：{kb} 胜者 {v['winners']}（不同 {v['distinct_winners']} 个）；"
        f"过线档 {n_ok3}/{len(ok1)} => {'过' if p3 else '不过'}"
    )
    kb4 = max(ok1, key=lambda k: cc[k]["ratio_pattern"])
    v4 = cc[kb4]
    p4 = v4["ratio_pattern"] > 1.5 and v4["wins_pattern"] >= 5
    print(
        f"  P-4 图案带历史（>1.5, 5/6）：{kb4} {v4['ratio_pattern']:.2f}x "
        f"{v4['wins_pattern']}/{v4['n']} => {'过' if p4 else '不过'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
