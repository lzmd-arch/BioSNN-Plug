"""M6p：多池竞争 —— 给"图案"一个能存在的地方。

预注册：`research/sel/prereg-m6-pools-v1.md`

## 改什么（都不是调参，是加结构）

1. **多池**：32×32 环面切成 K 个**连续**域，同池候选的接线分数 ×(1+β)；
2. **交叉抑制**：`cur_i += g_inh·(φ_{k(i)} − φ)` —— 经典 WTA；
3. **慢增益**：内增益更新率 `eta_gain` 可调（-1 = 自发期不施加，= M6 原样）。

`K=1, β=0, g_inh=0, eta_gain=-1` 时逐项退化成 M6。
"""

from __future__ import annotations

# ruff: noqa: N803, N806
import argparse
import json
import math
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.bio_all import make_task
from scripts.m7_history import A_HIGH, A_LOW, T_HIST

OUT = _pathlib.Path("sweep_results/m6_pools")
import os as _os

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


@torch.no_grad()
def run_spont(
    seed: int,
    alpha: float,
    hist_seed: int,
    scale: float,
    p: float,
    dev: str,
    K: int = 1,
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
    cur_add: torch.Tensor | None = None,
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
    v_start: torch.Tensor | None = None,
    record_phase: str = "spont",
    # **多实体（H-21 / E-1，2026-11-20）**：池间相互抑制 + 各自疲劳。
    # 默认 0 ⇒ 旧行为**逐位不变**。
    pool_cross: float = 0.0,  # 来自其他池的抑制（winner-take-all 强度）
    pool_fat: float = 0.0,  # 自己池的疲劳（主导会衰减）
    pool_fat_rho: float = 0.9,  # 疲劳的慢时间常数（每步）
    pool_own: float = 0.0,  # **每个池自己的场**：用本池均值压本池（打破全局场的同步）
    aniso: float = 0.0,  # **器 31 `anisotropy` 接线**：局部场的各向异性（x 半径缩放 1/(1+a)）
):
    """历史 → 零输入自发。返回 `(每个体后期发射率 (B,N), 后期快照 (B,N,T_LATE))`。"""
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
    lam = 0.0  # 门控的慢变量（gate_tau>0 时才有记忆）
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
    # **局部场**：`field_radius < L` 时，每个神经元被自己邻域的平均活动压住，
    # 而不是被全网络的标量压住。全局标量只允许一个活动水平 ⇒ 状态必然低维。
    fmat = None
    near_idx = None
    if field_radius < L:
        if N > 4096:
            # **大 N 走索引**：稠密 fmat 是 N×N，12K 神经元要 576 MB、构造临时量翻三倍。
            # 索引版只存每个神经元的邻居下标（N × 邻域数），数值上是同一个均值。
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
    ref = torch.zeros((B, N), device=dev)
    # 池级疲劳状态 (B, K)：只有开启实体机制时才更新（默认不出现 ⇒ 旧行为不变）
    fat = torch.zeros((B, K), device=dev)
    gain = torch.ones(N, device=dev)
    # **资格痕迹**：`tau>0` 时启用，跨历史期与自发期累积 ——
    # 后果发生在自发期时，按"最近谁一起放电"结算，而不是按"此刻"。
    tr = torch.zeros_like(wrec) if stdp_trace_tau > 0.0 else None
    f_i = torch.full((N,), f_target, device=dev)  # law=genome 稳态参照
    f_run = f_target  # law=genome 稳态参照

    snaps_in: list = []  # law=instrument 输入期记录（`record_phase=input`）
    for t in range(t_hist):
        rec = torch.zeros_like(z)
        for j in range(pre.shape[1]):
            rec = rec + z[:, pre[:, j]] * wrec[:, j].unsqueeze(0)
        phk = z @ onehot
        if pool_fat > 0.0 or pool_cross > 0.0:
            fat = pool_fat_rho * fat + (1.0 - pool_fat_rho) * phk
        phi_g = phk.mean()  # 全局场（与 run_seg 的 float(z.mean()) 一致）
        if eta_hist >= 0.0 and gain_route == "all":
            rec = rec * gain.unsqueeze(0)  # 增益乘**总**输入，不止 w_in
        # **全局与局部可以同时存在**：全局给长程相干，局部给空间分化
        loc = (
            phi_g
            if fmat is None
            else (z[:, near_idx].mean(2) if near_idx is not None else z @ fmat)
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
        cur = (
            w_in[hist[:, t]] * gain.unsqueeze(0)
            - g_field * w_g * max(1.0 + hormone_gain * horm, 0.0) * (f_run / f_target) * phi_g
            - g_local * w_l * max(1.0 - hormone_gain * horm, 0.0) * (f_run / f_target) * loc
        )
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
        if cur_add is not None:
            cur = cur + cur_add  # 外置机体的驱动（器 119）；默认 None ⇒ 旧行为
        if basin_depth > 0.0:
            # **器 113 多井**：井数由基因组给；默认 0 ⇒ 旧行为逐位不变
            cur = cur - basin_depth * torch.sin(math.pi * basins * v)
        nv = leak * v + cur + rec - z * 0.5
        if noise_sigma > 0.0:
            # **底噪**：绝对单位；默认 0 时这一行不存在 ⇒ 旧行为逐位不变。
            nv = nv + noise_sigma * torch.randn(nv.shape, generator=_ng, device=nv.device)
        fresh = ((nv - 0.5) / 0.5 > 0).float()
        nz = torch.where(ref > 0, torch.zeros_like(fresh), fresh) * alive
        ref = torch.clamp(ref + 2.0 * nz - 1.0, 0.0, 2.0)
        v, z = nv, nz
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
                gain = torch.clamp(gain * torch.exp(eta_hist * (f_target - f_i)), 0.2, 5.0)
        f_run = 0.9 * f_run + 0.1 * float(z.mean())

    if v0 is not None:
        v = v0.clone()  # 吸引子计数用：绕过历史，直接给初值
    if v_add is not None:
        v = v + v_add  # 扰动（M10 用）：在输入停止的那一刻加

    rates = torch.zeros((B, N), device=dev)
    early = torch.zeros((B, N), device=dev)  # 自发期**前** T_LATE 步（Q-4 的"停没停"）
    snaps = []
    for step in range(t_spont):
        rec = torch.zeros_like(z)
        for j in range(pre.shape[1]):
            rec = rec + z[:, pre[:, j]] * wrec[:, j].unsqueeze(0)
        phk = z @ onehot
        if pool_fat > 0.0 or pool_cross > 0.0:
            fat = pool_fat_rho * fat + (1.0 - pool_fat_rho) * phk
        phi_g = phk.mean()
        loc = (
            phi_g
            if fmat is None
            else (z[:, near_idx].mean(2) if near_idx is not None else z @ fmat)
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
        cur = (
            pace.unsqueeze(0)
            - g_field * w_g * max(1.0 + hormone_gain * horm, 0.0) * phi_g
            - g_local * w_l * max(1.0 - hormone_gain * horm, 0.0) * loc
        )
        if eta_gain >= 0.0:
            cur = cur * gain.unsqueeze(0)
            if gain_route == "all":
                rec = rec * gain.unsqueeze(0)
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
        if cur_add is not None:
            cur = cur + cur_add  # 外置机体的驱动（器 119）；默认 None ⇒ 旧行为
        if basin_depth > 0.0:
            # **器 113 多井**：井数由基因组给；默认 0 ⇒ 旧行为逐位不变
            cur = cur - basin_depth * torch.sin(math.pi * basins * v)
        nv = leak * v + cur + rec - z * 0.5
        if noise_sigma > 0.0:
            # **底噪**：绝对单位；默认 0 时这一行不存在 ⇒ 旧行为逐位不变。
            nv = nv + noise_sigma * torch.randn(nv.shape, generator=_ng, device=nv.device)
        fresh = ((nv - 0.5) / 0.5 > 0).float()
        nz = torch.where(ref > 0, torch.zeros_like(fresh), fresh) * alive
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
        ref = torch.clamp(ref + 2.0 * nz - 1.0, 0.0, 2.0)
        v, z = nv, nz
        if eta_gain >= 0.0:
            f_i = 0.9 * f_i + 0.1 * z.mean(0)
            if step % 4 == 3:
                gain = torch.clamp(gain * torch.exp(eta_gain * (f_target - f_i)), 0.2, 5.0)
        if step < record_len:
            early += z
        if step >= t_spont - T_LATE:
            rates += z
        if record_phase == "spont" and step >= t_spont - record_len:
            snaps.append(z)  # 默认 T_LATE；M9–M12 要更长的记录就调 `record_len`
    del w_in, pre, wrec, hist
    torch.cuda.empty_cache()
    # 第三个返回是自发期**前** T_LATE 步的率，用于 Q-4（窗口内停没停）
    if record_phase == "input":
        snaps = snaps_in
    out = (
        rates / T_LATE,
        torch.stack(snaps, 2),
        early / max(record_len, 1),
    )  # (B,N,T_LATE)，dim=1 会变 (B,T,N)
    # **子纪元要接着跑**：把末态带出去，下一段从它开始（用户 2026-11-18 的尺度问题）。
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
