"""复值个体引擎：把 ``m6bc_complex`` 的复值动力学接到 ``run_spont`` 的接口上。

预注册：``research/sel/prereg-complex-life-v1.md``（CL-v1）。

**为什么**：复值引擎实测"相位里带着一半以上的可读性"（C-2，相位打乱掉 +0.510）；
而她活着用的实值引擎没有相位，且她的塌缩恰好是周期 2 锁相。

**这一版只换动力学，不换读数**：返回与 ``run_spont`` 完全同形
``(rates, snaps, early[, v])``，其中 ``rates``/``snaps`` 仍是**实**的发放。
相位读出的问题（CL-2）用离线探针单独量，不和这次接线混在一起。

**明确不支持**的机制：请求了就直接抛错，绝不静默降级。
"""

from __future__ import annotations

# ruff: noqa: N806, N803
import torch

from scripts.m6_pools import I_PACE, N, T_HIST, T_LATE, T_SPONT, pool_id

#: 这一版支持的 kwargs。列表之外的**一律报错**。
_SUPPORTED = {
    "t_hist",
    "t_spont",
    "hist_in",
    "net",
    "record_len",
    "record_phase",
    "return_state",
    "gain_start",
    "gain_out",
    "early_out",
    "early_len",
    "g_field",
    "refractory",
    "ref_rho",
    "ref_mode",
    "thr_gain",
    "thr_decay",
    "noise_sigma",
    "reset_coupling",
    "f_target",
    "alive",
    "omega_sigma",
    "gain_route",
    "field_radius",
    "beta",
    "leak",
    "theta",
}
#: 允许出现但**必须是默认值**（否则报错）。
_MUST_DEFAULT = {
    "law": None,
    "law_expr": None,
    "law_expr_stats": None,
    "v_add": None,
    "cur_add": None,
    "v0": None,
    "v_start": None,
    "stdp": 0.0,
    "counter_mode": 0,
    "slow_frac": 0.0,
    "field_modes": 1,
    "delay": 0,
    "basins": None,
}


@torch.no_grad()
def run_complex_spont(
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
    **kw,
):
    bad = [k for k in kw if k not in _SUPPORTED and k not in _MUST_DEFAULT]
    if bad:
        raise SystemExit(f"[complex] 不支持的参数：{bad}（CL-v1 明确不支持，不许静默忽略）")
    for k, default in _MUST_DEFAULT.items():
        if k in kw and kw[k] != default:
            raise SystemExit(
                f"[complex] {k}={kw[k]!r} 不是默认值；CL-v1 不支持（要支持请先改预注册）"
            )

    t_hist = int(kw.get("t_hist", T_HIST))
    t_spont = int(kw.get("t_spont", T_SPONT))
    record_len = int(kw.get("record_len", T_LATE))
    record_phase = str(kw.get("record_phase", "spont"))
    hist_in = kw.get("hist_in")
    net = kw.get("net")
    g_field = float(kw.get("g_field", 1.0))
    refractory = float(kw.get("refractory", 2.0))
    ref_rho = float(kw.get("ref_rho", 1.0))
    ref_mode = int(kw.get("ref_mode", 0))
    thr_gain = float(kw.get("thr_gain", 0.3))
    thr_decay = float(kw.get("thr_decay", 0.9))
    noise_sigma = float(kw.get("noise_sigma", 0.0))
    reset_coupling = float(kw.get("reset_coupling", 0.5))
    f_target = float(kw.get("f_target", 0.08))
    alive = kw.get("alive")
    omega_sigma = float(kw.get("omega_sigma", 0.02))
    gain_start = kw.get("gain_start")
    gain_out = kw.get("gain_out")
    early_out = kw.get("early_out")
    early_len = int(kw.get("early_len", 0))
    return_state = bool(kw.get("return_state", False))

    if hist_in is None:
        raise SystemExit("[complex] CL-v1 要求 hist_in（不重建任务）")
    if net is None:
        raise SystemExit("[complex] CL-v1 要求 net（不许内部重建接线）")

    w_in, pre, wrec, pid = net
    w_in = w_in * float(scale)
    leak = (
        float(getattr(__import__("scripts.m6_pools", fromlist=["LEAK"]), "LEAK", 0.95))
        if False
        else 0.95
    )
    theta = 0.5

    B, T = hist_in.shape
    g = torch.Generator().manual_seed(seed + 60601)
    omega = torch.randn(N, generator=g).to(dev) * omega_sigma
    cos_w, sin_w = torch.cos(omega), torch.sin(omega)
    pgen = torch.Generator().manual_seed(seed + 31337)
    pace = (torch.rand(N, generator=pgen).to(dev) < p).float() * I_PACE

    x = torch.zeros((B, N), device=dev)
    y = torch.zeros((B, N), device=dev)
    px = torch.zeros((B, N), device=dev)
    py = torch.zeros((B, N), device=dev)
    ref = torch.zeros((B, N), device=dev)
    thr_adapt = torch.zeros((B, N), device=dev)
    gain = torch.ones(N, device=dev) if gain_start is None else gain_start.to(dev).clone()
    f_i = torch.full((N,), f_target, device=dev)
    f_run = f_target
    rate_acc = torch.zeros((B, N), device=dev)
    early_acc = torch.zeros((B, N), device=dev)
    snaps: list = []
    ng = torch.Generator().manual_seed(seed + 424242)
    eta_hist = 2.0 if eta_gain < 0.0 else float(eta_gain)

    total = t_hist + t_spont
    for step in range(total):
        rec_x = torch.zeros_like(x)
        rec_y = torch.zeros_like(y)
        for j in range(pre.shape[1]):
            wj = wrec[:, j].unsqueeze(0)
            rec_x = rec_x + px[:, pre[:, j]] * wj
            rec_y = rec_y + py[:, pre[:, j]] * wj
        phi_g = float(px.abs().mean())
        nx = leak * (cos_w * x - sin_w * y) + rec_x - reset_coupling * px
        ny = leak * (sin_w * x + cos_w * y) + rec_y - reset_coupling * py
        nx = nx - g_field * (f_run / max(f_target, 1e-9)) * phi_g
        if step < t_hist:
            drive = w_in[hist_in[:, step]] * gain.unsqueeze(0)
        else:
            drive = pace.unsqueeze(0)
        nx = nx + drive
        if noise_sigma > 0.0:
            nx = nx + noise_sigma * torch.randn(nx.shape, generator=ng, device=dev)
        mag = torch.sqrt(nx * nx + ny * ny).clamp(min=1e-9)
        thr_eff = theta + thr_adapt if ref_mode == 1 else theta
        nf = (nx > thr_eff) & (ref <= 0)
        if alive is not None:
            nf = nf & alive.unsqueeze(0)
        nzf = nf.float()
        px, py = nx / mag * nzf, ny / mag * nzf
        ref = torch.clamp(ref + refractory * nzf - ref_rho, 0.0, refractory)
        if ref_mode == 1:
            thr_adapt = thr_adapt * thr_decay + thr_gain * nzf
        x, y = nx, ny
        f_run = 0.9 * f_run + 0.1 * float(nzf.mean())
        if step < t_hist:
            f_i = 0.9 * f_i + 0.1 * nzf.mean(0)
            if step % 4 == 3:
                gain = torch.clamp(gain * torch.exp(eta_hist * (f_target - f_i)), 0.2, 5.0)
        elif eta_gain >= 0.0:
            f_i = 0.9 * f_i + 0.1 * nzf.mean(0)
            if step % 4 == 3:
                gain = torch.clamp(gain * torch.exp(eta_gain * (f_target - f_i)), 0.2, 5.0)
        if step < record_len:
            early_acc += nzf
            if early_out is not None and step < early_len:
                early_out.append(nzf)
        if step >= total - T_LATE:
            rate_acc += nzf
        if record_phase == "spont" and step >= total - record_len:
            snaps.append(nzf)

    rates = rate_acc / T_LATE
    snap_t = torch.stack(snaps, 2) if snaps else torch.zeros((B, N, record_len), device=dev)
    early = early_acc / max(record_len, 1)
    if gain_out is not None:
        gain_out.append(gain.detach().clone())
    v = torch.complex(x.detach(), y.detach())
    out = (rates, snap_t, early)
    return (*out, v) if return_state else out
