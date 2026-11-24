# ruff: noqa: N803, N806, N812, C408, E731
"""§8.3 第 1 条：hybrid（`rust/step_kernel`）与 `run_spont` 的逐位对拍。

对拍三样东西：
1. **发放**（输入期 + 自发期，两段都取 `run_spont` 自己的记录）；
2. **状态**（`v`/`ref`/`thr`/`f_run`）——`run_spont` 不外露这些，所以用本文件里的
   手工参考循环（表达式顺序逐行照抄 `m6_pools.run_spont`）当中间人：
   `kernel == 参考` 且 `参考 == run_spont`（发放）⇒ `kernel == run_spont`。

用法：`python scripts/hybrid_parity.py`
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

import scripts.m6_pools as M
from scripts.hybrid_engine import make_leak, make_pace, run_epoch

torch.set_num_threads(1)


def reference(
    net,
    hist,
    *,
    seed,
    t_spont,
    theta=0.5,
    hetero_tau=0.0,
    gf=1.0,
    g_local=0.0,
    pown=0.0,
    pfat=0.0,
    pcross=0.0,
    field_scope="all",
    ref_mode=1,
    eta_gain=-1.0,
    gain_log=None,
    near_idx=None,
    scale=0.5,
    K=4,
):
    """照 `run_spont` 表达式顺序的手工参考（只做前向子集，支持 B>1）。"""
    w_in, pre, wrec, pid = net
    n = int(pid.numel())
    hist_t = hist if torch.is_tensor(hist) else torch.as_tensor(hist)
    if hist_t.ndim == 1:
        hist_t = hist_t.unsqueeze(0)
    b, ti = int(hist_t.shape[0]), int(hist_t.shape[1])
    reset, r, rho, decay, tgain, fat_rho = 0.5, 2.0, 1.0, 0.9, 0.3, 0.9
    f_target = 0.08
    w_in = w_in * scale
    pace = torch.from_numpy(make_pace(seed, n, 0.02, 0.5))
    leak = torch.from_numpy(make_leak(seed, n, hetero_tau))
    counts = torch.bincount(pid, minlength=K).float().clamp(min=1.0)
    onehot = torch.zeros(n, K)
    onehot[torch.arange(n), pid] = 1.0 / counts[pid]
    v = torch.zeros(b, n)
    z = torch.zeros(b, n)
    rf = torch.zeros(b, n)
    thr = torch.zeros(b, n)
    gain = torch.ones(n)
    f_i = torch.full((n,), float(f_target))
    f_run = float(f_target)
    fat = torch.zeros(b, K)
    out_in = np.zeros((b * n, ti), np.uint8)
    out_sp = np.zeros((b * n, t_spont), np.uint8)

    def step(t, tok):
        nonlocal v, z, rf, thr, gain, f_i, f_run, fat
        rec = torch.zeros(b, n)
        for j in range(pre.shape[1]):
            rec = rec + z[:, pre[:, j]] * wrec[:, j]
        phk = z @ onehot
        if pfat > 0.0 or pcross > 0.0:
            fat = fat_rho * fat + (1.0 - fat_rho) * phk
        phi_g = phk.mean()
        loc = phi_g if near_idx is None else z[:, near_idx].mean(2)
        fld = phk[:, pid] if (field_scope == "pool" and K > 1) else phi_g
        if tok is None:
            cur = pace - gf * fld - g_local * loc
            if eta_gain >= 0.0:
                cur = cur * gain
        else:
            cur = (
                w_in[tok] * gain
                - gf * (f_run / f_target) * fld
                - g_local * (f_run / f_target) * loc
            )
        if pfat > 0.0:
            cur = cur - pfat * fat[:, pid]
        if pcross > 0.0:
            cur = cur - pcross * (fat.sum(1, keepdim=True) - fat)[:, pid]
        if pown > 0.0:
            cur = cur - pown * phk[:, pid]
        nv = leak * v + cur + rec - z * reset
        fresh = (
            (nv > (theta + thr)).float() if ref_mode == 1 else ((nv - theta) / theta > 0).float()
        )
        nz = torch.where(rf > 0, torch.zeros_like(fresh), fresh)
        if ref_mode == 1:
            thr = thr * decay + tgain * nz
        rf = torch.clamp(rf + r * nz - rho, 0.0, r)
        v, z = nv, nz
        eta_hist = 2.0 if eta_gain < 0.0 else eta_gain
        f_i = 0.9 * f_i + 0.1 * z.mean(0)
        if t % 4 == 3:
            gain = torch.clamp(gain * torch.exp(eta_hist * (f_target - f_i)), 0.2, 5.0)
            if gain_log is not None:
                gain_log.append(gain.clone())
        f_run = 0.9 * f_run + 0.1 * float(z.mean())

    for t in range(ti):
        step(t, hist_t[:, t])
        out_in[:, t] = z.reshape(-1).numpy().astype(np.uint8)
    # **增益的时钟每个循环各自从 0 起**（run_spont 的两个 for 各自 `t % 4`）
    for t in range(t_spont):
        step(t, None)
        out_sp[:, t] = z.reshape(-1).numpy().astype(np.uint8)
    return (
        out_in,
        out_sp,
        dict(
            v=v.reshape(-1).numpy(),
            ref=rf.reshape(-1).numpy(),
            thr=thr.reshape(-1).numpy(),
            f_run=f_run,
        ),
    )


def case(
    name,
    K=4,
    seed=1234,
    TI=8,
    TS=8,
    theta=0.5,
    hetero_tau=0.0,
    gf=1.0,
    g_local=0.0,
    pown=0.0,
    pfat=0.0,
    pcross=0.0,
    scope="all",
    ref_mode=1,
    eta_gain=-1.0,
    near_idx=None,
    B=1,
    scale=0.5,
):
    net = M.build_pools(seed, "cpu", K)
    hist = torch.randint(0, M.V, (B, TI), generator=torch.Generator().manual_seed(7))
    kw = dict(
        hist_in=hist,
        net=net,
        ref_mode=ref_mode,
        g_field=gf,
        f_target=0.08,
        i_pace=0.5,
        theta=theta,
        hetero_tau=hetero_tau,
        pool_own=pown,
        pool_fat=pfat,
        pool_cross=pcross,
        g_local=g_local,
    )
    _r, s_sp, _ = M.run_spont(
        seed,
        0.5,
        0,
        scale,
        0.02,
        "cpu",
        K,
        scope,
        0.0,
        0.0,
        eta_gain,
        t_spont=TS,
        record_len=TS,
        **kw,
    )
    _r2, s_in, _ = M.run_spont(
        seed,
        0.5,
        0,
        scale,
        0.02,
        "cpu",
        K,
        scope,
        0.0,
        0.0,
        eta_gain,
        t_spont=TS,
        record_len=TI,
        record_phase="input",
        **kw,
    )
    # run_spont 返回 (B,N,T)；内核/参考用 (B*N,T) 的批次主序展平
    SP = s_sp.numpy().reshape(-1, TS).astype(np.uint8)
    IN = s_in.numpy().reshape(-1, TI).astype(np.uint8)
    r_in, r_sp, rst = reference(
        net,
        hist,
        seed=seed,
        t_spont=TS,
        theta=theta,
        hetero_tau=hetero_tau,
        gf=gf,
        g_local=g_local,
        pown=pown,
        pfat=pfat,
        pcross=pcross,
        field_scope=scope,
        ref_mode=ref_mode,
        eta_gain=eta_gain,
        near_idx=near_idx,
        scale=scale,
        K=K,
    )
    cfg = dict(
        scale=scale,
        gf=gf,
        theta=theta,
        reset=0.5,
        r=2.0,
        rho=1.0,
        decay=0.9,
        tgain=0.3,
        fat_rho=0.9,
        pown=pown,
        pfat=pfat,
        pcross=pcross,
        g_local=g_local,
        f_target=0.08,
        ref_mode=ref_mode,
        t_spont=TS,
        seed=seed,
        p_pace=0.02,
        i_pace=0.5,
        hetero_tau=hetero_tau,
        field_scope=scope,
        eta_gain=eta_gain,
    )
    out = run_epoch(net, hist, cfg)
    st = out["state"]
    bits = lambda a, b: np.array_equal(np.asarray(a).view(np.uint32), np.asarray(b).view(np.uint32))
    checks = {
        "参考==run_spont(输入)": np.array_equal(r_in, IN),
        "参考==run_spont(自发)": np.array_equal(r_sp, SP),
        "内核==参考(输入)": np.array_equal(out["snaps_in"], r_in),
        "内核==参考(自发)": np.array_equal(out["snaps_sp"], r_sp),
        "v": bits(st["v"], rst["v"]),
        "ref": bits(st["ref"], rst["ref"]),
        "thr": bits(st["thr"], rst["thr"]),
        "f_run": st["f_run"] == rst["f_run"],
    }
    ok = all(checks.values())
    bad = [k for k, v in checks.items() if not v]
    print(f"{name}: {'PASS' if ok else 'FAIL ' + str(bad)} | 发放 {float(SP.mean()):.4f}")
    return ok


CASES = [
    ("C1 基线", {}),
    ("C2 池项", dict(pown=0.4, pfat=0.3, pcross=0.25)),
    ("C3 异质 τ/θ", dict(hetero_tau=0.3, theta=0.7)),
    ("C4 裂脑", dict(scope="pool", pown=0.4)),
    ("C5 K=1", dict(K=1)),
    ("C6 16+16 步", dict(seed=99, TI=16, TS=16)),
    ("C7 ref_mode=0", dict(ref_mode=0)),
    ("C8 ref_mode=0 + 池项", dict(ref_mode=0, pown=0.4, pfat=0.3, pcross=0.25)),
    ("C9 eta=2（life_run 默认）", dict(eta_gain=2.0)),
    ("C9b 标量局部场", dict(g_local=0.4)),
    ("C9c 局部场 + eta=2", dict(g_local=0.4, eta_gain=2.0)),
    ("C10 eta=2 + 池项 + 裂脑", dict(eta_gain=2.0, pown=0.4, pfat=0.3, pcross=0.25, scope="pool")),
    ("C11 B=2", dict(B=2, eta_gain=2.0)),
    ("C12 B=8 + 池项", dict(B=8, eta_gain=2.0, pown=0.4, pfat=0.3, pcross=0.25)),
    (
        "C13 scale=0.7 + 长输入期（会发）",
        dict(scale=0.7, TI=64, gf=0.333, g_local=2.857, hetero_tau=0.011, eta_gain=2.0, ref_mode=0),
    ),
    (
        "C14 同上 B=4",
        dict(
            scale=0.7,
            TI=64,
            gf=0.333,
            g_local=2.857,
            hetero_tau=0.011,
            eta_gain=2.0,
            ref_mode=0,
            B=4,
        ),
    ),
]


def main() -> int:
    res = [case(name, **kw) for name, kw in CASES]
    print(f"\n§8.3-1（逐位）: {sum(res)}/{len(res)} 通过")
    return 0 if all(res) else 1


if __name__ == "__main__":
    raise SystemExit(main())
