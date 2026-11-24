# ruff: noqa: N803, N806, N812, C408, E731, SIM108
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
    pown=0.0,
    pfat=0.0,
    pcross=0.0,
    field_scope="all",
    ref_mode=1,
    K=4,
):
    """照 `run_spont` 表达式顺序的手工参考（只做前向子集）。"""
    w_in, pre, wrec, pid = net
    n = int(pid.numel())
    scale, reset, r, rho, decay, tgain, fat_rho = 0.5, 0.5, 2.0, 1.0, 0.9, 0.3, 0.9
    f_target = 0.08
    w_in = w_in * scale
    pace = torch.from_numpy(make_pace(seed, n, 0.02, 0.5))
    leak = torch.from_numpy(make_leak(seed, n, hetero_tau))
    counts = torch.bincount(pid, minlength=K).float().clamp(min=1.0)
    onehot = torch.zeros(n, K)
    onehot[torch.arange(n), pid] = 1.0 / counts[pid]
    v = torch.zeros(n)
    z = torch.zeros(n)
    rf = torch.zeros(n)
    thr = torch.zeros(n)
    gain = torch.ones(n)
    f_i = torch.full((n,), float(f_target))
    f_run = float(f_target)
    fat = torch.zeros(K)
    out_in = np.zeros((n, hist.shape[1]), np.uint8)
    out_sp = np.zeros((n, t_spont), np.uint8)

    def step(t, tok):
        nonlocal v, z, rf, thr, gain, f_i, f_run, fat
        rec = torch.zeros(n)
        for j in range(pre.shape[1]):
            rec = rec + z[pre[:, j]] * wrec[:, j]
        phk = z @ onehot
        if pfat > 0.0 or pcross > 0.0:
            fat = fat_rho * fat + (1.0 - fat_rho) * phk
        phi_g = phk.mean()
        fld = phk[pid] if (field_scope == "pool" and K > 1) else phi_g
        if tok is None:
            cur = pace - gf * fld
        else:
            cur = w_in[tok] * gain - gf * (f_run / f_target) * fld
        if pfat > 0.0:
            cur = cur - pfat * fat[pid]
        if pcross > 0.0:
            cur = cur - pcross * (fat.sum() - fat)[pid]
        if pown > 0.0:
            cur = cur - pown * phk[pid]
        nv = leak * v + cur + rec - z * reset
        fresh = (
            (nv > (theta + thr)).float() if ref_mode == 1 else ((nv - theta) / theta > 0).float()
        )
        nz = torch.where(rf > 0, torch.zeros_like(fresh), fresh)
        if ref_mode == 1:
            thr = thr * decay + tgain * nz
        rf = torch.clamp(rf + r * nz - rho, 0.0, r)
        v, z = nv, nz
        f_i = 0.9 * f_i + 0.1 * z.mean(0)
        if t % 4 == 3:
            gain = torch.clamp(gain * torch.exp(2.0 * (f_target - f_i)), 0.2, 5.0)
        f_run = 0.9 * f_run + 0.1 * float(z.mean())

    for t in range(hist.shape[1]):
        step(t, hist[0, t])
        out_in[:, t] = z.numpy().astype(np.uint8)
    for t in range(t_spont):
        step(hist.shape[1] + t, None)
        out_sp[:, t] = z.numpy().astype(np.uint8)
    return out_in, out_sp, dict(v=v.numpy(), ref=rf.numpy(), thr=thr.numpy(), f_run=f_run)


def case(
    name,
    K=4,
    seed=1234,
    TI=8,
    TS=8,
    theta=0.5,
    hetero_tau=0.0,
    gf=1.0,
    pown=0.0,
    pfat=0.0,
    pcross=0.0,
    scope="all",
    ref_mode=1,
):
    net = M.build_pools(seed, "cpu", K)
    hist = torch.randint(0, M.V, (1, TI), generator=torch.Generator().manual_seed(7))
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
    )
    _r, s_sp, _ = M.run_spont(
        seed, 0.5, 0, 0.5, 0.02, "cpu", K, scope, 0.0, 0.0, -1.0, t_spont=TS, record_len=TS, **kw
    )
    _r2, s_in, _ = M.run_spont(
        seed,
        0.5,
        0,
        0.5,
        0.02,
        "cpu",
        K,
        scope,
        0.0,
        0.0,
        -1.0,
        t_spont=TS,
        record_len=TI,
        record_phase="input",
        **kw,
    )
    SP = s_sp[0].numpy().astype(np.uint8)
    IN = s_in[0].numpy().astype(np.uint8)
    r_in, r_sp, rst = reference(
        net,
        hist,
        seed=seed,
        t_spont=TS,
        theta=theta,
        hetero_tau=hetero_tau,
        gf=gf,
        pown=pown,
        pfat=pfat,
        pcross=pcross,
        field_scope=scope,
        ref_mode=ref_mode,
        K=K,
    )
    cfg = dict(
        scale=0.5,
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
        f_target=0.08,
        ref_mode=ref_mode,
        t_spont=TS,
        seed=seed,
        p_pace=0.02,
        i_pace=0.5,
        hetero_tau=hetero_tau,
        field_scope=scope,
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
]


def main() -> int:
    res = [case(name, **kw) for name, kw in CASES]
    print(f"\n§8.3-1（逐位）: {sum(res)}/{len(res)} 通过")
    return 0 if all(res) else 1


if __name__ == "__main__":
    raise SystemExit(main())
