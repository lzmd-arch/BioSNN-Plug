# ruff: noqa: N803, N806, N812, C408, E731
"""§8.3-1 的大 N 一支：N=8836（L=94）上与 `run_spont` 逐位对拍。

**发现（2026-11-25）**：`m6_pools.run_spont` 里 `loc` 的写法是

```
loc = phi_g if fmat is None else (z[:, near_idx].mean(2) if near_idx is not None else z @ fmat)
```

而 `fmat` 只在 `N <= 4096` 时构造；`N > 4096` 时 `fmat is None` **短路**，
`near_idx` 那一支**不可达** ⇒ 全量个体的"局部场"实际是**标量 `phi_g`**，
与全局场只差一个系数（实测两参数拟合：`-3.23·phi_g + 0·loc`，两系数正是 `-(g_f+g_l)`）。

⇒ 本文件对拍的是**实际行为**（标量），内核的 `near_idx` 支持留着，
等这条修好之后再换成真邻域。

用法：`python scripts/hybrid_parity_big.py`
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("SIG_LATTICE", "94")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

import scripts.hybrid_parity as P
import scripts.m6_pools as M
from scripts.hybrid_engine import run_epoch

torch.set_num_threads(1)


def case(
    name,
    *,
    radius=12,
    g_local=2.23,
    K=4,
    seed=1234,
    TI=4,
    TS=4,
    eta_gain=2.0,
    ref_mode=0,
    pown=0.0,
    pfat=0.0,
    pcross=0.0,
    scope="all",
):
    net = M.build_pools(seed, "cpu", K)
    hist = torch.randint(0, M.V, (1, TI), generator=torch.Generator().manual_seed(7))
    near = None  # 见文件头：N>4096 时 near_idx 分支不可达
    kw = dict(
        hist_in=hist,
        net=net,
        ref_mode=ref_mode,
        g_field=1.0,
        f_target=0.08,
        i_pace=0.5,
        g_local=g_local,
        field_radius=radius,
        pool_own=pown,
        pool_fat=pfat,
        pool_cross=pcross,
    )
    _r, s_sp, _ = M.run_spont(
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
        eta_gain,
        t_spont=TS,
        record_len=TS,
        **kw,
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
        eta_gain,
        t_spont=TS,
        record_len=TI,
        record_phase="input",
        **kw,
    )
    SP = s_sp.numpy().reshape(-1, TS).astype(np.uint8)
    IN = s_in.numpy().reshape(-1, TI).astype(np.uint8)
    r_in, r_sp, rst = P.reference(
        net,
        hist,
        seed=seed,
        t_spont=TS,
        g_local=g_local,
        near_idx=near,
        eta_gain=eta_gain,
        ref_mode=ref_mode,
        pown=pown,
        pfat=pfat,
        pcross=pcross,
        field_scope=scope,
        K=K,
    )
    cfg = dict(
        scale=0.5,
        gf=1.0,
        g_local=g_local,
        near_idx=near,
        theta=0.5,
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
        hetero_tau=0.0,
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


def main() -> int:
    print(f"N={M.N} L={M.L}（标量局部场路径）")
    res = [
        case("B1 标量局部场（N=8836，near_idx 不可达）"),
        case("B2 标量局部场 + 池项", pown=0.4, pfat=0.3, pcross=0.25),
        case("B3 标量局部场 + 裂脑", scope="pool", pown=0.4),
    ]
    print(f"\n大 N 一支：{sum(res)}/{len(res)} 通过")
    return 0 if all(res) else 1


if __name__ == "__main__":
    raise SystemExit(main())
