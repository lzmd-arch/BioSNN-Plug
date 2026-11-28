"""**GPU 持久内核 vs Rust 内核，逐位对拍**——**这份是经过验证的那一版**。

（多机制版本写到一半时把参考侧改错了，所以先退回这份**逐字未动**的实现；
要扩机制，请把下面 `main()` 里的构造**原样包成函数**、只加参数，不要重写。）

只跑 `simple` 那一档：无卷积 / 无多井 / 无胶质 / 无底噪 / 无慢层 / 无按池 τ /
无池项 / 无全局抑制 / ref_mode=0 / 无 cur_add。**全绿之后才逐个开机制**。

用法::

    python scripts/gpu_parity.py
"""

# ruff: noqa: N812, C408
from __future__ import annotations

import ctypes
import os
import pathlib
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import scripts.hybrid_engine as HE
import scripts.m6_pools as M

ROOT = pathlib.Path(os.environ.get("QS_GPU_BUILD", "D:/qs_gpu_build"))
CU_SRC = pathlib.Path(__file__).resolve().parents[1] / "research" / "sel" / "gpu" / "life_step.cu"
VCVARS = (
    r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools"
    r"\VC\Auxiliary\Build\vcvars64.bat"
)


class K(ctypes.Structure):
    _fields_ = [
        ("n", ctypes.c_int),
        ("steps_in", ctypes.c_int),
        ("steps_sp", ctypes.c_int),
        ("fan", ctypes.c_int),
        ("k2", ctypes.c_int),
        ("r", ctypes.c_int),
        ("side", ctypes.c_int),
        ("nk", ctypes.c_int),
        ("n_slow", ctypes.c_int),
        ("theta", ctypes.c_float),
        ("reset", ctypes.c_float),
        ("rr", ctypes.c_float),
        ("rho", ctypes.c_float),
        ("fat_rho", ctypes.c_float),
        ("om_fat", ctypes.c_float),
        ("pown", ctypes.c_float),
        ("pfat", ctypes.c_float),
        ("pcross", ctypes.c_float),
        ("g_inh", ctypes.c_float),
        ("glocal", ctypes.c_float),
        ("gf", ctypes.c_float),
        ("f_target", ctypes.c_float),
        ("eta_hist", ctypes.c_float),
        ("glia_gain", ctypes.c_float),
        ("glia_target", ctypes.c_float),
        ("glia_tau", ctypes.c_float),
        ("glia_mode", ctypes.c_int),
        ("gain_spont", ctypes.c_int),
        ("scope_pool", ctypes.c_int),
        ("ref_mode", ctypes.c_int),
        ("conv_gain", ctypes.c_float),
        ("basin_depth", ctypes.c_float),
        ("basin_pi", ctypes.c_float),
        ("noise_sigma", ctypes.c_float),
        ("slow_bias", ctypes.c_float),
        ("liquid_kappa", ctypes.c_float),
        ("liquid_target", ctypes.c_float),
        ("has_cur", ctypes.c_int),
        ("w_scale", ctypes.c_float),
    ]


def build_ptx() -> pathlib.Path:
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "life.cu").write_text(
        CU_SRC.read_text(encoding="utf-8"), encoding="utf-8", newline="\n"
    )
    bat = ROOT / "b_par.bat"
    bat.write_text(
        "@echo off\n"
        f'call "{VCVARS}" >nul 2>&1\n'
        f"cd /d {ROOT}\n"
        "nvcc -ptx -arch=sm_120 -fmad=false -o life.ptx life.cu\n",
        encoding="utf-8",
        newline="\n",
    )
    subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True)
    ptx = ROOT / "life.ptx"
    if not ptx.exists():
        raise RuntimeError("nvcc 失败")
    return ptx


def main() -> int:
    torch.manual_seed(0)
    seed, ts = 613, 256
    net = M.build_pools(seed, "cpu", 4)
    w_in, pre, wrec, pid = net
    n = int(pid.numel())
    fan = int(pre.shape[1])
    nk = int(pid.max().item()) + 1
    side = round(n**0.5)

    f_target = 0.08
    leak = HE.make_leak(seed, n, 0.0, 0, 500.0)  # hetero_tau=0
    pace = HE.make_pace(seed, n, 0.02, 0.5)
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
        pown=0.0,
        pfat=0.0,
        pcross=0.0,
        g_local=0.0,
        f_target=f_target,
        ref_mode=0,
        t_spont=ts,
        seed=seed,
        p_pace=0.02,
        i_pace=0.5,
        hetero_tau=0.0,
        field_scope="all",
        eta_gain=-1.0,
    )
    hist = torch.zeros(1, 1, dtype=torch.long)
    out = HE.run_epoch(net, hist, cfg)
    ref_sp = out["snaps_sp"]  # (bn, T)
    ref_v = np.array(out["state"]["v"], np.float32)

    # ── GPU ──
    ptx = build_ptx()
    dev = "cuda"

    def t32(a):
        return torch.as_tensor(np.ascontiguousarray(a, np.float32), device=dev)

    w_dev = t32(w_in.numpy() * np.float32(cfg["scale"]))
    pre_t = np.ascontiguousarray(pre.numpy().T.astype(np.uint32))  # (fan, n) fan-major
    wrec_t = np.ascontiguousarray(wrec.numpy().T.astype(np.float32))
    pre_t = np.ascontiguousarray(pre.numpy().T.astype(np.uint32))
    pid_dev = torch.as_tensor(pid.numpy().astype(np.uint32), device=dev)
    recip = np.asarray([1.0 / max(1, int((pid.numpy() == k).sum())) for k in range(nk)], np.float32)

    v = torch.zeros(n, dtype=torch.float32, device=dev)
    refc = torch.zeros(n, dtype=torch.float32, device=dev)
    z = torch.zeros(n, dtype=torch.uint8, device=dev)
    gain = torch.ones(n, dtype=torch.float32, device=dev)
    g_slow = torch.zeros(n, dtype=torch.float32, device=dev)
    gfac = torch.ones(n, dtype=torch.float32, device=dev)
    f_i = torch.full((n,), f_target, dtype=torch.float32, device=dev)
    fat = torch.zeros(nk, dtype=torch.float32, device=dev)
    f_run = torch.tensor([f_target], dtype=torch.float32, device=dev)
    conv_k = torch.zeros(1, dtype=torch.float32, device=dev)
    noise = torch.zeros(ts + 1, dtype=torch.float32, device=dev)
    cur_add = torch.zeros(1, dtype=torch.float32, device=dev)
    zf = torch.zeros(n, dtype=torch.float32, device=dev)
    conv_sm = torch.zeros(n, dtype=torch.float32, device=dev)
    rec = torch.zeros(n, dtype=torch.float32, device=dev)
    psum = torch.zeros(nk + 1, dtype=torch.float32, device=dev)
    phk = torch.zeros(nk + 1, dtype=torch.float32, device=dev)
    pmean = torch.zeros(1, dtype=torch.float32, device=dev)
    fsum = torch.zeros(1, dtype=torch.float32, device=dev)
    basin_buf = torch.zeros(n, dtype=torch.float32, device=dev)
    snaps = torch.zeros(ts + 1, n, dtype=torch.uint8, device=dev)

    kp = K(
        n=n,
        steps_in=1,
        steps_sp=ts,
        fan=fan,
        k2=1,
        r=0,
        side=side,
        nk=nk,
        n_slow=0,
        theta=0.5,
        reset=0.5,
        rr=2.0,
        rho=1.0,
        fat_rho=0.9,
        om_fat=0.1,
        pown=0.0,
        pfat=0.0,
        pcross=0.0,
        g_inh=0.0,
        glocal=0.0,
        gf=0.2,
        f_target=f_target,
        eta_hist=2.0,
        glia_gain=0.0,
        glia_target=0.0,
        glia_tau=100.0,
        glia_mode=3,
        gain_spont=0,
        scope_pool=0,
        ref_mode=0,
        conv_gain=0.0,
        basin_depth=0.0,
        basin_pi=0.0,
        noise_sigma=0.0,
        slow_bias=0.0,
        liquid_kappa=0.0,
        liquid_target=0.06,
        has_cur=0,
        w_scale=1.0,
    )

    cu = ctypes.CDLL("nvcuda.dll")
    for nm in ("cuInit", "cuModuleLoadData", "cuModuleGetFunction", "cuLaunchKernel"):
        getattr(cu, nm).restype = ctypes.c_int
    assert cu.cuInit(0) == 0
    mod = ctypes.c_void_p()
    assert cu.cuModuleLoadData(ctypes.byref(mod), ptx.read_bytes()) == 0
    fn = ctypes.c_void_p()
    assert cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"life_step") == 0

    args = [
        v,
        refc,
        z,
        gain,
        g_slow,
        gfac,
        f_i,
        fat,
        f_run,
        t32(leak),
        t32(pace),
        w_dev,
        torch.zeros(1, dtype=torch.uint32, device=dev),
        torch.as_tensor(pre_t, device=dev),
        t32(wrec_t),
        pid_dev,
        t32(recip),
        conv_k,
        noise,
        cur_add,
        zf,
        conv_sm,
        rec,
        psum,
        phk,
        pmean,
        fsum,
        basin_buf,
        snaps,
    ]
    holders = [ctypes.c_void_p(int(a.data_ptr())) for a in args]
    kv = ctypes.cast(ctypes.byref(kp), ctypes.c_void_p)
    arr = (ctypes.c_void_p * (len(holders) + 1))(
        *[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders], kv
    )
    # ── 先跑**一次**做对拍（状态会被改写，所以必须排在计时之前）──
    rc = cu.cuLaunchKernel(fn, 1, 1, 1, n, 1, 1, 0, None, arr, None)
    assert rc == 0, f"cuLaunchKernel rc={rc}"
    torch.cuda.synchronize()
    gpu_sp = snaps[1:].T.cpu().numpy()
    gpu_v = v.cpu().numpy()
    same_sp = np.array_equal(ref_sp.view(np.uint8), gpu_sp.view(np.uint8))
    same_v = np.array_equal(ref_v.view(np.uint32), gpu_v.view(np.uint32))

    # ── 计时：状态已被跑过一次，重复 5 次只为拿量级 ──
    us = []
    for _ in range(5):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        rc = cu.cuLaunchKernel(fn, 1, 1, 1, n, 1, 1, 0, None, arr, None)
        e1.record()
        torch.cuda.synchronize()
        assert rc == 0, f"cuLaunchKernel rc={rc}"
        us.append(e0.elapsed_time(e1) * 1e3 / (ts + 1))
    us.sort()
    print(
        f"GPU 内核：{us[len(us) // 2]:.2f} µs/步 ⇒ {1e6 / us[len(us) // 2] / 1000:.1f} kHz"
        f"（最小机制集，{(ts + 1)} 步/次）"
    )

    nbad = int((ref_sp != gpu_sp).sum())
    print(f"自发期 snaps 逐位: {'一致' if same_sp else f'不一致（{nbad} 个元素）'}")
    print(f"末态 v 逐位: {'一致' if same_v else '不一致'}")
    if not same_v:
        d = np.abs(ref_v - gpu_v)
        i = int(d.argmax())
        print(f"  max|Δv|={d.max():.3e}  idx={i}  rust={ref_v[i]!r} gpu={gpu_v[i]!r}")
        m = ref_v.view(np.uint32) != gpu_v.view(np.uint32)
        print(f"  不同元素 {int(m.sum())}/{n}")
    return 0 if (same_sp and same_v) else 1


if __name__ == "__main__":
    raise SystemExit(main())
