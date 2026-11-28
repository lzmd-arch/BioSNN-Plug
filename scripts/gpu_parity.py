"""**GPU 持久内核 vs Rust 内核，逐个机制逐位对拍**。

每个 case 都从同一初态跑同样步数，比 `snaps`（自发期）与末态 `v` 的**每一个比特**。
只有全绿，才谈得上"每个功能都在"。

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

import scripts.hybrid_engine as HE  # noqa: E402
import scripts.m6_pools as M  # noqa: E402

ROOT = pathlib.Path(os.environ.get("QS_GPU_BUILD", "D:/qs_gpu_build"))
CU_SRC = pathlib.Path(__file__).resolve().parents[1] / "research" / "sel" / "gpu" / "life_step.cu"
VCVARS = (
    r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools"
    r"\VC\Auxiliary\Build\vcvars64.bat"
)
SEED, TS = 613, 256
F_TARGET = 0.08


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


class Ctx:
    def __init__(self, cu, fn, net, n, fan, nk, side):
        self.cu, self.fn, self.net = cu, fn, net
        self.n, self.fan, self.nk, self.side = n, fan, nk, side
        self.dev = "cuda"

    def t32(self, a):
        return torch.as_tensor(np.ascontiguousarray(a, np.float32), device=self.dev)

    def run_case(self, name, cfg_over, conv_k=None, noise=None, basin_pi=0.0):
        n, nk, fan = self.n, self.nk, self.fan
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
            f_target=F_TARGET,
            ref_mode=0,
            t_spont=TS,
            seed=SEED,
            p_pace=0.02,
            i_pace=0.5,
            hetero_tau=0.0,
            field_scope="all",
            eta_gain=-1.0,
        )
        cfg.update(cfg_over)
        hist = torch.zeros(1, 1, dtype=torch.long)
        out = HE.run_epoch(self.net, hist, cfg)
        ref_sp = out["snaps_sp"]
        ref_v = np.array(out["state"]["v"], np.float32)

        n_slow = round(float(cfg.get("slow_frac", 0.0)) * n)
        leak = HE.make_leak(
            SEED, n, float(cfg["hetero_tau"]), n_slow, float(cfg.get("slow_tau", 500.0))
        )
        pace = HE.make_pace(SEED, n, float(cfg["p_pace"]), float(cfg["i_pace"]))
        w_in, pre, wrec, pid = self.net
        pre_t = np.ascontiguousarray(pre.numpy().T.astype(np.uint32))
        wrec_t = np.ascontiguousarray(wrec.numpy().T.astype(np.float32))
        pid_np = pid.numpy()
        recip = np.asarray([1.0 / max(1, int((pid_np == k).sum())) for k in range(nk)], np.float32)
        cr = int(cfg.get("conv_radius", 0))
        cg = float(cfg.get("conv_gain", 0.0))
        r = cr if (cg != 0.0 and cr > 0) else 0
        k2 = 2 * r + 1
        ck = np.zeros(1, np.float32) if conv_k is None else np.asarray(conv_k, np.float32).ravel()
        nz = (
            np.zeros(TS + 1, np.float32) if noise is None else np.asarray(noise, np.float32).ravel()
        )

        dev = self.dev
        v = torch.zeros(n, dtype=torch.float32, device=dev)
        refc = torch.zeros(n, dtype=torch.float32, device=dev)
        z = torch.zeros(n, dtype=torch.uint8, device=dev)
        gain = torch.ones(n, dtype=torch.float32, device=dev)
        g_slow = torch.zeros(n, dtype=torch.float32, device=dev)
        gfac = torch.ones(n, dtype=torch.float32, device=dev)
        f_i = torch.full((n,), F_TARGET, dtype=torch.float32, device=dev)
        fat = torch.zeros(nk, dtype=torch.float32, device=dev)
        f_run = torch.tensor([F_TARGET], dtype=torch.float32, device=dev)
        zf = torch.zeros(n, dtype=torch.float32, device=dev)
        conv_sm = torch.zeros(n, dtype=torch.float32, device=dev)
        rec = torch.zeros(n, dtype=torch.float32, device=dev)
        basin_buf = torch.zeros(n, dtype=torch.float32, device=dev)
        psum = torch.zeros(nk + 1, dtype=torch.float32, device=dev)
        phk = torch.zeros(nk + 1, dtype=torch.float32, device=dev)
        pmean = torch.zeros(1, dtype=torch.float32, device=dev)
        fsum = torch.zeros(1, dtype=torch.float32, device=dev)
        snaps = torch.zeros(TS + 1, n, dtype=torch.uint8, device=dev)

        kp = K(
            n=n,
            steps_in=1,
            steps_sp=TS,
            fan=fan,
            k2=k2,
            r=r,
            side=self.side,
            nk=nk,
            n_slow=n_slow,
            theta=0.5,
            reset=0.5,
            rr=2.0,
            rho=1.0,
            fat_rho=0.9,
            om_fat=0.1,
            pown=float(cfg["pown"]),
            pfat=float(cfg["pfat"]),
            pcross=float(cfg["pcross"]),
            g_inh=float(cfg.get("g_inh", 0.0)),
            glocal=float(cfg["g_local"]),
            gf=0.2,
            f_target=F_TARGET,
            eta_hist=2.0,
            glia_gain=float(cfg.get("glia_gain", 0.0)),
            glia_target=float(cfg.get("glia_target", 0.0)),
            glia_tau=float(cfg.get("glia_tau", 100.0)),
            glia_mode=int(cfg.get("glia_mode", 3)),
            gain_spont=0,
            scope_pool=0,
            ref_mode=0,
            conv_gain=cg if r else 0.0,
            basin_depth=float(cfg.get("basin_depth", 0.0)),
            basin_pi=float(basin_pi),
            noise_sigma=float(cfg.get("noise_sigma", 0.0)),
            slow_bias=float(cfg.get("slow_bias", 0.0)),
            liquid_kappa=float(cfg.get("pool_tau_kappa", 0.0)),
            liquid_target=float(cfg.get("pool_tau_target", 0.06)),
            has_cur=0,
            w_scale=1.0,
        )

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
            self.t32(leak),
            self.t32(pace),
            self.t32(w_in.numpy() * np.float32(cfg["scale"])),
            torch.zeros(1, dtype=torch.uint32, device=dev),
            torch.as_tensor(pre_t, device=dev),
            self.t32(wrec_t),
            torch.as_tensor(pid_np.astype(np.uint32), device=dev),
            self.t32(recip),
            self.t32(ck),
            self.t32(nz),
            torch.zeros(1, dtype=torch.float32, device=dev),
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
        rc = self.cu.cuLaunchKernel(self.fn, 1, 1, 1, n, 1, 1, 0, None, arr, None)
        assert rc == 0, f"cuLaunchKernel rc={rc}"
        torch.cuda.synchronize()

        us = []
        for _ in range(3):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            self.cu.cuLaunchKernel(self.fn, 1, 1, 1, n, 1, 1, 0, None, arr, None)
            e1.record()
            torch.cuda.synchronize()
            us.append(e0.elapsed_time(e1) * 1e3 / (TS + 1))
        us.sort()

        gpu_sp = snaps[1:].T.cpu().numpy()
        gpu_v = v.cpu().numpy()
        ok_sp = np.array_equal(ref_sp.view(np.uint8), gpu_sp.view(np.uint8))
        ok_v = np.array_equal(ref_v.view(np.uint32), gpu_v.view(np.uint32))
        nd = int((ref_sp != gpu_sp).sum())
        flag = "OK" if (ok_sp and ok_v) else "BAD"
        print(
            f"  [{flag}] {name:<24} snaps {'同' if ok_sp else f'差{nd}'}  "
            f"v {'同' if ok_v else '差'}  {us[1]:.2f} µs/步"
        )
        return ok_sp and ok_v


def main() -> int:
    _ = torch.zeros(1, device="cuda")  # 先建主上下文，否则 cuModuleLoadData 失败
    ptx = build_ptx()
    net = M.build_pools(SEED, "cpu", 4)
    n = int(net[3].numel())
    fan = int(net[1].shape[1])
    nk = int(net[3].max().item()) + 1
    side = round(n**0.5)
    cu = ctypes.CDLL("nvcuda.dll")
    for nm in ("cuInit", "cuModuleLoadData", "cuModuleGetFunction", "cuLaunchKernel"):
        getattr(cu, nm).restype = ctypes.c_int
    assert cu.cuInit(0) == 0
    mod = ctypes.c_void_p()
    assert cu.cuModuleLoadData(ctypes.byref(mod), ptx.read_bytes()) == 0
    fn = ctypes.c_void_p()
    assert cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"life_step") == 0
    ctx = Ctx(cu, fn, net, n, fan, nk, side)

    print(f"逐个机制逐位对拍（n={n}, fan={fan}, nk={nk}, {TS + 1} 步/例）")
    res = []
    res.append(ctx.run_case("基线（最小集）", {}))
    res.append(
        ctx.run_case(
            "+ 卷积 r=1", dict(conv_radius=1, conv_gain=-0.27), conv_k=HE.make_conv_kernel(1)
        )
    )
    res.append(
        ctx.run_case("+ 多井", dict(basin_depth=0.10, basins=3.0), basin_pi=np.float32(np.pi * 3.0))
    )
    res.append(ctx.run_case("+ 胶质 mode3", dict(glia_gain=0.2, glia_target=0.06, glia_mode=3)))
    res.append(ctx.run_case("+ 慢层 8%", dict(slow_frac=0.08, slow_tau=200.0, slow_bias=0.05)))
    res.append(
        ctx.run_case("+ 池项+按池τ", dict(pown=0.4, pfat=0.3, pcross=0.25, pool_tau_kappa=0.5))
    )
    res.append(
        ctx.run_case(
            "+ 底噪",
            dict(noise_sigma=0.10),
            noise=np.random.default_rng(0).standard_normal(TS + 1).astype(np.float32),
        )
    )
    print(f"\n{sum(res)}/{len(res)} 例逐位一致")
    return 0 if all(res) else 1


if __name__ == "__main__":
    raise SystemExit(main())
