"""**GPU 持久内核 vs Rust 内核，逐位对拍**——按机制逐个开。

本文件是 **已验证那一版**（`9c203d13`）**原样包成函数**的产物：`run_case()` 的
构造逻辑与那份单例脚本**逐字相同**，只是把写死的值换成 `cfg` 里的值、并加了
`steps_in` 一个参数。**不要重写构造**——上一轮重写参考侧，得出过一份假的 0/7。

覆盖的机制（每例只开一项，失败可归因）：

    baseline  最小机制集（无卷积/多井/胶质/慢层/池项/底噪）
    conv      `conv_radius=3, conv_gain=-0.307`
    basin     `basin_depth=0.052, basins=2`
    glia      `glia_gain=0.2, glia_target=0.06, glia_mode=3`（复发回路增益）
    slow      `slow_frac=0.08, slow_tau=10.75, slow_bias=-0.416`
    pools     `pown=0.3, pfat=0.3, pcross=0.1, field_scope=pool`
    liquid    `pool_tau_kappa=0.361`
    noise     `noise_sigma=0.02`
    ginh      `g_inh=0.15`（全局抑制）
    cur       `cur_add` 逐神经元斜线（外置驱动）
    input8    输入期 8 步（考 `f_run` / `s_field` 的 f64 语义）
    all       以上全开（她真实基因组的那一套）

数值取的是 `scripts/steprate_bench.py` 里她真实基因组的同款量级。

用法::

    python scripts/gpu_parity.py            # 全部 10 例
    python scripts/gpu_parity.py conv noise # 只跑指定几例
"""

# ruff: noqa: N812, C408
from __future__ import annotations

import ctypes
import math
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
        # 追加在末尾：前面所有偏移不变（与 .cu 里同名 double 三连一一对应）
        ("gf_d", ctypes.c_double),
        ("glocal_d", ctypes.c_double),
        ("f_target_d", ctypes.c_double),
        ("do_reset", ctypes.c_int),
        ("nidx_r", ctypes.c_int),
        ("nidx_k", ctypes.c_int),
        # 局部场的环面回绕掩码（`side - 1`）
        ("side_mask", ctypes.c_int),
        ("ck", ctypes.c_float * 81),
        # **她的更新律**（2026-11-30）：字节码 + 常量池 + 每步的标量槽。
        # `law_on == 0` 时内核整段跳过 ⇒ 与没有律时逐位相同。
        ("law_on", ctypes.c_int),
        ("law_nslot", ctypes.c_int),
        ("law_code", ctypes.c_void_p),
        ("law_consts", ctypes.c_void_p),
        ("law_slots", ctypes.c_void_p),
        # **字典式律**：五个固定项，按 dict 顺序累加（顺序不对就不逐位）
        ("ldict_n", ctypes.c_int),
        ("ldict_ty", ctypes.c_ubyte * 8),
        ("ldict_co", ctypes.c_float * 8),
        # b>1：grid=b 块、一块一行、集群一起同步（2026-11-30）
        ("b", ctypes.c_int),
        # 复值引擎（2026-11-30）：cplx==0 时内核整段跳过
        ("cplx", ctypes.c_int),
        ("cwx", ctypes.c_void_p),
        ("swx", ctypes.c_void_p),
    ]


class _CluDim(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint), ("y", ctypes.c_uint), ("z", ctypes.c_uint)]


class _AttrVal(ctypes.Union):
    _fields_ = [("pad", ctypes.c_char * 64), ("clusterDim", _CluDim)]


class _LaunchAttr(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_char * 4), ("value", _AttrVal)]


class _LaunchCfg(ctypes.Structure):
    _fields_ = [
        ("gridDimX", ctypes.c_uint),
        ("gridDimY", ctypes.c_uint),
        ("gridDimZ", ctypes.c_uint),
        ("blockDimX", ctypes.c_uint),
        ("blockDimY", ctypes.c_uint),
        ("blockDimZ", ctypes.c_uint),
        ("sharedMemBytes", ctypes.c_uint),
        ("hStream", ctypes.c_void_p),
        ("attrs", ctypes.POINTER(_LaunchAttr)),
        ("numAttrs", ctypes.c_uint),
    ]


def launch_kernel(cu, fn, b, n, stream, arr):
    """b==1 走普通启动（集群维度默认 1）；b>1 用 `cuLaunchKernelEx` 把
    集群维度设成 b —— 这样内核里的 `this_cluster().sync()` 才真的跨块。"""
    if b <= 1:
        return cu.cuLaunchKernel(fn, 1, 1, 1, n, 1, 1, 0, stream, arr, None)
    at = _LaunchAttr()
    at.id = 4  # CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    at.value.clusterDim.x = b
    at.value.clusterDim.y = 1
    at.value.clusterDim.z = 1
    cf = _LaunchCfg(b, 1, 1, n, 1, 1, 0, stream, ctypes.pointer(at), 1)
    return cu.cuLaunchKernelEx(ctypes.byref(cf), fn, arr, None)


#: 邻域偏移表的上传签名（同一份表只传一次）
_NB: dict = {}


def upload_nb(cu, mod, offs) -> None:
    """把 (dy,dx) 偏移对写进 `__constant__ int g_nb[512]`。

    椭圆邻域在环面上是**固定模板**（每个神经元同一组偏移），所以不必传 n×nidx_k 的
    索引表；主机侧从 `make_near_idx` 的第 0 行直接提。整条 warp 同址 ⇒ 常量广播。
    """
    a = np.ascontiguousarray(np.asarray(offs, np.int32).reshape(-1))
    sig = (int(a.size), hash(a.tobytes()))
    if _NB.get("sig") == sig:
        return
    cu.cuModuleGetGlobal_v2.restype = ctypes.c_int
    dptr = ctypes.c_void_p()
    nb = ctypes.c_size_t()
    rc = cu.cuModuleGetGlobal_v2(ctypes.byref(dptr), ctypes.byref(nb), mod, b"g_nb")
    if rc != 0:
        raise RuntimeError(f"找不到 g_nb 符号（rc={rc}）")
    buf = np.zeros(512, np.int32)
    buf[: min(512, a.size)] = a[:512]
    cp = getattr(cu, "cuMemcpyHtoD_v2", None) or getattr(cu, "cuMemcpyHtoD")  # noqa: B009
    cp.restype = ctypes.c_int
    cp.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    rc = cp(dptr, buf.ctypes.data_as(ctypes.c_void_p), 512 * 4)
    if rc != 0:
        raise RuntimeError(f"g_nb 上传失败（rc={rc}）")
    _NB["sig"] = sig


def upload_ck(cu, mod, ck_np) -> None:
    """把卷积核权重写进 `__constant__ float g_ck[16]`（零 LSU 指令的广播读）。"""
    cu.cuModuleGetGlobal_v2.restype = ctypes.c_int
    dptr = ctypes.c_void_p()
    nb = ctypes.c_size_t()
    rc = cu.cuModuleGetGlobal_v2(ctypes.byref(dptr), ctypes.byref(nb), mod, b"g_ck")
    if rc != 0:
        raise RuntimeError(f"找不到 g_ck 符号（rc={rc}）")
    a = np.zeros(81, np.float32)
    k = np.ascontiguousarray(ck_np, np.float32).reshape(-1)
    if k.size > 81:
        return  # r > 4 走通用循环（读指针），用不到常量内存
    a[: k.size] = k
    # **驱动 API 的拷贝函数带版本后缀**：`cuMemcpyHtoD` 在驱动里叫 `_v2`
    cp = getattr(cu, "cuMemcpyHtoD_v2", None) or getattr(cu, "cuMemcpyHtoD")  # noqa: B009
    cp.restype = ctypes.c_int
    cp.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    rc = cp(dptr, a.ctypes.data_as(ctypes.c_void_p), 81 * 4)
    if rc != 0:
        raise RuntimeError(f"g_ck 上传失败（rc={rc}）")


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
        "nvcc -cubin -arch=sm_120 -fmad=false -Xcompiler /Zc:preprocessor -std=c++17 -o life.cubin life.cu\n"
        "if errorlevel 1 (echo NVCC_FAIL)\n",
        encoding="utf-8",
        newline="\n",
    )
    r = subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True)
    ptx = ROOT / "life.cubin"
    if not ptx.exists() or "NVCC_FAIL" in (r.stdout or ""):
        raise RuntimeError(f"nvcc 失败：{r.stdout[-600:]}\n{r.stderr[-600:]}")
    return ptx


#: 基线配置：**与已验证脚本逐字相同**。每个用例只在它上面加一项。
BASE_CFG = dict(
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
    f_target=0.08,
    ref_mode=0,
    seed=613,
    p_pace=0.02,
    i_pace=0.5,
    hetero_tau=0.0,
    field_scope="all",
    eta_gain=-1.0,
    # 机制项（默认关）
    conv_radius=0,
    conv_gain=0.0,
    basin_depth=0.0,
    basins=1.0,
    glia_gain=0.0,
    glia_target=0.0,
    glia_tau=100.0,
    glia_mode=3,
    slow_frac=0.0,
    slow_tau=500.0,
    slow_bias=0.0,
    pool_tau_kappa=0.0,
    pool_tau_target=0.06,
    noise_sigma=0.0,
    g_inh=0.0,
    cur_add=None,
)


def run_case(
    name: str,
    over: dict | None = None,
    *,
    steps_in: int = 1,
    ts: int = 256,
    law_prog=None,
    b: int = 1,
) -> dict:
    """跑一例：参考侧 `HE.run_epoch`（Rust 内核） vs GPU 持久内核，逐位比。"""
    torch.manual_seed(0)
    seed = int(BASE_CFG["seed"])
    cfg = dict(BASE_CFG)
    cfg.update(over or {})
    cfg0 = cfg
    cfg["t_spont"] = ts
    net = M.build_pools(seed, "cpu", int(cfg0.get("_k", 4)))
    w_in, pre, wrec, pid = net
    n = int(pid.numel())
    fan = int(pre.shape[1])
    nk = int(pid.max().item()) + 1
    side = round(n**0.5)
    n_slow = round(float(cfg["slow_frac"]) * n)
    # `cur_add="ramp"` 是占位：逐神经元一条斜线，**两侧必须用同一份**（所以在这里定）
    if isinstance(cfg.get("cur_add"), str):
        cfg["cur_add"] = np.linspace(-0.05, 0.05, n, dtype=np.float32)

    leak = HE.make_leak(seed, n, cfg["hetero_tau"], n_slow, cfg["slow_tau"])
    cfg["leak"] = leak  # 两侧必须用**同一份**漏电系数
    pace = HE.make_pace(seed, n, cfg["p_pace"], cfg["i_pace"])
    f_target = 0.08
    cfg["f_target"] = f_target
    hist = torch.randint(
        0, w_in.shape[0], (b, steps_in), generator=torch.Generator().manual_seed(7)
    )

    # ── 参考侧：**必须显式走 Rust 内核** ──
    # （`hybrid_engine.run_epoch` 现在默认会把覆盖内的配置转给 GPU，那样就成了自比自）
    _prev = os.environ.get("QS_STEP_BACKEND")
    os.environ["QS_STEP_BACKEND"] = "cpu"
    try:
        out = HE.run_epoch(net, hist, cfg)
    finally:
        if _prev is None:
            os.environ.pop("QS_STEP_BACKEND", None)
        else:
            os.environ["QS_STEP_BACKEND"] = _prev
    ref_sp = out["snaps_sp"]  # (bn, T)
    ref_v = np.array(out["state"]["v"], np.float32)
    ref_fi = np.array(out["f_i"], np.float32)
    ref_gain = np.array(out["state"]["gain"], np.float32)
    ref_frun = np.float64(out["state"]["f_run"])

    # ── GPU ──
    ptx = build_ptx()
    dev = "cuda"

    def t32(a):
        return torch.as_tensor(np.ascontiguousarray(a, np.float32), device=dev)

    w_dev = t32(w_in.numpy() * np.float32(cfg["scale"]))
    pre_t = np.ascontiguousarray(pre.numpy().T.astype(np.uint16))  # (fan, n) fan-major
    wrec_t = np.ascontiguousarray(wrec.numpy().T.astype(np.float32))
    pid_dev = torch.as_tensor(pid.numpy().astype(np.uint32), device=dev)
    recip = np.asarray([1.0 / max(1, int((pid.numpy() == k).sum())) for k in range(nk)], np.float32)

    # 机制：与 `_run_epoch_proc` 逐条同式
    _sigma = float(cfg["noise_sigma"])
    _c_gain = float(cfg["conv_gain"])
    _c_r = int(cfg["conv_radius"])
    if _c_gain != 0.0 and _c_r > 0:
        conv_k_np = np.ascontiguousarray(HE.make_conv_kernel(_c_r), np.float32)
    else:
        conv_k_np = np.zeros(1, np.float32)
    _b_depth = float(cfg["basin_depth"])
    _b_pi = float(np.float32(math.pi * float(cfg["basins"])))
    _g_gain = float(cfg["glia_gain"])
    if _sigma != 0.0:
        noise_np = HE._noise_seq(seed, b, n, steps_in + ts)
    else:
        noise_np = np.zeros(1, np.float32)

    bn = b * n
    v = torch.zeros(bn, dtype=torch.float32, device=dev)
    refc = torch.zeros(bn, dtype=torch.float32, device=dev)
    z = torch.zeros(bn, dtype=torch.uint8, device=dev)
    # `gain` / `f_i` 是 **n 长**：跨行共享、按批均值更新（照 Rust 的 `hist_gain_*`）
    gain = torch.ones(n, dtype=torch.float32, device=dev)
    g_slow = torch.zeros(bn, dtype=torch.float32, device=dev)
    gfac = torch.ones(bn, dtype=torch.float32, device=dev)
    f_i = torch.full((n,), f_target, dtype=torch.float32, device=dev)
    fat = torch.zeros(b * nk, dtype=torch.float32, device=dev)
    wim = torch.zeros(bn, dtype=torch.float32, device=dev)
    pxv = torch.zeros(bn, dtype=torch.float32, device=dev)
    pyv = torch.zeros(bn, dtype=torch.float32, device=dev)
    # **f64**：Rust 的 `f_run` 是 f64，EMA 也在 f64 里算
    f_run = torch.tensor([f_target], dtype=torch.float64, device=dev)
    conv_k = t32(conv_k_np)
    noise = torch.as_tensor(np.ascontiguousarray(noise_np), device=dev)
    hist_dev = torch.as_tensor(
        np.ascontiguousarray(hist.numpy().astype(np.uint32).reshape(-1)), device=dev
    )
    _cur = cfg.get("cur_add")
    cur_add = (
        torch.zeros(1, dtype=torch.float32, device=dev)
        if _cur is None
        else t32(np.asarray(_cur, np.float32).reshape(-1))
    )
    zf = torch.zeros(2 * bn, dtype=torch.float32, device=dev)  # 双缓冲（见 .cu）
    conv_sm = torch.zeros(n, dtype=torch.float32, device=dev)
    rec = torch.zeros(n, dtype=torch.float32, device=dev)
    psum = torch.zeros(nk + 1, dtype=torch.float32, device=dev)
    phk = torch.zeros(nk + 1, dtype=torch.float32, device=dev)
    pmean = torch.zeros(1, dtype=torch.float32, device=dev)
    fsum = torch.zeros(1, dtype=torch.float32, device=dev)
    basin_buf = torch.zeros(bn, dtype=torch.float32, device=dev)
    snaps = torch.zeros(steps_in + ts, bn, dtype=torch.uint8, device=dev)
    # 跨行交换缓冲（双缓冲，奇偶按步号）
    g_cnt = torch.zeros(3 * b * (nk + 2), dtype=torch.int32, device=dev)
    g_z = torch.zeros(2 * bn, dtype=torch.uint8, device=dev)

    kp = K(
        n=n,
        steps_in=steps_in,
        steps_sp=ts,
        fan=fan,
        k2=(2 * _c_r + 1) if _c_r > 0 else 1,
        r=_c_r,
        side=side,
        nk=nk,
        n_slow=n_slow,
        theta=float(np.float32(cfg["theta"])),
        reset=float(np.float32(cfg["reset"])),
        rr=float(np.float32(cfg["r"])),
        rho=float(np.float32(cfg["rho"])),
        fat_rho=float(np.float32(cfg["fat_rho"])),
        om_fat=float(np.float32(1.0 - cfg["fat_rho"])),
        pown=float(np.float32(cfg["pown"])),
        pfat=float(np.float32(cfg["pfat"])),
        pcross=float(np.float32(cfg["pcross"])),
        g_inh=float(np.float32(cfg.get("g_inh", 0.0))),
        glocal=float(np.float32(cfg["g_local"])),
        gf=float(np.float32(cfg["gf"])),
        f_target=f_target,
        eta_hist=2.0 if float(cfg.get("eta_gain", -1.0)) < 0.0 else float(cfg["eta_gain"]),
        glia_gain=float(np.float32(_g_gain)),
        glia_target=float(np.float32(cfg["glia_target"])),
        glia_tau=float(np.float32(cfg["glia_tau"])),
        glia_mode=int(cfg["glia_mode"]),
        gain_spont=1 if float(cfg.get("eta_gain", -1.0)) >= 0.0 else 0,
        scope_pool=1 if str(cfg["field_scope"]) == "pool" else 0,
        ref_mode=int(cfg["ref_mode"]),
        conv_gain=float(np.float32(_c_gain)),
        basin_depth=float(np.float32(_b_depth)),
        basin_pi=_b_pi,
        noise_sigma=float(np.float32(_sigma)),
        slow_bias=float(np.float32(cfg["slow_bias"])),
        liquid_kappa=float(np.float32(cfg["pool_tau_kappa"])),
        liquid_target=float(np.float32(cfg["pool_tau_target"])),
        has_cur=0 if _cur is None else 1,
        w_scale=1.0,
        gf_d=float(cfg["gf"]),
        glocal_d=float(cfg["g_local"]),
        f_target_d=float(f_target),
        do_reset=0,
    )

    # 卷积权重进内核参数（最多 81 个，r ≤ 4）
    _ckflat = np.ascontiguousarray(conv_k_np, np.float32).reshape(-1)
    for _q in range(min(81, _ckflat.size)):
        kp.ck[_q] = float(_ckflat[_q])
    # **仅供剖析**：`_kp_over` 可以覆盖 K 的任意字段（对拍时不要用）
    for _k, _v in (cfg.get("_kp_over") or {}).items():
        setattr(kp, _k, _v)

    # **她的更新律**（2026-11-30）：字节码 / 常量池 / 每步标量槽。
    # 给了 `law_prog` 就打开；不给时 `law_on = 0`，与旧路径逐位相同。
    if law_prog is not None:
        _nsl = max(1, len(law_prog.scalar_srcs))
        _ns = max(int(steps_in), int(ts))
        _slots = np.zeros((_ns, _nsl), np.float32)
        if law_prog.scalar_srcs:  # 没有标量槽时 `scalar_values` 返回空元组
            for _tl in range(_ns):
                _slots[_tl] = law_prog.scalar_values(float(_tl))
        _lcode = torch.as_tensor(np.ascontiguousarray(law_prog.code, np.uint32), device=dev)
        _lcnst = torch.as_tensor(np.ascontiguousarray(law_prog.consts, np.float32), device=dev)
        _lslot = torch.as_tensor(_slots, device=dev)
        kp.law_on = 1
        kp.law_nslot = _nsl
        kp.law_code = int(_lcode.data_ptr())
        kp.law_consts = int(_lcnst.data_ptr())
        kp.law_slots = int(_lslot.data_ptr())
        _law_hold = (_lcode, _lcnst, _lslot)  # 必须活到 launch 之后（别名即引用）
    else:
        kp.law_on = 0
    kp.b = b
    # 复值引擎：cos/sin 必须由 torch 算（numpy 的实现差 ulp）
    _om = cfg.get("omega")
    if _om is not None:
        _ot = torch.as_tensor(np.asarray(_om, np.float32), dtype=torch.float32)
        _cx = torch.cos(_ot).numpy().astype(np.float32)
        _sx = torch.sin(_ot).numpy().astype(np.float32)
        _cxd = t32(_cx)
        _sxd = t32(_sx)
        kp.cplx = 1
        kp.cwx = int(_cxd.data_ptr())
        kp.swx = int(_sxd.data_ptr())
        _cplx_hold = (_cxd, _sxd)
    else:
        kp.cplx = 0

    cu = ctypes.CDLL("nvcuda.dll")
    for nm in ("cuInit", "cuModuleLoadData", "cuModuleGetFunction", "cuLaunchKernel"):
        getattr(cu, nm).restype = ctypes.c_int
    _ = torch.zeros(1, device="cuda")  # 先把主上下文建起来
    assert cu.cuInit(0) == 0
    mod = ctypes.c_void_p()
    assert cu.cuModuleLoadData(ctypes.byref(mod), ptx.read_bytes()) == 0
    fn = ctypes.c_void_p()
    assert cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"life_step") == 0
    # **把共享内存 carveout 压到最小、把 L1 放到最大**：我们只用 8 KB 共享，但状态数组
    # （v/ref/ gain/f_i/g_slow/zf/noise/snaps…）加起来 ~80 KB，全靠 L1 兜着。
    # 驱动默认的 carveout 可能把 L1 挤到装不下 ⇒ 每一次访存都掉到 L2（这正是"一步耗时
    # 对 n 完全不敏感"那种纯串行延迟的形状）。属性 9 = PREFERRED_SHARED_MEMORY_CARVEOUT。
    cu.cuFuncSetAttribute.restype = ctypes.c_int
    rc_attr = cu.cuFuncSetAttribute(fn, ctypes.c_int(9), ctypes.c_int(0))
    if rc_attr != 0:
        print(f"[gpu] cuFuncSetAttribute(carveout) rc={rc_attr}（忽略）")
    upload_ck(cu, mod, conv_k_np)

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
        wim,
        pxv,
        pyv,
        t32(leak),
        t32(pace),
        w_dev,
        hist_dev,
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
        g_cnt,
        g_z,
    ]
    holders = [ctypes.c_void_p(int(a.data_ptr())) for a in args]
    kv = ctypes.cast(ctypes.byref(kp), ctypes.c_void_p)
    arr = (ctypes.c_void_p * (len(holders) + 1))(
        *[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders], kv
    )

    # ── 先跑**一次**做对拍（状态会被改写，所以必须排在计时之前）──
    # **必须发到 torch 的当前流**：发到 stream 0 的话，之后每一次 torch 的拷贝
    # 都要和 legacy 流隐式同步一次（实测每纪元多花 ~1.4 ms）。
    _st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    rc = launch_kernel(cu, fn, b, n, _st, arr)
    assert rc == 0, f"cuLaunchKernel rc={rc}"
    torch.cuda.synchronize()
    gpu_sp = snaps[steps_in:].T.cpu().numpy()
    gpu_v = v.cpu().numpy()
    gpu_gain = gain.cpu().numpy()
    gpu_frun = np.float64(f_run.item())
    gpu_fi = f_i.cpu().numpy()
    same_sp = np.array_equal(ref_sp.view(np.uint8), gpu_sp.view(np.uint8))
    same_v = np.array_equal(ref_v.view(np.uint32), gpu_v.view(np.uint32))
    same_gain = np.array_equal(ref_gain.view(np.uint32), gpu_gain.view(np.uint32))
    same_fi = np.array_equal(ref_fi.view(np.uint32), gpu_fi.view(np.uint32))
    same_fr = np.array_equal(
        np.array([ref_frun]).view(np.uint64), np.array([gpu_frun]).view(np.uint64)
    )

    # ── 计时（状态已跑过一遍，只看量级）──
    us = []
    for _ in range(int(os.environ.get("QS_GPU_REPS", "9"))):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        rc = launch_kernel(cu, fn, b, n, _st, arr)
        e1.record()
        torch.cuda.synchronize()
        assert rc == 0, f"cuLaunchKernel rc={rc}"
        us.append(e0.elapsed_time(e1) * 1e3 / (steps_in + ts))
    # **取 min**：这台机器有背景负载，中位数会被偶发慢批次带偏（实测摆动 ±25%）
    us.sort()

    return dict(
        name=name,
        us=us[0],
        same_sp=same_sp,
        same_v=same_v,
        same_gain=same_gain,
        same_fi=same_fi,
        same_fr=same_fr,
        ref_frun=ref_frun,
        gpu_frun=gpu_frun,
        ref_sp=ref_sp,
        gpu_sp=gpu_sp,
        ref_v=ref_v,
        gpu_v=gpu_v,
        ref_gain=ref_gain,
        gpu_gain=gpu_gain,
        ref_fi=ref_fi,
        gpu_fi=gpu_fi,
        n=n,
    )


def _diff(a, b, label: str) -> str:
    m = a.view(np.uint32) != b.view(np.uint32)
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    i = int(d.argmax())
    return (
        f"{label}: {int(m.sum())}/{a.size} 不同，max|Δ|={d.max():.3e} "
        f"idx={i} rust={a.reshape(-1)[i]!r} gpu={b.reshape(-1)[i]!r}"
    )


#: 用例表：(名字, cfg 覆盖, steps_in)
CASES: list[tuple[str, dict, int]] = [
    ("baseline", {}, 1),
    ("conv", dict(conv_radius=3, conv_gain=-0.307), 1),
    ("conv_r5", dict(conv_radius=5, conv_gain=-0.307), 1),  # k2=11 ⇒ 走通用回绕循环
    ("basin", dict(basin_depth=0.052, basins=2.0), 1),
    ("glia", dict(glia_gain=0.2, glia_target=0.06, glia_mode=3), 1),
    ("glia1", dict(glia_gain=0.2, glia_target=0.06, glia_mode=1), 1),
    ("slow", dict(slow_frac=0.08, slow_tau=10.75, slow_bias=-0.416), 1),
    ("pools", dict(pown=0.3, pfat=0.3, pcross=0.1, g_local=0.1, field_scope="pool"), 1),
    ("liquid", dict(pool_tau_kappa=0.361), 1),
    ("noise", dict(noise_sigma=0.02), 1),
    ("ginh", dict(g_inh=0.15), 1),
    ("cur", dict(cur_add="ramp"), 1),
    ("input8", {}, 8),
    ("eta2", dict(eta_gain=2.0), 1),  # gain_spont=1：自发期也更新 f_i/增益
    (
        "all",
        dict(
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
        ),
        8,
    ),
]


def main(argv: list[str]) -> int:
    want = set(argv[1:])
    cases = [c for c in CASES if not want or c[0] in want]
    if not cases:
        print(f"未知用例；可选：{', '.join(c[0] for c in CASES)}")
        return 2
    bad = 0
    rows = []
    for name, over, sin in cases:
        try:
            r = run_case(name, over, steps_in=sin)
        except Exception as e:
            print(f"[{name}] 抛异常：{type(e).__name__}: {e}")
            bad += 1
            rows.append((name, "异常", 0.0))
            continue
        ok = r["same_sp"] and r["same_v"] and r["same_gain"] and r["same_fi"] and r["same_fr"]
        bad += 0 if ok else 1
        mark = "一致" if ok else "**不一致**"
        print(
            f"[{name:9s}] snaps={'✓' if r['same_sp'] else '✗'} "
            f"v={'✓' if r['same_v'] else '✗'} "
            f"gain={'✓' if r['same_gain'] else '✗'} "
            f"f_i={'✓' if r['same_fi'] else '✗'} "
            f"f_run={'✓' if r['same_fr'] else '✗'} "
            f"| {r['us']:.2f} µs/步 = {1e6 / r['us'] / 1000:.0f} kHz | {mark}"
        )
        if not ok:
            if not r["same_sp"]:
                nbad = int((r["ref_sp"] != r["gpu_sp"]).sum())
                print(f"            snaps 不同元素 {nbad}/{r['ref_sp'].size}")
            if not r["same_v"]:
                print("            " + _diff(r["ref_v"], r["gpu_v"], "v"))
            if not r["same_gain"]:
                print("            " + _diff(r["ref_gain"], r["gpu_gain"], "gain"))
            if not r["same_fi"]:
                print("            " + _diff(r["ref_fi"], r["gpu_fi"], "f_i"))
            if not r["same_fr"]:
                print(f"            f_run: rust={r['ref_frun']!r} gpu={r['gpu_frun']!r}")
        rows.append((name, mark, r["us"]))
    print()
    print(f"通过 {len(rows) - bad}/{len(rows)}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
