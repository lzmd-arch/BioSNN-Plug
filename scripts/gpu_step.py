"""**GPU 步进通道**：把 `research/sel/gpu/life_step.cu` 接到 `hybrid_engine.run_epoch` 上。

覆盖范围由 `should_use()` 判定，**不满足一律回落 Rust 内核**——绝不静默少算任何一项机制。
覆盖面（2026-11-28，`scripts/gpu_parity.py` 14 例逐位对拍过）：

    最小集 / 卷积(r=1..5) / 多井 / 胶质(mode 1 与 3) / 慢层 / 池项 / 按池 τ /
    底噪 / 全局抑制 / 外置驱动 / 多步输入 / 全开

**不覆盖**（⇒ 回落）：`b > 1`、复值引擎（`omega`）、`ref_mode == 1`、`nidx_k > 0`、
`glia_mode == 2`、`n > 1024` 或 `n` 不是 32 的倍数、`side² != n`、`nk > 32`、`conv_r > 4`。

开关：环境变量 `QS_STEP_BACKEND` = `auto`（**默认**）/ `cpu` / `gpu`。
`auto` = 覆盖内走 GPU、其余回落；`gpu` = 不回落（调试用，覆盖外会抛异常）。
**默认开着**（2026-11-29 起）：端到端 3.11×、内核 1.69×，门槛已过。`QS_STEP_BACKEND=cpu` 是退出开关。

**性能现状**：内核 5.08 µs/步 对 Rust 8.27 µs（1.63×）；整条 `run_epoch` 端到端
22.7 → 10.3 µs/步（2.20×）。剩下 ~1 ms/纪元的固定开销已经和内核同量级。
"""

# ruff: noqa: N812, C408
from __future__ import annotations

import contextlib
import ctypes
import math
import os
import pathlib
import subprocess
import sys
import time as _time

import numpy as np
import torch

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_CU_SRC = _ROOT / "research" / "sel" / "gpu" / "life_step.cu"
_BUILD = pathlib.Path(os.environ.get("QS_GPU_BUILD", "D:/qs_gpu_build"))
_VCVARS = (
    r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools"
    r"\VC\Auxiliary\Build\vcvars64.bat"
)


def backend() -> str:
    """`auto` / `cpu` / `gpu`。**每次现读环境变量**，便于同一进程里做对照。

    要开就 `QS_STEP_BACKEND=auto`（覆盖内走 GPU、其余回落），`gpu` 是不回落（调试用）。
    """
    # **默认 auto**（2026-12-01 对齐文档字符串；此前代码是 `cpu`，与上面写的
    # 「`QS_STEP_BACKEND` = `auto`（默认）」不一致 ⇒ GPU 通道实际上一直没开）。
    return os.environ.get("QS_STEP_BACKEND", "auto").lower()


class K(ctypes.Structure):
    """与 `life_step.cu` 的 `struct K` **逐字段一一对应**（顺序与类型都不能差）。"""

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
        # 复值引擎（2026-11-30）：cplx==0 时内核整段跳过 ⇒ 逐位不变
        ("cplx", ctypes.c_int),
        ("cwx", ctypes.c_void_p),
        ("swx", ctypes.c_void_p),
        # `log2(side)`；`side` 不是 2 的幂时 -1（内核退回 `i / side`）。逐位等价。
        ("side_sh", ctypes.c_int),
    ]


_FN: dict = {}


#: 邻域偏移表的上传签名（同一份表只传一次）
_NB: dict = {}


#: `g_hm` 的上传签名
_HW: dict = {}


def upload_hw(cu, mod, hw) -> None:
    """把每行的「半宽 + 窗口掩码」打包写进 `__constant__ unsigned g_hm[64]`。

    打包成 `(掩码 << 8) | 半宽`：内核一条常量读同时拿到两个量，省掉每行
    `2*hw+1` / 比较 / 变长左移 / 选择四条 ALU（13 行、每条 lane 每步都要算）。
    """
    a = np.ascontiguousarray(np.asarray(hw, np.uint8).reshape(-1).astype(np.uint64))
    wid = 2 * a + 1
    ws = np.where(wid >= 32, np.uint64(0xFFFFFFFF), (np.uint64(1) << wid) - np.uint64(1))
    packed = ((ws << 8) | a).astype(np.uint32)
    sig = hash(packed[:64].tobytes())
    if _HW.get("sig") == sig:
        return
    cu.cuModuleGetGlobal_v2.restype = ctypes.c_int
    dptr = ctypes.c_void_p()
    nby = ctypes.c_size_t()
    rc = cu.cuModuleGetGlobal_v2(ctypes.byref(dptr), ctypes.byref(nby), mod, b"g_hm")
    if rc != 0:
        raise RuntimeError(f"找不到 g_hm 符号（rc={rc}）")
    buf = np.zeros(64, np.uint32)
    buf[: min(64, packed.size)] = packed[:64]
    cp = getattr(cu, "cuMemcpyHtoD_v2", None) or getattr(cu, "cuMemcpyHtoD")  # noqa: B009
    cp.restype = ctypes.c_int
    cp.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    rc = cp(dptr, buf.ctypes.data_as(ctypes.c_void_p), 256)
    if rc != 0:
        raise RuntimeError(f"g_hm 上传失败（rc={rc}）")
    _HW["sig"] = sig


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


def _launch(cu, fn, b, n, stream, arr):
    """b>1 用 `cuLaunchKernelEx` 把**集群维度**设成 b，内核里的
    `this_cluster().sync()` 才真的跨块；b==1 走普通启动（结果逐位不变）。"""
    if b <= 1:
        return cu.cuLaunchKernel(fn, 1, 1, 1, n, 1, 1, 0, stream, arr, None)
    at = _LaunchAttr()
    at.id = 4  # CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    at.value.clusterDim.x = b
    at.value.clusterDim.y = 1
    at.value.clusterDim.z = 1
    cf = _LaunchCfg(b, 1, 1, n, 1, 1, 0, stream, ctypes.POINTER(_LaunchAttr)(at), 1)
    return cu.cuLaunchKernelEx(ctypes.byref(cf), fn, arr, None)


def _build() -> pathlib.Path:
    """编 PTX（按源文件 mtime 缓存）。构建目录必须是 **ASCII 无空格**。"""
    key = (int(_CU_SRC.stat().st_mtime), _CU_SRC.stat().st_size)
    ptx = _BUILD / "life_prod.cubin"
    # **跨进程缓存**：`_FN` 是进程内的，光靠它在每个新进程都要重跑一次 nvcc
    # （实测 5.6 s/次，她的一次真实 A/B 里纪元 0 就花了 5.66 s）。落一个 sidecar 记 key。
    kf = _BUILD / "life_prod.key"
    if ptx.exists():
        try:
            ck = tuple(int(x) for x in kf.read_text(encoding="utf-8").split()[:2])
        except Exception:
            ck = None
        if ck == key:
            _FN["key"] = key
            return ptx
    if _FN.get("key") == key and ptx.exists():
        return ptx
    _BUILD.mkdir(parents=True, exist_ok=True)
    (_BUILD / "life_prod.cu").write_text(
        _CU_SRC.read_text(encoding="utf-8"), encoding="utf-8", newline="\n"
    )
    bat = _BUILD / "b_prod.bat"
    bat.write_text(
        "@echo off\n"
        f'call "{_VCVARS}" >nul 2>&1\n'
        f"cd /d {_BUILD}\n"
        "nvcc -cubin -arch=sm_120 -fmad=false -Xcompiler /Zc:preprocessor -std=c++17 -o life_prod.cubin life_prod.cu\n"
        "if errorlevel 1 (echo NVCC_FAIL)\n",
        encoding="utf-8",
        newline="\n",
    )
    r = subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True)
    if not ptx.exists() or "NVCC_FAIL" in (r.stdout or ""):
        raise RuntimeError(f"nvcc 失败：{(r.stdout or '')[-500:]}")
    _FN.clear()
    _FN["key"] = key
    # 写不进就算了，只是下次再编一遍
    with contextlib.suppress(Exception):
        kf.write_text(f"{key[0]} {key[1]}", encoding="utf-8", newline="\n")
    return ptx


def _load():
    """加载模块，返回 `(cu, fn)`。**先建 CUDA 主上下文**，否则 `cuModuleLoadData` 会失败。"""
    ptx = _build()
    cu = _FN.get("cu")
    if cu is not None and _FN.get("ptx") == ptx and _FN.get("fn") is not None:
        return cu, _FN["fn"]
    torch.zeros(1, device="cuda")  # 主上下文
    cu = ctypes.CDLL("nvcuda.dll")
    for nm in ("cuInit", "cuModuleLoadData", "cuModuleGetFunction", "cuLaunchKernel"):
        getattr(cu, nm).restype = ctypes.c_int
    if cu.cuInit(0) != 0:
        raise RuntimeError("cuInit 失败")
    mod = ctypes.c_void_p()
    if cu.cuModuleLoadData(ctypes.byref(mod), ptx.read_bytes()) != 0:
        raise RuntimeError("cuModuleLoadData 失败")
    fn = ctypes.c_void_p()
    if cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"life_step") != 0:
        raise RuntimeError("cuModuleGetFunction 失败")
    _FN.update(cu=cu, fn=fn, ptx=ptx, mod=mod)
    return cu, fn


def available() -> bool:
    try:
        return torch.cuda.is_available()
    except Exception:
        return False


#: 字典式律的五个项 → 内核编码（与 `life_step.cu` 的 `ldict_ty` 同序，
#: 也与 `run_spont` 里那条 `if/elif` 链同序）
LAW_DICT_TERMS = {"tanh": 0, "sq": 1, "cub": 2, "drive2": 3, "bias": 4}


def _reject(net, hist, cfg) -> str:
    """返回拒绝理由；空串表示覆盖。**判据只在这里**，别在别处重复。"""
    if backend() == "cpu":
        return "QS_STEP_BACKEND=cpu"
    if not available():
        return "无 CUDA"
    w_in, _pre, _wrec, pid = net
    n = int(pid.numel())
    nk = int(pid.max().item()) + 1
    if n > 1024 or n % 32 != 0:
        return f"n={n} 不是 ≤1024 的 32 倍数"
    side = round(n**0.5)
    if side * side != n:
        return f"n={n} 不是完全平方"
    if nk > 32:
        return f"nk={nk} > 32（共享计数数组只有 32 格）"
    hn = hist.detach().cpu().numpy() if torch.is_tensor(hist) else np.asarray(hist)
    b = int(hn.shape[0]) if hn.ndim == 2 else 1
    # 一块一行、b 块组成**一个集群**；portable 上限是 8 块（sm_90+）。
    if b > 8:
        return f"b={b} > 8（集群 portable 上限）"
    if int(cfg.get("ref_mode", 0)) != 0:
        return "ref_mode != 0"
    # **她的更新律**：字典式（`law`）与表达式式（`law_expr`）都能进内核，
    # 但都有明确边界——越界就回落 py，不猜、不近似。
    _ld = cfg.get("law") or {}
    _known = [k for k in _ld if k in LAW_DICT_TERMS]
    if len(_known) != len(_ld):
        return "law 里有内核不认识的项"
    if len(_known) > 8:
        return f"law 项数 {len(_known)} > 8（K 里只有 8 格）"
    # **`tanh` 项进不了 GPU**（2026-11-30）：CUDA 的 `tanhf` 与 CPU（Rust 的
    # `f32::tanh`）不是同一个实现——实测 16% 的输入差 1–2 ulp，律里一旦有它，
    # 24 步之后 `v` 就差到 180 ulp（`tanh` 项）/ 55 ulp（`drive2` 是 `tanh(c)**2`）。
    # `sq` / `cub` / `bias` 只有乘加，实测 **0 ulp**，可以进。
    # **`tanh` / `drive2` 现在可以进 GPU 了**（2026-12-02）：原来挡它们的理由是
    # "CUDA 的 `tanhf` 与 CPU 不是同一实现"。现在三边共用 `tanhf_poly`
    # （abs/clamp/四则/一次 IEEE 除法），`gpu_law_parity` 里那两条逐位通过 ⇒ 摘掉这道墙。
    # 她一写 `tanh` 项就不必再从 0.04 s/纪元掉到 1.7 s。
    _lp = cfg.get("law_prog")
    if _lp is not None:
        # **门已经摘了**（2026-12-02）：原本锁着的理由是"还没有对拍仪器"。
        # 现在有，而且是拿 CUDA 内核跑律、与 `run_spont` **逐位比发放**
        # （`scripts/gpu_law_parity.py`，律取自她真会写的那一类，含 `tanh`/`drive2`）——
        # 全绿。留着这道门只会让她一写方程就从 0.05 s/纪元掉到 1.7 s（Rust）或 3.4 s（py）。
        # 仍然由下面的 `kernel_ready()` 把关：她的式子编不成内核字节码就照旧回落。
        # `QS_GPU_LAW=0` 是退出开关（做对照臂用）。
        if os.environ.get("QS_GPU_LAW") == "0":
            return "law_expr（QS_GPU_LAW=0 显式关闭）"
        _ok, _why = _lp.kernel_ready()
        if not _ok:
            return f"law_expr 内核不支持：{_why}"
    # 复值引擎（2026-11-30 起支持）：`cplx==1` 时内核走复值分支，逐位对拍见
    # `scripts/gpu_parity.py` 的 cplx 用例。
    # **索引式局部场**：只接受**方形邻域**（`nidx_k == (2r+1)²`，即 aniso = 0）——
    # 内核用行掩码 `popc` 算它（`z` 只有 0/1 ⇒ 求和是精确整数、与顺序无关、逐位相同）。
    if cfg.get("near_idx") is not None:
        _nk = int(np.asarray(cfg["near_idx"]).size // n)
        # 邻域是**固定模板**（环面上的椭圆），且 `z` 只有 0/1 ⇒ 整数计数、顺序无关
        # ⇒ 内核可以按任意顺序数（2026-11-30 起支持 aniso≠0）。
        if _nk < 1:
            return f"nidx_k={_nk} < 1"
        if _nk > 256:
            return f"nidx_k={_nk} > 256（常量内存 g_hm 只有 64 行）"
        # **行掩码快路要求 `side` 是 2 的幂**（环面回绕用 `& (side-1)`）
        _sd = round(n**0.5)
        if _sd & (_sd - 1):
            return f"side={_sd} 不是 2 的幂（局部场用行掩码，需要 2 的幂）"
    if int(cfg.get("glia_mode", 3)) == 2:
        return "glia_mode == 2（Rust 侧也拒绝）"
    cr = int(cfg.get("conv_radius", 0))
    # 模板只展开到 k2 = 9（r = 4）；更大的半径走通用循环，实测慢 10–20×（r=5 是 57 µs/步）
    if float(cfg.get("conv_gain", 0.0)) != 0.0 and cr > 4:
        return f"conv_radius={cr} > 4（只有 r≤4 的模板展开够快）"
    if int(w_in.shape[0]) < 1:
        return "空词表"
    return ""


def covered(net, hist, cfg) -> bool:
    return _reject(net, hist, cfg) == ""


def _f32(x) -> float:
    return float(np.float32(x))


#: **会话缓存**：静态量（`pre`/`wrec`/`pid`/`w_in`/`leak`/`pace`/`conv_k`/噪声）和
#: 工作缓冲只建一次。第一版每纪元重建 20 多个张量 + 把 1 MB 噪声重新拷上显存，
#: 摊到每步 10 µs，把 3.9× 吃成 1.6×（实测）。
#: 会话表：**按键存**（2026-11-30）。原来只有一个 `_SESS["s"]`，两个个体一起跑会互相覆盖。
#: 每个个体有自己的 `w_in/pre/wrec/pid` 指针 ⇒ `_session_key` 天然不同 ⇒ 会话也天然分开。
_SESS: dict = {}
_SESS_MAX = 4  # 一份会话的显存里最大的是噪声（b=8 时 100 MB），4 份足够
_SESS_LOCK = __import__("threading").Lock()
#: 常量内存（卷积核 / 邻域 / 掩码）是**模块级**的，多个会话必须一致；
#: 记下当前装的是哪一套，不一致就明确报错而不是静默串味。
_INSTALLED: dict = {}
#: 分段计时（`QS_GPU_PROF=1` 时才累加；用来找那 ~1 ms/纪元 的固定开销）
_T: dict = {}
_PROF = os.environ.get("QS_GPU_PROF") == "1"


def _tick(name, t0):
    if _PROF:
        _T[name] = _T.get(name, 0.0) + (_time.perf_counter() - t0)


#: `make_leak` 的缓存（结果是静态量，每纪元重算是白花）
_LEAK_CACHE: dict = {}

#: 显存里的噪声序列（按**内容**缓存）。`noise_sigma` 只在内核里乘，不影响这份数组；
#: 而 `noise_sigma` 会被底噪恒温器逐纪元微调 ⇒ 若把它算进会话键，每个纪元都要重传 100 MB。
_NOISE_D: dict = {}


def _noise_dev(noise_np, dev):
    a = np.ascontiguousarray(noise_np)
    if a.size <= 1:
        return torch.as_tensor(a, device=dev)
    # 用第 0 行做指纹：8192 个 f32 已经足够唯一，哈希只要 32 KB
    key = (a.shape, a.dtype.str, hash(a[0].tobytes()))
    t = _NOISE_D.get(key)
    if t is None:
        t = torch.as_tensor(a, device=dev)
        if len(_NOISE_D) >= 4:
            _NOISE_D.clear()
        _NOISE_D[key] = t
    return t


def _session_key(net, n, nk, fan, steps_in, steps, cfg, leak, noise_sig, b=1) -> tuple:
    w_in, pre, wrec, pid = net
    return (
        int(w_in.data_ptr()),
        int(pre.data_ptr()),
        int(wrec.data_ptr()),
        int(pid.data_ptr()),
        n,
        nk,
        fan,
        steps_in,
        steps,
        b,
        cfg.get("omega") is not None,
        int(cfg["seed"]),
        cfg.get("noise_sigma", 0.0) != 0.0,
        _f32(cfg["scale"]),
        float(cfg.get("conv_gain", 0.0)),
        int(cfg.get("conv_radius", 0)),
        float(cfg.get("p_pace", 0.0)),
        float(cfg.get("i_pace", 0.0)),
        float(cfg.get("gf", 0.0)),
        float(cfg.get("f_target", 0.0)),
        float(cfg.get("g_local", 0.0)),
        float(cfg.get("slow_frac", 0.0)),
        float(cfg.get("slow_tau", 500.0)),
        hash(leak.tobytes()),
        noise_sig,
    )


def _build_session(
    net, n, nk, fan, steps_in, steps, cfg, leak, pace, conv_k, noise_np, cur_np, dev, t32, b=1
):
    """建一次静态量与工作缓冲。**只有 `_session_key` 变了才重建。**"""
    w_in, pre, wrec, pid = net
    recip = np.asarray([1.0 / max(1, int((pid.numpy() == k).sum())) for k in range(nk)], np.float32)
    bn = b * n
    z = torch.zeros(bn, dtype=torch.uint8, device=dev)
    # **状态放一块连续缓冲里**：回读原来要做 6 次设备内切片拷贝（实测 0.375 ms/纪元），
    # 现在只要一次 `hbuf.copy_(stbuf)`。
    # 布局：v(bn) | ref(bn) | gain(n) | g_slow(bn) | f_i(n) | fat(b*nk)。
    # `gain`/`f_i` 是 **n 长**（跨行共享、按批均值更新）；b==1 时退回 5n+nk。
    _nst = 3 * bn + 2 * n
    # 末尾再放复值的三样（`w`/`px`/`py`，各 bn 个）。实值个体也照占位置 ——
    # 布局不随开关变，回读偏移就只有一套。
    _ce = _nst + b * nk
    stbuf = torch.zeros(_ce + 3 * bn, dtype=torch.float32, device=dev)
    v_ = stbuf[0:bn]
    r_ = stbuf[bn : 2 * bn]
    g_ = stbuf[2 * bn : 2 * bn + n]
    s_ = stbuf[2 * bn + n : 3 * bn + n]
    f_ = stbuf[3 * bn + n : 3 * bn + 2 * n]
    return dict(
        stbuf=stbuf,
        v=v_,
        ref=r_,
        z=z,
        gain=g_,
        g_slow=s_,
        gfac=torch.ones(bn, dtype=torch.float32, device=dev),
        f_i=f_,
        fat=stbuf[_nst : _nst + b * nk],
        wim=stbuf[_ce : _ce + bn],
        pxv=stbuf[_ce + bn : _ce + 2 * bn],
        pyv=stbuf[_ce + 2 * bn : _ce + 3 * bn],
        f_run=torch.zeros(1, dtype=torch.float64, device=dev),
        zf=torch.zeros(2 * bn, dtype=torch.float32, device=dev),  # 双缓冲（见 .cu）
        conv_sm=torch.zeros(bn, dtype=torch.float32, device=dev),
        rec=torch.zeros(bn, dtype=torch.float32, device=dev),
        psum=torch.zeros(nk + 1, dtype=torch.float32, device=dev),
        phk=torch.zeros(nk + 1, dtype=torch.float32, device=dev),
        pmean=torch.zeros(1, dtype=torch.float32, device=dev),
        fsum=torch.zeros(1, dtype=torch.float32, device=dev),
        basin_buf=torch.zeros(bn, dtype=torch.float32, device=dev),
        snaps=torch.zeros(steps, bn, dtype=torch.uint8, device=dev),
        # 跨行交换缓冲（双缓冲 + 一格"初始"）
        g_cnt=torch.zeros(3 * b * (nk + 2), dtype=torch.int32, device=dev),
        g_z=torch.zeros(2 * bn, dtype=torch.uint8, device=dev),
        hist=torch.zeros(b * steps_in, dtype=torch.uint32, device=dev),
        leak_d=t32(leak),
        pace_d=t32(pace),
        w_d=t32(w_in.numpy() * np.float32(cfg["scale"])),
        pre_d=torch.as_tensor(np.ascontiguousarray(pre.numpy().T.astype(np.uint16)), device=dev),
        wrec_d=t32(np.ascontiguousarray(wrec.numpy().T.astype(np.float32))),
        pid_d=torch.as_tensor(pid.numpy().astype(np.uint32), device=dev),
        recip_d=t32(recip),
        conv_k_d=t32(conv_k),
        noise_d=_noise_dev(noise_np, dev),
        cur_d=torch.as_tensor(np.zeros(1, np.float32), device=dev)
        if cur_np is None
        else t32(cur_np),
        # **回读通道**：`Tensor.cpu()` 每次都要新建页锁定失败是可避免的——用常驻的
        # pinned 缓冲 + 一次同步。实测 `.cpu()` 占每纪元 ~3 ms（10 纪元 34 ms）。
        # **转置在 GPU 上做**（`hsnaps` 那块 25 MB 页锁定缓冲因此不再需要，已删）：numpy 对 (steps, bn) 的 uint8 做跨步转置是逐元素的，
        # b=8 实测 4.79 ms —— 比内核本身还贵 4 倍。torch 的 `T` 拷贝走专用内核。
        zin=torch.empty(bn, steps_in, dtype=torch.uint8, device=dev),
        zsp=torch.empty(bn, steps - steps_in, dtype=torch.uint8, device=dev),
        hsp_in=torch.empty(bn * steps_in, dtype=torch.uint8, pin_memory=True),
        hsp_sp=torch.empty(bn * (steps - steps_in), dtype=torch.uint8, pin_memory=True),
        hbuf=torch.empty(_ce + 3 * bn, dtype=torch.float32, pin_memory=True),
        hz=torch.empty(bn, dtype=torch.uint8, pin_memory=True),
        hhist=torch.empty(b * steps_in, dtype=torch.uint32, pin_memory=True),
        pace=pace,
    )


def run_epoch(net, hist, cfg: dict, state: dict | None = None) -> dict:
    """跑一个纪元（输入期 + 自发期），**返回与 `hybrid_engine.run_epoch` 同形**。"""
    import scripts.hybrid_engine as HE

    _t0 = _time.perf_counter()
    _w_in, pre, _wrec, pid = net
    n = int(pid.numel())
    nk = int(pid.max().item()) + 1
    fan = int(pre.shape[1])
    side = round(n**0.5)
    dev = "cuda"
    hn = hist.detach().cpu().numpy() if torch.is_tensor(hist) else np.asarray(hist)
    if hn.ndim == 1:
        hn = hn[None, :]
    b = int(hn.shape[0])
    bn = b * n
    steps_in = int(hn.shape[-1])
    steps_sp = int(cfg["t_spont"])
    steps = steps_in + steps_sp
    seed = int(cfg["seed"])
    f_target = float(np.float32(cfg["f_target"]))
    eta_gain = float(cfg.get("eta_gain", -1.0))
    eta_hist = 2.0 if eta_gain < 0.0 else eta_gain
    n_slow = round(float(cfg.get("slow_frac", 0.0)) * n)
    if "leak" in cfg:
        leak = np.ascontiguousarray(cfg["leak"], np.float32)
    else:
        # `make_leak` 是一串 torch 张量运算（randn/exp/clamp），每纪元重算是白花 ~0.2 ms
        _lk = (seed, float(cfg.get("hetero_tau", 0.0)), n_slow, float(cfg.get("slow_tau", 500.0)))
        leak = _LEAK_CACHE.get(_lk)
        if leak is None:
            leak = HE.make_leak(seed, n, _lk[1], n_slow, _lk[3])
            if len(_LEAK_CACHE) >= 4:
                _LEAK_CACHE.clear()
            _LEAK_CACHE[_lk] = leak

    def t32(a):
        return torch.as_tensor(np.ascontiguousarray(a, np.float32), device=dev)

    _sigma = float(cfg.get("noise_sigma", 0.0))
    _c_gain = float(cfg.get("conv_gain", 0.0))
    _c_r = int(cfg.get("conv_radius", 0))
    conv_on = _c_gain != 0.0 and _c_r > 0
    _b_depth = float(cfg.get("basin_depth", 0.0))
    _b_pi = _f32(math.pi * float(cfg.get("basins", 1.0)))
    _g_gain = float(cfg.get("glia_gain", 0.0))
    noise_np = HE._noise_seq(seed, b, n, steps) if _sigma != 0.0 else np.zeros(1, np.float32)
    _cur = cfg.get("cur_add")
    cur_np = None if _cur is None else np.ascontiguousarray(_cur, np.float32).reshape(-1)

    _tick("prep", _t0)
    _t0 = _time.perf_counter()
    # ── 会话缓存：静态量与工作缓冲只建一次 ──
    # **键里只留"有没有噪声"**：σ 只在内核里乘，数组内容与它无关；
    # 而 σ 会被底噪恒温器逐纪元微调——带上它就是每纪元重建一次会话（含 100 MB 重传）。
    noise_sig = steps if _sigma != 0.0 else None
    key = _session_key(net, n, nk, fan, steps_in, steps, cfg, leak, noise_sig, b)
    with _SESS_LOCK:
        sess = _SESS.get(key)
    if sess is None or sess["key"] != key:
        # `pace` / 卷积核是**静态量**，只在重建时算（每纪元重算约多花 0.3 ms）
        pace = HE.make_pace(seed, n, cfg["p_pace"], cfg["i_pace"])
        conv_k = (
            np.ascontiguousarray(HE.make_conv_kernel(_c_r), np.float32)
            if conv_on
            else np.zeros(1, np.float32)
        )
        cu_, _ = _load()
        upload_ck(cu_, _FN["mod"], conv_k)  # 常量内存的卷积核（r ≤ 4 才走它）
        sess = _build_session(
            net, n, nk, fan, steps_in, steps, cfg, leak, pace, conv_k, noise_np, cur_np, dev, t32, b
        )
        sess["conv_k_np"] = np.ascontiguousarray(conv_k, np.float32).reshape(-1)
        sess["key"] = key
        with _SESS_LOCK:
            _SESS[key] = _SESS.pop(key) if key in _SESS else sess
            while len(_SESS) > _SESS_MAX:  # 先建的先淘汰
                _SESS.pop(next(iter(_SESS)))
            _SESS[key] = _SESS.pop(key) if key in _SESS else sess  # 命中就提到队尾

    _tick("session", _t0)
    _t0 = _time.perf_counter()
    # **状态复位交给内核**（`reset=1`）：宿主那 8 次 `zero_`/`fill_` 合计 ~0.2 ms/纪元。
    do_reset = 1 if state is None else 0
    # **初值必须是 f64 的 `cfg["f_target"]`**：`_run_epoch_proc` 里是
    # `np.float64(cfg["f_target"])`。差这 1.8e-9，跑 16 步 f_run 末尾就对不上。
    sess["f_run"].fill_(float(np.float64(cfg["f_target"])))
    # **`f_i` 不结转**：Rust 内核的 `Session` 每纪元都把它重建成 `f_target`
    # （`f_i: vec![f_target as f32; n]`），而且**它不在 `pack_p337` 的状态块里**。
    # 把 `state["f_i"]` 拷进去，从第 1 个纪元起就和 Rust 分叉（实测：纪元 0 一致、纪元 1 起全错）。
    sess["f_i"].fill_(f_target)
    if state is not None:
        for _k, _nk, _dt in (
            ("v", bn, np.float32),
            ("ref", bn, np.float32),
            ("z", bn, np.uint8),
            ("gain", n, np.float32),  # 跨行共享 ⇒ 仍是 n
            ("g_slow", bn, np.float32),
        ):
            if _k in state:
                a = np.ascontiguousarray(np.asarray(state[_k]).reshape(-1))
                t = sess[_k]
                if a.size != t.numel():
                    raise ValueError(f"state[{_k}] 长度 {a.size} ≠ {t.numel()}")
                t.copy_(torch.as_tensor(a, device=dev, dtype=t.dtype))
        # **复值状态**（2026-11-30）：参考路径每次都把它当**零**送进去（`state` 里那三项
        # 从初值之后没人更新），所以这里缺省也必须清零 —— 否则续跑会沿用上一纪元的
        # 虚部膜电位，第二个纪元就和 Rust 分叉。
        for _k, _sk in (("w", "wim"), ("px", "pxv"), ("py", "pyv")):
            _a = np.ascontiguousarray(
                np.asarray(state.get(_k, np.zeros(bn, np.float32)), np.float32).reshape(-1)
            )
            if _a.size != bn:
                raise ValueError(f"state[{_k}] 长度 {_a.size} ≠ {bn}")
            sess[_sk].copy_(torch.as_tensor(_a, device=dev))
        if "fat" in state:
            a = np.ascontiguousarray(np.asarray(state["fat"], np.float32).reshape(-1))
            if a.size != b * nk:
                raise ValueError(f"state['fat'] 长度 {a.size} ≠ {b * nk}")
            sess["fat"].copy_(torch.as_tensor(a, device=dev))
        if "f_run" in state:
            sess["f_run"].fill_(float(np.float64(state["f_run"])))
    sess["hhist"].copy_(torch.from_numpy(np.ascontiguousarray(hn.reshape(-1).astype(np.uint32))))
    sess["hist"].copy_(sess["hhist"], non_blocking=True)

    _tick("reset", _t0)
    _t0 = _time.perf_counter()
    # **K 结构与 ctypes 参数数组也是静态的**（键里已含 steps_in/steps_sp）：
    # 每纪元重建要花 ~0.08 ms（60 个关键字 + 30 个 data_ptr），缓存掉。
    if "arr" in sess:
        kp, arr = sess["kp"], sess["arr"]  # `holders` 由 sess 持有，别改
    else:
        kp = K(
            n=n,
            steps_in=steps_in,
            steps_sp=steps_sp,
            fan=fan,
            k2=(2 * _c_r + 1) if conv_on else 1,
            r=_c_r if conv_on else 0,
            side=side,
            nk=nk,
            n_slow=n_slow,
            theta=_f32(cfg["theta"]),
            reset=_f32(cfg["reset"]),
            rr=_f32(cfg["r"]),
            rho=_f32(cfg["rho"]),
            fat_rho=_f32(cfg["fat_rho"]),
            om_fat=_f32(1.0 - float(cfg["fat_rho"])),
            pown=_f32(cfg["pown"]),
            pfat=_f32(cfg["pfat"]),
            pcross=_f32(cfg["pcross"]),
            g_inh=_f32(cfg.get("g_inh", 0.0)),
            glocal=_f32(cfg.get("g_local", 0.0)),
            gf=_f32(cfg["gf"]),
            f_target=f_target,
            eta_hist=_f32(eta_hist),
            glia_gain=_f32(_g_gain),
            glia_target=_f32(cfg.get("glia_target", 0.0)),
            glia_tau=_f32(cfg.get("glia_tau", 100.0)),
            glia_mode=int(cfg.get("glia_mode", 3)),
            gain_spont=1 if eta_gain >= 0.0 else 0,
            scope_pool=1 if str(cfg.get("field_scope", "all")) == "pool" else 0,
            ref_mode=int(cfg.get("ref_mode", 0)),
            conv_gain=_f32(_c_gain),
            basin_depth=_f32(_b_depth),
            basin_pi=_b_pi,
            noise_sigma=_f32(_sigma),
            slow_bias=_f32(cfg.get("slow_bias", 0.0)),
            liquid_kappa=_f32(cfg.get("pool_tau_kappa", 0.0)),
            liquid_target=_f32(cfg.get("pool_tau_target", 0.06)),
            has_cur=0 if cur_np is None else 1,
            w_scale=1.0,
            gf_d=float(cfg["gf"]),
            glocal_d=float(cfg.get("g_local", 0.0)),
            f_target_d=float(cfg["f_target"]),
            do_reset=do_reset,
        )

        _tick("Kbuild", _t0)
        _t0 = _time.perf_counter()
        args = [
            sess[k_]
            for k_ in (
                "v",
                "ref",
                "z",
                "gain",
                "g_slow",
                "gfac",
                "f_i",
                "fat",
                "f_run",
                "wim",
                "pxv",
                "pyv",
                "leak_d",
                "pace_d",
                "w_d",
                "hist",
                "pre_d",
                "wrec_d",
                "pid_d",
                "recip_d",
                "conv_k_d",
                "noise_d",
                "cur_d",
                "zf",
                "conv_sm",
                "rec",
                "psum",
                "phk",
                "pmean",
                "fsum",
                "basin_buf",
                "snaps",
                "g_cnt",
                "g_z",
            )
        ]
        holders = [ctypes.c_void_p(int(a.data_ptr())) for a in args]
        kv = ctypes.cast(ctypes.byref(kp), ctypes.c_void_p)
        arr = (ctypes.c_void_p * (len(holders) + 1))(
            *[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders], kv
        )
        _tick("args", _t0)
        _t0 = _time.perf_counter()
        # **`holders` 必须一起留住**：`arr` 里存的是 `byref(holders[i])` 的裸指针，
        # `holders` 一被回收，下一次启动就是野指针（实测直接段错误）。
        sess["kp"], sess["arr"], sess["holders"] = kp, arr, holders

    # **她的更新律**（2026-11-30）：字节码 / 常量池 / 每步标量槽，跟着会话走。
    # `law_on == 0` 时内核整段跳过 ⇒ 与没有律时**逐位相同**。
    # 槽只依赖局部步号（参考侧输入期与自发期的 `t` 都从 0 起），所以按 `max(steps_in, steps_sp)` 备好。
    _lp = cfg.get("law_prog")
    _lsig = None if _lp is None else _lp.text
    if sess.get("law_sig") != _lsig:
        sess["law_sig"] = _lsig
        sess.pop("law", None)
        if _lp is not None:
            _nsl = max(1, len(_lp.scalar_srcs))
            _ns = max(int(steps_in), int(steps_sp))
            _slots = np.zeros((_ns, _nsl), np.float32)
            if _lp.scalar_srcs:  # 没有标量槽时 `scalar_values` 返回空元组
                for _tl in range(_ns):
                    _slots[_tl] = _lp.scalar_values(float(_tl))
            sess["law"] = (
                torch.as_tensor(np.ascontiguousarray(_lp.code, np.uint32), device=dev),
                torch.as_tensor(np.ascontiguousarray(_lp.consts, np.float32), device=dev),
                torch.as_tensor(_slots, device=dev),
                _nsl,
            )
    _lw = sess.get("law")
    if _lw is None:
        kp.law_on = 0
        kp.law_nslot = 0
        kp.law_code = None
        kp.law_consts = None
        kp.law_slots = None
    else:
        kp.law_on = 1
        kp.law_nslot = int(_lw[3])
        kp.law_code = int(_lw[0].data_ptr())
        kp.law_consts = int(_lw[1].data_ptr())
        kp.law_slots = int(_lw[2].data_ptr())

    # **字典式律**（`law={项: 系数}`）：五个固定项，**按 dict 的插入顺序**填进 K。
    # 浮点加法不满足结合律 ⇒ 顺序不对就不逐位；`run_spont` 里未知项是 `continue`，
    # 所以这里也跳过未知项、保留已知项的相对次序。
    _ld = cfg.get("law") or {}
    _n_ld = 0
    for _lk_, _lv_ in _ld.items():
        _ty_ = LAW_DICT_TERMS.get(_lk_)
        if _ty_ is None or _n_ld >= 8:
            continue
        kp.ldict_ty[_n_ld] = _ty_
        kp.ldict_co[_n_ld] = _f32(_lv_)
        _n_ld += 1
    kp.ldict_n = _n_ld
    kp.b = b
    # **复值引擎**（2026-11-30）：cos/sin 必须由 torch 算（numpy 的实现差 ulp，
    # `hybrid_engine` 里同一条注记）。`cplx == 0` 时内核整段跳过。
    _om = cfg.get("omega")
    if _om is not None:
        _ot = torch.as_tensor(np.asarray(_om, np.float32), dtype=torch.float32)
        _cxd = torch.as_tensor(torch.cos(_ot).numpy().astype(np.float32), device=dev)
        _sxd = torch.as_tensor(torch.sin(_ot).numpy().astype(np.float32), device=dev)
        kp.cplx = 1
        kp.cwx = int(_cxd.data_ptr())
        kp.swx = int(_sxd.data_ptr())
        sess["_cplx_hold"] = (_cxd, _sxd)  # 必须活到 launch 之后
    else:
        kp.cplx = 0

    # **`do_reset` 每次都要刷新**：`K` 结构是缓存的，不刷新就会一直沿用首次建时的值
    # （续跑时内核照样复位 ⇒ 结转状态被抹掉，实测纪元 1 起全错）。
    kp.do_reset = do_reset
    _ni = cfg.get("near_idx")
    if _ni is not None:
        _nia = np.ascontiguousarray(np.asarray(_ni, np.uint32).reshape(-1))
        kp.nidx_k = int(_nia.size // n)
        # 邻域是**固定模板** ⇒ 从第 0 行还原 (a,b)，算每行的**半宽**
        _L = round(n**0.5)
        _r0 = _nia[: kp.nidx_k].astype(np.int64)
        _dy = _r0 // _L
        _dx = _r0 % _L
        _a = np.where(_dy <= _L // 2, _dy, _dy - _L)
        _b = np.where(_dx <= _L // 2, _dx, _dx - _L)
        _r = int(np.abs(_a).max())
        _hw = np.zeros(2 * _r + 1, np.uint8)
        for _aa, _bb in zip(_a, _b, strict=True):
            _w = abs(int(_bb))
            if _w > int(_hw[int(_aa) + _r]):
                _hw[int(_aa) + _r] = _w
        kp.nidx_r = _r
        kp.side_mask = _L - 1
        _cun, _ = _load()
        upload_hw(_cun, _FN["mod"], _hw)
    else:
        kp.nidx_k = 0
        kp.nidx_r = 0
    kp.side_mask = round(n**0.5) - 1
    # `side` 是 2 的幂 ⇒ 内核里 `i / side` 换成右移（SASS 里少一整条整数除法序列）。
    _sd = round(n**0.5)
    kp.side_sh = (_sd.bit_length() - 1) if (_sd & (_sd - 1)) == 0 and _sd > 0 else -1
    _ck = sess.get("conv_k_np")
    if _ck is not None:
        for _q in range(min(81, _ck.size)):
            kp.ck[_q] = float(_ck[_q])

    if os.environ.get("QS_GPU_DEBUG") and not globals().get("_GPU_RAN"):
        globals()["_GPU_RAN"] = True
        print(f"[gpu-debug] 真走 GPU：n={n} steps={steps} nidx_r={kp.nidx_r}", flush=True)
    cu, fn = _load()
    # **必须发到 torch 的当前流**：发到 stream 0 的话，之后每一次 torch 的拷贝
    # 都要和 legacy 流隐式同步一次（实测每纪元多花 ~1.4 ms）。
    _st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    rc = _launch(cu, fn, b, n, _st, arr)
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel rc={rc}")
    # **这里不同步**：回读的三次拷贝与内核在同一流上排队，末尾那一次 `synchronize()`
    # 已经覆盖内核。两次同步实测多花 ~0.9 ms/纪元（Windows）。
    _tick("launch", _t0)
    _t0 = _time.perf_counter()
    # **一次同步拿全**：状态已经在一块缓冲里，三次 pinned 拷贝 + 一次同步收工。
    sess["zin"].copy_(sess["snaps"][:steps_in].T)
    # **读出在 GPU 上算**（2026-11-30）：只传尾部 `record_len` 列与两个整数和。
    # 原来要搬 `(steps, bn)` 的整块（她的配置 25 MB），CPU 侧还要再拷一次（4.8 ms）；
    # 现在 D2H 只传 ~4 MB，两个和是 uint32 归约（`z` 只有 0/1 ⇒ 与逐项加逐位相同）。
    _rdo = int(cfg.get("_readout_n", 0) or 0)
    _keep = 0
    if _rdo > 0:
        from scripts.m6_pools import T_LATE as _TL

        _tsp = int(steps) - steps_in
        _keep = min(_rdo, _tsp)
        _late = min(int(_TL), _tsp)
        _zz = sess["snaps"][steps_in:]
        _rates_g = _zz[_tsp - _late :].sum(0, dtype=torch.int32).float() / float(_TL)
        _early_g = _zz[:_keep].sum(0, dtype=torch.int32).float() / float(max(_rdo, 1))
        sess["hsp_sp"][: bn * _keep].copy_(
            _zz[_tsp - _keep :].T.contiguous().reshape(-1), non_blocking=True
        )
    else:
        sess["zsp"].copy_(sess["snaps"][steps_in:].T)
        sess["hsp_sp"].copy_(sess["zsp"].reshape(-1), non_blocking=True)
    sess["hsp_in"].copy_(sess["zin"].reshape(-1), non_blocking=True)
    sess["hbuf"].copy_(sess["stbuf"], non_blocking=True)
    sess["hz"].copy_(sess["z"], non_blocking=True)
    # **只同步本条流**（2026-11-30）：原来的 `torch.cuda.synchronize()` 是设备级的，
    # 会把并发跑的另一条流一起等掉 ⇒ 两个个体永远排成串行。
    torch.cuda.current_stream().synchronize()
    sp_in = sess["hsp_in"].numpy().reshape(bn, steps_in).copy()
    sp_sp = (
        sess["hsp_sp"].numpy()[: bn * _keep].reshape(bn, _keep).copy()
        if _rdo > 0
        else sess["hsp_sp"].numpy().reshape(bn, steps - steps_in).copy()
    )
    pack = sess["hbuf"].numpy()
    fr_val = float(sess["f_run"].item())
    _ce = 3 * bn + 2 * n + b * nk  # 与 `_build_session` 的 `_ce` 同一个式子
    out_state = {
        "v": pack[0:bn].copy(),
        "ref": pack[bn : 2 * bn].copy(),
        "gain": pack[2 * bn : 2 * bn + n].copy(),
        "g_slow": pack[2 * bn + n : 3 * bn + n].copy(),
        "f_i": pack[3 * bn + n : 3 * bn + 2 * n].copy(),
        "z": sess["hz"].numpy().copy(),
        "thr": np.zeros(bn, np.float32),  # ref_mode=0 ⇒ 适应阈值恒 0
        "fat": pack[3 * bn + 2 * n : 3 * bn + 2 * n + b * nk].copy(),
        # **`w` 必须写回**（2026-12-01 更正）：上面这段注释原来断言"参考路径从来不把
        # 复值状态写进 state"，但 `run_spont` 的 `w_out`/`w_start` **每纪元都在带**
        # ⇒ hybrid 不带就等于把她的一条结转静默丢掉（20 纪元后 D 1.589 vs 1.566）。
        # `px`/`py` 仍然不带：参考侧每次调用都把它们重建成 0（`pxs = torch.zeros`）。
        "w": sess["wim"][:bn].cpu().numpy().copy(),
        "f_run": fr_val,
        "leak": leak,
        "pace": sess["pace"],
    }
    return {
        "snaps_in": sp_in if steps_in else np.zeros((bn, 0), np.uint8),
        "snaps_sp": sp_sp if steps_sp else np.zeros((bn, 0), np.uint8),
        "state": out_state,
        "f_i": torch.from_numpy(np.array(out_state["f_i"])),
        # **预先算好的读出**（`cfg["_readout_n"] > 0` 时才有）：(rates, early, snaps 尾窗)。
        # `_hybrid_epoch` 见到它就跳过"从全量 snaps 再算一遍"那条路。
        "readout": (
            (_rates_g.reshape(b, n).cpu(), _early_g.reshape(b, n).cpu(), sp_sp)
            if _rdo > 0
            else None
        ),
    }


def _task_ident(task) -> tuple:
    """并发任务"是不是同一个个体"的判据：权重指针 + 种子 + 批大小。"""
    net, hist, cfg, _state = task
    return (
        int(net[0].data_ptr()),
        int(net[1].data_ptr()),
        int(net[2].data_ptr()),
        int(net[3].data_ptr()),
        int(cfg.get("seed", 0)),
        int(hist.shape[0]),
    )


def _task_arch(task) -> tuple:
    """并发任务是否共用同一套**模块级常量内存**（卷积核 / 邻域 / 掩码）。

    这些是 `__constant__`，一个 CUDA 模块只有一份 ⇒ 架构参数必须一致。
    """
    net, _hist, cfg, _state = task
    ni = cfg.get("near_idx")
    return (
        int(net[3].numel()),
        int(cfg.get("conv_radius", 0)),
        float(cfg.get("conv_gain", 0.0)),
        None if ni is None else hash(np.ascontiguousarray(np.asarray(ni, np.uint32)).tobytes()),
    )


def run_epoch_many(tasks, max_conc: int = 3):
    """把若干个**互相独立**的个体并发跑完，返回与 `tasks` 同序的结果。

    `tasks` 是 `(net, hist, cfg, state)`，`state` 可为 `None`。
    每个任务在自己的 CUDA stream 上跑；`run_epoch` 末尾只同步**自己那条流**
    （设备级同步会把并发的另一条流一起等掉，等于白并发）。

    **结果与逐个顺序跑逐位相同**（`tests/test_gpu_parallel.py` 守着）。
    这正是它要保证的性质：并发只是把 GPU 用满，**不改变任何一个个体**；
    所以两个个体的输出可以互为交叉验证。

    `max_conc` 默认 3：内核一次占 8 个 SM（一块一行 × b 块），这张卡 30 个 SM，
    实测正好放得下 3 个 cluster，第 4 个开始翻倍（台账 v98）。

    两个前置条件会**明确报错**而不是静默串味：任务不能指向同一个个体
    （同一套权重 + 种子 + 批大小），架构参数（n / conv_radius / conv_gain / near_idx）
    必须一致（它们占的是模块级常量内存）。
    """
    import concurrent.futures as _cf

    if not tasks:
        return []
    if len(tasks) == 1:
        # 单个任务不值得起线程/流：实测多 2 ms（0.89×）。直接跑。
        return [run_epoch(*tasks[0])]
    ids = [_task_ident(t) for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("两个任务指的是同一个个体（同一套权重/种子/批大小）：并发会互相覆盖缓冲。")
    if len({_task_arch(t) for t in tasks}) != 1:
        raise ValueError(
            "并发个体必须共用同一套架构参数（n / conv_radius / conv_gain / near_idx）："
            "卷积核、邻域、掩码是 `__constant__`，一个模块只有一份。"
        )
    k = max(1, min(int(max_conc), len(tasks)))
    streams = [torch.cuda.Stream() for _ in range(len(tasks))]
    out: list = [None] * len(tasks)

    def _one(i: int) -> None:
        # **worker 线程必须自己绑定上下文**：`run_epoch` 里有一批走驱动 API 的
        # ctypes 调用（`cuMemcpyHtoD` / `cuLaunchKernel`），它们看的是**线程局部**的
        # 当前上下文；`torch.cuda.stream()` 不保证新线程已经绑定 ⇒ 首次会话构建会
        # `rc=201`（无效上下文）。
        torch.cuda.set_device(torch.cuda.current_device())
        with torch.cuda.stream(streams[i]):
            out[i] = run_epoch(*tasks[i])

    with _cf.ThreadPoolExecutor(max_workers=k) as ex:
        for fut in [ex.submit(_one, i) for i in range(len(tasks))]:
            fut.result()
    return out


def main(argv: list[str]) -> int:
    """冒烟：与 Rust 内核逐位比一次（跑 `scripts/gpu_parity.py` 里的基线配置）。"""
    import scripts.hybrid_engine as HE
    import scripts.m6_pools as M

    seed, ts = 613, 64
    net = M.build_pools(seed, "cpu", 4)
    pid = net[3]
    n = int(pid.numel())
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
        f_target=0.08,
        ref_mode=0,
        t_spont=ts,
        seed=seed,
        p_pace=0.02,
        i_pace=0.5,
        hetero_tau=0.0,
        field_scope="all",
        eta_gain=-1.0,
        leak=HE.make_leak(seed, n, 0.0, 0, 500.0),
    )
    hist = torch.randint(0, net[0].shape[0], (1, 4), generator=torch.Generator().manual_seed(7))
    os.environ["QS_STEP_BACKEND"] = "gpu"  # 冒烟就是要验 GPU 路径
    why = _reject(net, hist, cfg)
    print("覆盖判据：", "通过" if why == "" else f"回落（{why}）")
    if why:
        return 1
    os.environ["QS_STEP_BACKEND"] = "cpu"

    def _bits(x):
        return np.asarray(x).view(np.uint32)

    ok = True
    # **1) 冷启动** + **2) 纪元结转**（`state` 传回去）。结转这一路抓到过两个真 bug：
    #    Rust 每纪元重建 `f_i`（不结转）、`K` 缓存导致 `do_reset` 不刷新、
    #    续跑时逐池计数要从结转的 `z` 补数一遍。**只测冷启动是测不出来的。**
    for tag, n_ep in (("冷启动", 1), ("结转 1", 2), ("结转 2", 3)):
        sps, vs = [], []
        for be in ("cpu", "gpu"):
            os.environ["QS_STEP_BACKEND"] = be
            st, out = None, None
            for _ in range(n_ep):
                out = HE.run_epoch(net, hist, cfg, st)
                st = dict(out["state"])
            sps.append(out["snaps_sp"])
            vs.append(np.array(out["state"]["v"], np.float32))
        os.environ.pop("QS_STEP_BACKEND", None)
        ok_sp = np.array_equal(sps[0].view(np.uint8), sps[1].view(np.uint8))
        ok_v = np.array_equal(_bits(vs[0]), _bits(vs[1]))
        ok = ok and ok_sp and ok_v
        print(
            f"{tag}：自发期 snaps {'一致' if ok_sp else '**不一致**'}，"
            f"末态 v {'一致' if ok_v else '**不一致**'}"
        )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.path.insert(0, str(_ROOT))
    raise SystemExit(main(sys.argv))
