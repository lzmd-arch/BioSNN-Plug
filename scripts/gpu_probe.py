"""**GPU 通道探针**：nvcc 编 PTX → CUDA 驱动 API 直接加载 → 在 torch 张量上跑。

**为什么要绕开 `torch.utils.cpp_extension`**（2026-11-28 实测）：那套构建在本机不可用——
它把 `-I` 路径**不加引号**地丢给 nvcc，而路径里既有空格（`C:\\Program Files\\NVIDIA ...`）
又有非 ASCII（`C:\\Users\\离中梦蝶\\AppData\\...`），于是
`c1xx: fatal error C1083: 无法打开源文件: "离"`。

**nvcc 本身没问题**：在 ASCII 工作目录下、用 `vcvars64.bat` 的环境直接调 `nvcc -ptx` 是通的。
坏的只是 torch 的构建脚本。所以这里自己调 nvcc，再用 `nvcuda.dll`（ctypes）做
`cuModuleLoadData` + `cuLaunchKernel`，**参数直接指向 torch 张量的 `data_ptr()`**——
驱动 API 与运行时 API 共用同一个主上下文。

**`-fmad=false` 是必须的**：FMA 会把乘加合成一次舍入，就不是逐位了。

用法::

    python scripts/gpu_probe.py          # 期望打印一串 1.0
"""

from __future__ import annotations

import ctypes
import os
import pathlib
import subprocess

import torch

#: **必须是不含空格与中文的路径**——nvcc/cmd 在中文路径下会失败（本机用户目录带中文）。
ROOT = pathlib.Path(os.environ.get("QS_GPU_BUILD", "D:/qs_gpu_build"))
SRC = ROOT / "t.cu"
PTX = ROOT / "t.ptx"

KERNEL = (
    'extern "C" __global__ void addk(float* c, int n){\n'
    "  int i = blockIdx.x*blockDim.x + threadIdx.x;\n"
    "  if (i < n) { c[i] = __fadd_rn(c[i], 1.0f); }\n"
    "}\n"
)

VCVARS = (
    r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools"
    r"\VC\Auxiliary\Build\vcvars64.bat"
)


def compile_ptx(arch: str = "sm_120") -> None:
    """用 vcvars 环境里的 nvcc 编 PTX。工作目录必须在 ASCII 路径下。"""
    ROOT.mkdir(parents=True, exist_ok=True)
    SRC.write_text(KERNEL, encoding="utf-8", newline="\n")
    bat = ROOT / "build.bat"
    bat.write_text(
        "@echo off\n"
        f'call "{VCVARS}" >nul 2>&1\n'
        f"cd /d {ROOT}\n"
        f"nvcc -ptx -arch={arch} -fmad=false -o {PTX.name} {SRC.name}\n",
        encoding="utf-8",
        newline="\n",
    )
    r = subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True)
    if not PTX.exists():
        raise RuntimeError(f"nvcc 失败：{r.stdout[-400:]} {r.stderr[-400:]}")


def main() -> int:
    compile_ptx()
    print("PTX 编好：", PTX.stat().st_size, "字节")

    x = torch.zeros(8, dtype=torch.float32, device="cuda")  # 先把主上下文建起来
    cu = ctypes.CDLL("nvcuda.dll")
    for nm in ("cuInit", "cuModuleLoadData", "cuModuleGetFunction", "cuLaunchKernel"):
        getattr(cu, nm).restype = ctypes.c_int

    assert cu.cuInit(0) == 0
    mod = ctypes.c_void_p()
    rc = cu.cuModuleLoadData(ctypes.byref(mod), PTX.read_bytes())
    assert rc == 0, f"cuModuleLoadData rc={rc}"
    fn = ctypes.c_void_p()
    rc = cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"addk")
    assert rc == 0, f"cuModuleGetFunction rc={rc}"

    ptr = ctypes.c_void_p(x.data_ptr())
    n = ctypes.c_int(8)
    args = (ctypes.c_void_p * 2)(
        ctypes.cast(ctypes.byref(ptr), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(n), ctypes.c_void_p),
    )
    rc = cu.cuLaunchKernel(fn, 1, 1, 1, 8, 1, 1, 0, None, args, None)
    assert rc == 0, f"cuLaunchKernel rc={rc}"
    torch.cuda.synchronize()
    print("结果（应全 1）：", x.tolist())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
