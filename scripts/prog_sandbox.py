"""进程级受限运行（2026-11-21）：她能跑程序，但跑的东西被装进笼子。

**用户**：「我需要一个真正全量、功能齐全、拥有所有权限的个体。」
唯一硬边界仍是不接公网。这一层给的是**执行**，不是"执行不受约束"。

## 给了什么

- **作业对象**（Windows Job Object）：进程内存上限、活动进程数上限、**关掉句柄就杀光**；
- **墙钟超时**：到点 `TerminateJobObject`，子进程一起死；
- **最小环境**：只给 `PATH/SYSTEMROOT/TEMP/PATHEXT`，不继承我们的环境变量
  （否则她的程序能读到我们的凭据变量）；
- **工作目录**：默认落在她自己的目录里。

## 没给什么（写死，不许含糊）

- **网络没有隔离**：作业对象管内存与进程，不管 socket。要拦网络得靠
  防火墙规则（`scripts/net_isolate.py`）或 AppContainer，**这一层没做**；
- 因此 `change_request` 里 `exec` 类申请**仍然需要人批**，不会自动放行。

用法：
    from scripts.prog_sandbox import run
    out = run("python -c \"print(1)\"", cwd=tmp, timeout_s=10, mem_mb=512)
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import pathlib
import subprocess
import sys
import time

_MIN_ENV = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "PATHEXT", "COMSPEC", "WINDIR")

# ---- Win32 常量 ----
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_LIMIT_PROCESS_MEMORY = 0x0100
_LIMIT_JOB_MEMORY = 0x0200
_LIMIT_ACTIVE_PROCESS = 0x0008
_LIMIT_KILL_ON_JOB_CLOSE = 0x2000


class IoCounters(ctypes.Structure):
    _fields_ = [
        (n, ctypes.c_ulonglong)
        for n in (
            "ReadOperationCount",
            "WriteOperationCount",
            "OtherOperationCount",
            "ReadTransferCount",
            "WriteTransferCount",
            "OtherTransferCount",
        )
    ]


class BasicLimit(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class ExtendedLimit(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", BasicLimit),
        ("IoInfo", IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _make_job(mem_mb: int, max_procs: int = 8) -> int:
    """建一个作业对象并设上限；返回句柄（失败返回 0）。"""
    if sys.platform != "win32":
        return 0
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = ctypes.c_void_p
    handle = k32.CreateJobObjectW(None, None)
    if not handle:
        return 0
    info = ExtendedLimit()
    info.BasicLimitInformation.LimitFlags = (
        _LIMIT_PROCESS_MEMORY | _LIMIT_JOB_MEMORY | _LIMIT_ACTIVE_PROCESS | _LIMIT_KILL_ON_JOB_CLOSE
    )
    info.BasicLimitInformation.ActiveProcessLimit = int(max_procs)
    info.ProcessMemoryLimit = int(mem_mb) * 1024 * 1024
    info.JobMemoryLimit = int(mem_mb) * 1024 * 1024
    ok = k32.SetInformationJobObject(
        ctypes.c_void_p(handle),
        _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
        ctypes.byref(info),
        ctypes.sizeof(info),
    )
    if not ok:
        k32.CloseHandle(ctypes.c_void_p(handle))
        return 0
    return int(handle)


def _assign(handle: int, pid: int) -> bool:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    hproc = k32.OpenProcess(0x1F0FFF, False, int(pid))  # PROCESS_ALL_ACCESS
    if not hproc:
        return False
    try:
        return bool(k32.AssignProcessToJobObject(ctypes.c_void_p(handle), ctypes.c_void_p(hproc)))
    finally:
        k32.CloseHandle(ctypes.c_void_p(hproc))


def _kill_job(handle: int) -> None:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.TerminateJobObject(ctypes.c_void_p(handle), 1)


def _close(handle: int) -> None:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CloseHandle(ctypes.c_void_p(handle))


def run(
    command: str,
    *,
    cwd: str | os.PathLike | None = None,
    timeout_s: float = 60.0,
    mem_mb: int = 1024,
    max_procs: int = 8,
) -> dict:
    """在笼子里跑一条命令。返回 `{status, rc, wall_s, out, err, sandboxed}`。

    `status ∈ ok / timeout / error`。**`sandboxed=False` 表示作业对象没建起来**
    ——那一次只受超时约束，调用方应当据此拒绝执行危险命令。
    """
    env = {k: os.environ[k] for k in _MIN_ENV if k in os.environ}
    # **给她跑的 Python 挂上文件访问记账**（2026-11-21）：`sitecustomize.py` 放在
    # 她自己的 programs 目录，靠 PYTHONPATH 自动加载，记 open/os.open/Path.open。
    # 只覆盖 Python 层；C 扩展绕过系统调用记不到——这条写在 `file_audit.py` 里。
    env["PYTHONPATH"] = str(pathlib.Path(os.environ.get("QIANSUI_KB", "E:/")) / "programs")
    t0 = time.perf_counter()
    handle = _make_job(mem_mb, max_procs)
    # 命令来自审计通道（人批之后），不是用户输入直通
    proc = subprocess.Popen(
        command,
        shell=True,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )
    if handle:
        _assign(handle, proc.pid)
    status = "ok"
    try:
        out, err = proc.communicate(timeout=float(timeout_s))
    except subprocess.TimeoutExpired:
        status = "timeout"
        if handle:
            _kill_job(handle)
        with contextlib.suppress(Exception):
            proc.kill()
        out, err = proc.communicate()
    finally:
        if handle:
            _close(handle)
    return {
        "status": status,
        "rc": proc.returncode,
        "wall_s": round(time.perf_counter() - t0, 3),
        "out": (out or "")[-4000:],
        "err": (err or "")[-4000:],
        "sandboxed": bool(handle),
    }
