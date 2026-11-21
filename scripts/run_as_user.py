"""以**受限用户**身份跑她的程序（2026-11-21）。

为什么不是作业对象就够：作业对象限内存与进程数，**不隔离权限**——
她写的程序仍然带着我们的身份，能读我们的文件。这里换成另一个 Windows 账户跑。

前提（一次性，需管理员）：`D:/Projects/_scratch/make_restricted_user.ps1` 建出
`qiansui` 账户，并把密码写到 `D:/QiansuiKB/logs/account.txt`。

做法：`CreateProcessWithLogonW`（advapi32）。不需要管理员——只要知道口令。

用法：
    from scripts.run_as_user import run
    r = run("python E:/programs/x.py", timeout_s=30)
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import pathlib
import time

ROOT = pathlib.Path(os.environ.get("QIANSUI_KB", r"D:/QiansuiKB"))
USER = "qiansui"
DOMAIN = "."  # 本机
LOGON_WITH_PROFILE = 0x00000001
CREATE_NO_WINDOW = 0x08000000

_advapi = ctypes.WinDLL("advapi32", use_last_error=True)
_kernel = ctypes.WinDLL("kernel32", use_last_error=True)


class STARTUPINFOW(ctypes.Structure):
    """`wintypes` 里没有 STARTUPINFOW，这里自己声明（字段顺序按 Win32 文档）。"""

    _fields_ = [
        ("cb", wt.DWORD),
        ("lpReserved", wt.LPWSTR),
        ("lpDesktop", wt.LPWSTR),
        ("lpTitle", wt.LPWSTR),
        ("dwX", wt.DWORD),
        ("dwY", wt.DWORD),
        ("dwXSize", wt.DWORD),
        ("dwYSize", wt.DWORD),
        ("dwXCountChars", wt.DWORD),
        ("dwYCountChars", wt.DWORD),
        ("dwFillAttribute", wt.DWORD),
        ("dwFlags", wt.DWORD),
        ("wShowWindow", wt.WORD),
        ("cbReserved2", wt.WORD),
        ("lpReserved2", ctypes.c_void_p),
        ("hStdInput", wt.HANDLE),
        ("hStdOutput", wt.HANDLE),
        ("hStdError", wt.HANDLE),
    ]


class PROCESSINFORMATION(ctypes.Structure):
    _fields_ = [
        ("hProcess", wt.HANDLE),
        ("hThread", wt.HANDLE),
        ("dwProcessId", wt.DWORD),
        ("dwThreadId", wt.DWORD),
    ]


_advapi.CreateProcessWithLogonW.restype = wt.BOOL
_advapi.CreateProcessWithLogonW.argtypes = [
    wt.LPCWSTR,
    wt.LPCWSTR,
    wt.LPCWSTR,
    wt.DWORD,
    wt.LPCWSTR,
    wt.LPWSTR,
    wt.DWORD,
    wt.LPVOID,
    wt.LPCWSTR,
    ctypes.POINTER(STARTUPINFOW),
    ctypes.POINTER(PROCESSINFORMATION),
]


def _password() -> str:
    p = ROOT / "logs" / "account.txt"
    lines = p.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise RuntimeError(f"口令文件格式不对：{p}")
    return lines[1].strip()


def run(command: str, *, timeout_s: float = 60.0, cwd: pathlib.Path | None = None) -> dict:
    """以 `qiansui` 跑一条命令，返回 `{status, rc, wall_s, out, as_user}`。

    输出走 `cmd /c ... > out.txt`，宿主只读这个文件——**不用管道**（跨账户句柄更麻烦）。
    """
    run_dir = ROOT / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_file = run_dir / "out.txt"
    out_file.unlink(missing_ok=True)
    cmdline = f'cmd.exe /c {command} > "{out_file}" 2>&1'
    si = STARTUPINFOW()
    si.cb = ctypes.sizeof(STARTUPINFOW)
    pi = PROCESSINFORMATION()
    t0 = time.perf_counter()
    ok = _advapi.CreateProcessWithLogonW(
        USER,
        DOMAIN,
        _password(),
        LOGON_WITH_PROFILE,
        None,
        ctypes.c_wchar_p(cmdline),
        CREATE_NO_WINDOW,
        None,
        ctypes.c_wchar_p(str(cwd or run_dir)),
        ctypes.byref(si),
        ctypes.byref(pi),
    )
    if not ok:
        return {
            "status": "error",
            "rc": None,
            "wall_s": 0.0,
            "out": f"CreateProcessWithLogonW 失败：{ctypes.get_last_error()}",
            "as_user": False,
        }
    status = "ok"
    _kernel.WaitForSingleObject(pi.hProcess, int(timeout_s * 1000))
    rc = wt.DWORD()
    _kernel.GetExitCodeProcess(pi.hProcess, ctypes.byref(rc))
    if rc.value == 259:  # STILL_ACTIVE
        status = "timeout"
        _kernel.TerminateProcess(pi.hProcess, 1)
    _kernel.CloseHandle(pi.hProcess)
    _kernel.CloseHandle(pi.hThread)
    text = out_file.read_text(encoding="utf-8", errors="replace") if out_file.exists() else ""
    return {
        "status": status,
        "rc": int(rc.value),
        "wall_s": round(time.perf_counter() - t0, 3),
        "out": text[-4000:],
        "as_user": True,
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print('用法：python scripts/run_as_user.py "<命令>"')
        raise SystemExit(2)
    print(run(" ".join(sys.argv[1:])))
