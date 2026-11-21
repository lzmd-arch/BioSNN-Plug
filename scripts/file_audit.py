"""文件访问记账：她读了什么、写了什么（2026-11-21）。

**为什么**：权限全开是对的，但"全开 + 只记写、不记读"不是可治理的状态。
读的账补在这里，**不动权限**。

两个入口：
1. `kb_tool` 自己的读写（显式调用，最准）；
2. 她跑的 **Python 程序**——通过给她的解释器放一份 `sitecustomize.py`，
   在 `open` / `os.open` / `Path.open` 上挂钩子，记 `路径 / 模式 / 进程 / 时间`。

**不是万能的**：非 Python 程序（cmd 的 `type`、`findstr`）只能靠 exec 命令本身的记账；
C 扩展直接调系统调用也绕得过去。这条写在这里，别把"有账"当成"全账"。

记录写到 `E:/logs/file_access.log`（JSONL，一行一条）。
"""

from __future__ import annotations

import json
import os
import pathlib
import time

ROOT = pathlib.Path(os.environ.get("QIANSUI_KB", "E:/"))
LOG = ROOT / "logs" / "file_access.log"
_RECORDING = [False]


def record(kind: str, path: str, *, mode: str = "", extra: str = "") -> None:
    """追加一条访问记录。**绝不抛异常**——记账不能把她的程序弄死。

    递归守卫：记账本身要 open 文件，若她的解释器也装了 sitecustomize 钩子，
    不做守卫就会 `_rec → open → 钩子 → _rec` 死循环（实测卡死过一次）。
    """
    if _RECORDING[0]:
        return
    _RECORDING[0] = True
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "kind": kind,
            "path": str(path)[:500],
            "mode": mode,
            "pid": os.getpid(),
            "extra": extra,
        }
        with LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass
    finally:
        _RECORDING[0] = False
