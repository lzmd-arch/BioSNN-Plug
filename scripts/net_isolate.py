"""进程级出口闸：给"她会起子进程"那一天准备的那一层（2026-11-20）。

**为什么不能只靠 `net_guard.py`**：Python 层的 socket 补丁管不到子进程。
她一旦能执行命令，`curl`/`ssh`/`python -c "import socket..."` 都能绕过去。
所以 L-4 必须是**进程级**：Windows 防火墙的出站规则，按**程序路径**拦。

## 这个脚本只做两件事

1. **出计划**（默认）：打印要执行的 `netsh` 命令，**不执行**；
2. **执行**（`--apply`，需要管理员）：加/删规则，规则名前缀 `qiansui-guard-`。

## 边界

- 规则**按程序**生效：只挡我们指定的那个解释器/可执行文件，不挡整机；
- 回环是否被挡取决于 Windows 防火墙对回环的处理——**装完必须实测**：
  `python -c "import socket; socket.create_connection(('127.0.0.1', PORT), 1)"` 必须仍能通，
  `socket.create_connection(('8.8.8.8', 53), 1)` 必须失败；
- **不做**"一条规则挡整机网络"：那会把用户自己的东西一起挡掉。

用法：
    python scripts/net_isolate.py --program "C:/.../python.exe"
    python scripts/net_isolate.py --program "C:/.../python.exe" --apply   # 要管理员
    python scripts/net_isolate.py --program "C:/.../python.exe" --remove --apply
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib as _pathlib
import subprocess
import sys

PREFIX = "qiansui-guard-"


def rule_name(program: _pathlib.Path) -> str:
    h = hashlib.sha256(str(program.resolve()).lower().encode("utf-8")).hexdigest()[:8]
    return f"{PREFIX}out-{h}"


def plan(program: _pathlib.Path, remove: bool = False) -> list[list[str]]:
    name = rule_name(program)
    if remove:
        return [["netsh", "advfirewall", "firewall", "delete", "rule", f"name={name}"]]
    return [
        [
            "netsh",
            "advfirewall",
            "firewall",
            "add",
            "rule",
            f"name={name}",
            "dir=out",
            "action=block",
            f"program={program.resolve()}",
            "enable=yes",
            "profile=any",
        ]
    ]


def exists(program: _pathlib.Path) -> bool:
    name = rule_name(program)
    out = subprocess.run(
        ["netsh", "advfirewall", "firewall", "show", "rule", f"name={name}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return name in (out.stdout or "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--program", required=True, type=_pathlib.Path)
    ap.add_argument("--remove", action="store_true")
    ap.add_argument("--apply", action="store_true", help="真的执行（需要管理员）")
    a = ap.parse_args()
    if not a.program.exists():
        print(f"程序不存在：{a.program}")
        return 2
    print(f"规则名：{rule_name(a.program)}    当前存在：{exists(a.program)}")
    for cmd in plan(a.program, remove=a.remove):
        print("  " + " ".join(cmd))
    if not a.apply:
        print("（未执行。加 --apply 才动防火墙，需要管理员权限。）")
        return 0
    for cmd in plan(a.program, remove=a.remove):
        p = subprocess.run(cmd, capture_output=True, text=True, check=False)
        print(f"  rc={p.returncode} {(p.stdout or p.stderr).strip()[:200]}")
        if p.returncode != 0:
            return 1
    print("完成。**必须实测**：回环要能通、公网要不通（见模块说明）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
