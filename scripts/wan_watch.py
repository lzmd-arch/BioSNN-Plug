"""公网出口监控：她有没有往外连（2026-11-21）。

**为什么只监控不阻断**：Windows 防火墙不支持按用户拦；
按程序路径拦需要一份专门给她的解释器副本；按用户做 WFP 过滤器要手写 XML。
在那之前，先把"有没有往外连"从假设变成**可查的记录**。

看三类进程：
1. 属于 `qiansui` 的**任何**进程；
2. 名字像我们引擎的进程（`python.exe` / `life_run.py` 的命令行）；
3. 本机大模型服务（`llama-server.exe`，它本来就只该走 loopback）。

判据：目标地址**不是**本机、不是私网、不是链路本地 ⇒ 记一笔。
写成 JSONL，一行一条：时间 / PID / 进程 / 目标 / 状态。

用法：
    python scripts/wan_watch.py --once            # 采一次
    python scripts/wan_watch.py --interval 30     # 常驻
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import pathlib
import subprocess
import time

LOG = pathlib.Path(r"D:/QiansuiKB/logs/wan.log")
WATCH_NAMES = {"python.exe", "pythonw.exe", "llama-server.exe", "cmd.exe", "powershell.exe"}
PROXY_PORTS = {7890, 7891}


def _is_public(addr: str) -> bool:
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return False
    if ip.is_loopback or ip.is_link_local or ip.is_private or ip.is_multicast:
        return False
    return ip.is_global


def _snapshot() -> list[dict]:
    """用 PowerShell 取 TCP 连接 + 进程名 + 属主。"""
    ps = (
        "Get-NetTCPConnection -State Established -ErrorAction SilentlyContinue | "
        "ForEach-Object { $p = Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue; "
        "[pscustomobject]@{ remote=$_.RemoteAddress; port=$_.RemotePort; pid=$_.OwningProcess; "
        "name=$p.ProcessName } } | ConvertTo-Json -Compress"
    )
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout.strip()
    except Exception:
        return []
    if not out:
        return []
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else [data]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=int, default=30)
    a = ap.parse_args()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    seen: set[tuple] = set()
    while True:
        for row in _snapshot():
            remote = str(row.get("remote") or "")
            name = str(row.get("name") or "") + ".exe"
            port = int(row.get("port") or 0)
            # **经代理出网**：本机有 Clash/mihomo（127.0.0.1:7890/7891），
            # 任何进程连这两个端口，真实的公网连接会记在代理名下。
            # 所以这两条 loopback 也要记，标 `via-proxy`。
            via_proxy = port in PROXY_PORTS and remote in ("127.0.0.1", "::1")
            if not (_is_public(remote) or via_proxy):
                continue
            key = (row.get("pid"), remote, row.get("port"), via_proxy)
            if key in seen:
                continue
            seen.add(key)
            line = {
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "pid": row.get("pid"),
                "name": name,
                "remote": f"{remote}:{row.get('port')}",
                "via_proxy": via_proxy,
            }
            with LOG.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(line, ensure_ascii=False) + "\n")
            print("公网连接:", line)
        if a.once:
            return 0
        if len(seen) > 5000:
            seen.clear()
        time.sleep(max(5, a.interval))


if __name__ == "__main__":
    raise SystemExit(main())
