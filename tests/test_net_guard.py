"""公网闸的守卫（2026-11-20）。

用户定的唯一硬边界：「她要做的只是不会接进公网。」
守两件事：
1. 本机/私网/链路本地**算本机**；公网地址**不算**；
2. 装上之后，公网 connect 真的被拒，且目的地被记下来（不是静默失败）。

第 2 条在**子进程**里验：闸会改全局 socket，不能污染 pytest 自己的进程。
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.net_guard import is_local  # noqa: E402


def test_is_local_accepts_loopback_and_private():
    for h in ("127.0.0.1", "localhost", "10.1.2.3", "192.168.1.5", "172.16.0.9", "::1"):
        assert is_local(h), h


def test_is_local_rejects_public():
    for h in ("8.8.8.8", "1.1.1.1", "2001:4860:4860::8888"):
        assert not is_local(h), h


def test_guard_blocks_and_records_in_subprocess():
    scripts = str(ROOT / "scripts")
    code = (
        "import sys; sys.path.insert(0, r'" + scripts + "');"
        "import socket, net_guard;"
        "b=[]; net_guard.install(b);"
        "\ntry:\n"
        "    socket.create_connection(('8.8.8.8', 53), timeout=1)\n"
        "    print('CONNECTED')\n"
        "except PermissionError:\n"
        "    print('BLOCKED', b)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert "BLOCKED" in out.stdout, out.stdout + out.stderr
    assert "8.8.8.8" in out.stdout


def test_dns_lookup_is_blocked_in_subprocess():
    """L-2：不建连也能把数据编进域名带出去 ⇒ 非本机名字一律不解析。"""
    scripts = str(ROOT / "scripts")
    code = (
        "import sys; sys.path.insert(0, r'" + scripts + "');"
        "import socket, net_guard;"
        "b=[]; net_guard.install(b);"
        "\ntry:\n"
        "\n    socket.getaddrinfo('example.com', 80)\n"
        "\n    print('RESOLVED')\n"
        "\nexcept PermissionError:\n"
        "\n    print('DNS_BLOCKED', b)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert "DNS_BLOCKED" in out.stdout, out.stdout + out.stderr
    assert "dns:example.com" in out.stdout
