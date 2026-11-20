"""公网闸：她的世界可以很宽，但不能接到公网上（2026-11-20）。

**用户 2026-11-20 定下的唯一硬边界**：
「她要做的只是不会接进公网。」

⇒ 本机文件、本机进程、她自己的代码、局域网里的本机服务，都是她可以碰的；
   **公网出口不行**。这条闸只做一件事：把**非本机/非私有网段**的 socket 连接挡掉，
   并把尝试记下来（不是静默失败）。

用法：
    from scripts.net_guard import install
    blocked: list[str] = []
    install(blocked)          # 之后任何公网 connect/sendto 抛 PermissionError
    ...
    blocked                   # 她这一生尝试过的公网目的地

边界（写死）：
- 允许：`127.0.0.0/8`、`::1`、私有网段（10/8、172.16/12、192.168/16）、链路本地；
- 拒绝：其余一切（含域名解析结果里的公网地址）。
- **不做 DNS 代理**：连接时拿到的是 IP；域名解析本身不建连，不拦。
"""

from __future__ import annotations

import ipaddress
import socket

_ALLOWED_NETS = [
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fe80::/10"),
]


def is_local(host: str) -> bool:
    """这个目的地算不算"本机/局域网"。解析不了 ⇒ 不当成本机。"""
    if host in ("localhost", ""):
        return True
    try:
        ip = ipaddress.ip_address(str(host).strip("[]"))
    except ValueError:
        return False
    return any(ip in net for net in _ALLOWED_NETS)


def install(blocked: list[str] | None = None) -> None:
    """装上闸。重复调用无副作用（已装过就返回）。"""
    if getattr(socket.socket, "_net_guard_on", False):
        return
    sink = blocked if blocked is not None else []
    orig_gai = socket.getaddrinfo
    orig_gethost = socket.gethostbyname

    def _name_ok(host) -> bool:
        # 数字主机交给 is_local 判；其余名字**一律不解析**（DNS 也是出口）
        return str(host) in ("localhost", "") or is_local(str(host))

    def getaddrinfo(host, port, *args, **kwargs):
        if not _name_ok(host):
            sink.append("dns:" + str(host))
            raise PermissionError(f"net_guard: 公网域名解析被拒绝 → {host}")
        return orig_gai(host, port, *args, **kwargs)

    def gethostbyname(host):
        if not _name_ok(host):
            sink.append("dns:" + str(host))
            raise PermissionError(f"net_guard: 公网域名解析被拒绝 → {host}")
        return orig_gethost(host)

    socket.getaddrinfo = getaddrinfo  # type: ignore[assignment]
    socket.gethostbyname = gethostbyname  # type: ignore[assignment]
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_sendto = socket.socket.sendto

    def _host_of(address) -> str:
        if isinstance(address, tuple) and address:
            return str(address[0])
        return str(address)

    def connect(self, address):
        h = _host_of(address)
        if not is_local(h):
            sink.append(h)
            raise PermissionError(f"net_guard: 公网连接被拒绝 → {address}")
        return orig_connect(self, address)

    def connect_ex(self, address):
        h = _host_of(address)
        if not is_local(h):
            sink.append(h)
            return 111  # ECONNREFUSED：不让调用方靠错误码区分"被挡"
        return orig_connect_ex(self, address)

    def sendto(self, data, *args):
        address = args[-1] if args else None
        h = _host_of(address) if address is not None else ""
        if h and not is_local(h):
            sink.append(h)
            raise PermissionError(f"net_guard: 公网发送被拒绝 → {address}")
        return orig_sendto(self, data, *args)

    socket.socket.connect = connect  # type: ignore[method-assign]
    socket.socket.connect_ex = connect_ex  # type: ignore[method-assign]
    socket.socket.sendto = sendto  # type: ignore[method-assign]
    socket.socket._net_guard_on = True  # type: ignore[attr-defined]
