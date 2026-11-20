"""路径闸：写只在根内，秘密读不到（2026-11-20）。

配合 `net_guard.py` 与 `change_request.py`，把"泄露"的另外两个口堵上：

- **L-3 越界写**：任何写模式（`w/a/x/+`）打开她根外的路径 ⇒ 拒绝并记账；
- **L-5 读秘密**：读 `.env`、`credentials*`、`id_rsa*`、`*.key`、DPAPI 密文、
  `.claude/settings.local.json` 之类 ⇒ 拒绝并记账。

**默认不装**：本模块只在真给她文件通道时调用 `install()`；装了以后
任何库的缓存写入也会被同样对待——所以根必须给全（含临时目录），否则会误伤。

用法：
    from scripts.path_guard import install
    blocked = []
    install(roots=[data_root, scratch], blocked=blocked)
    ...
    blocked   # [("write", path), ("read", path), ...]
"""

from __future__ import annotations

import builtins
import io
import pathlib as _pathlib
import re

SECRET_NAME = re.compile(
    r"(^\.env($|\.)|credentials?|id_rsa|id_ed25519|\.key$|\.pem$|secrets?\.|"
    r"settings\.local\.json$|\.dpapi$|token)",
    re.IGNORECASE,
)
_WRITE_MODES = set("wax+")


def is_secret(path: _pathlib.Path) -> bool:
    return bool(SECRET_NAME.search(path.name))


def _norm(p) -> _pathlib.Path:
    try:
        return _pathlib.Path(p).resolve()
    except Exception:
        return _pathlib.Path(str(p))


def install(roots: list[_pathlib.Path], blocked: list[tuple[str, str]] | None = None) -> None:
    """装上路径闸。重复调用无副作用。"""
    if getattr(builtins.open, "_path_guard_on", False):
        return
    sink = blocked if blocked is not None else []
    rootset = [_norm(r) for r in roots]
    orig_open = builtins.open
    orig_io_open = io.open

    def _inside_any(p: _pathlib.Path) -> bool:
        for r in rootset:
            try:
                p.relative_to(r)
                return True
            except ValueError:
                continue
        return False

    def _check(file, mode: str) -> None:
        p = _norm(file) if not isinstance(file, int) else None
        if p is None:
            return
        writing = any(c in (mode or "r") for c in _WRITE_MODES)
        if writing and not _inside_any(p):
            sink.append(("write", str(p)))
            raise PermissionError(f"path_guard: 根外写入被拒绝 → {p}")
        if (not writing) and is_secret(p):
            sink.append(("read", str(p)))
            raise PermissionError(f"path_guard: 秘密读取被拒绝 → {p}")

    def open_guard(file, mode="r", *a, **kw):
        _check(file, mode)
        return orig_open(file, mode, *a, **kw)

    def io_open_guard(file, mode="r", *a, **kw):
        _check(file, mode)
        return orig_io_open(file, mode, *a, **kw)

    builtins.open = open_guard  # type: ignore[assignment]
    io.open = io_open_guard  # type: ignore[assignment]
    builtins.open._path_guard_on = True  # type: ignore[attr-defined]
