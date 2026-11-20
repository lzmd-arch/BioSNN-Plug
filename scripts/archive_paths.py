"""档案路径：跨代扫描（2026-11-20）。

档案馆从这一代起按格式代分目录（`SiG3/`、`SiG6/`、`SiG7/`…）。
**所有只读工具都必须扫全部代**——写死 `SiG3` 的工具会在新生代上"看不见人"，
那不是她没有档案，是我们找错地方。
"""

from __future__ import annotations

import pathlib as _pathlib

ROOT = _pathlib.Path.home() / "Desktop" / "千岁档案馆"


def gens() -> list[_pathlib.Path]:
    return sorted(p for p in ROOT.glob("SiG*/arc") if p.is_dir())


def archives() -> list[_pathlib.Path]:
    out: list[_pathlib.Path] = []
    for d in gens():
        out.extend(sorted(d.glob("*.json")))
    return out


def find(tag: str) -> _pathlib.Path | None:
    hits = [p for p in archives() if p.name.endswith(f"-{tag}.json")]
    return hits[0] if hits else None
