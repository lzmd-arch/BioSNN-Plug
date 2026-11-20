"""效率读数：每纪元资源消耗 vs 有效状态变化（2026-11-21）。

**为什么**：没有这个数，"效率低"只是感觉。五种效率里只有这一种能用现有仪器测。

口径（写死）：
- 资源：`wall_s`（墙钟）、`cpu_s`（进程 CPU）、`rss_mb`（常驻内存）；
- 变化：`|ΔD| + |Δvalence|`（相邻纪元）；
- **效率 = 变化 / 墙钟秒**。

用法：`python scripts/efficiency_report.py [--tag X]`
"""

from __future__ import annotations

import argparse
import json
import pathlib as _pathlib
import statistics as st
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

from scripts.archive_paths import archives


def rows_of(arc: dict) -> list[dict]:
    q = [x for x in (arc.get("quantities") or []) if x.get("epoch") is not None]
    out = []
    prev = None
    for x in q:
        if not isinstance(x.get("wall_s"), (int, float)):
            continue
        d = float(x.get("D") or 0.0)
        v = float(x.get("valence") or 0.0)
        ch = None if prev is None else abs(d - prev[0]) + abs(v - prev[1])
        prev = (d, v)
        out.append({**x, "change": ch})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    found = 0
    for p in archives():
        if a.tag and a.tag not in p.name:
            continue
        try:
            arc = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows = rows_of(arc)
        if len(rows) < 5:
            continue
        found += 1
        wall = [r["wall_s"] for r in rows]
        cpu = [r["cpu_s"] for r in rows if isinstance(r.get("cpu_s"), (int, float))]
        rss = [r["rss_mb"] for r in rows if isinstance(r.get("rss_mb"), (int, float))]
        ch = [r["change"] for r in rows if r["change"] is not None]
        eff = sum(ch) / sum(wall) if wall and ch and sum(wall) > 0 else None
        print(
            f"{p.name[:34]:<34} n={len(rows):>4} 墙钟中位 {st.median(wall):6.2f}s "
            f"CPU中位 {st.median(cpu) if cpu else 0:6.2f}s RSS中位 {st.median(rss) if rss else 0:7.1f}MB "
            f"变化/秒 {eff:.4f}"
            if eff is not None
            else ""
        )
    if not found:
        print("没有带 wall_s 的档案——计数器只对新出生生效。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
