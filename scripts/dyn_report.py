"""权威臂的读数：她改过自己的动力学几次、改了什么、后果如何（2026-11-20）。

只读档案，不碰运行。输出三段：

1. **动力学改写时间线**：`epoch / 键 / from→to / 后果 moved / 是否回退`；
2. **项集**（`law`）与**标量**（`dyn`）的终值；
3. **出口闸**：`net_blocked` 里她试过哪些公网地址/域名。

用法：
    python scripts/dyn_report.py --tag 94dac4ba
    python scripts/dyn_report.py --archive <arc.json>
"""

from __future__ import annotations

import argparse
import json
import pathlib as _pathlib
import pathlib as _pl
import statistics as st
import sys as _sys

_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

from scripts.archive_paths import find as _find


def find(tag: str) -> _pathlib.Path:
    hit = _find(str(tag))
    if hit is None:
        raise SystemExit(f"找不到档案：{tag}（已扫全部 SiG*/arc）")
    return hit


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None)
    ap.add_argument("--archive", type=_pathlib.Path, default=None)
    a = ap.parse_args()
    if a.archive is None and a.tag is None:
        raise SystemExit("给 --tag 或 --archive")
    path = a.archive or find(str(a.tag))
    arc = json.loads(path.read_text(encoding="utf-8"))
    q = [x for x in (arc.get("quantities") or []) if x.get("epoch") is not None]
    dmap = {int(x["epoch"]): float(x["D"]) for x in q if isinstance(x.get("D"), (int, float))}
    logs = [x for x in (arc.get("dyn_log") or []) if isinstance(x, dict)]
    edits = [x for x in (arc.get("edits") or []) if isinstance(x, dict)]
    reverts = [x for x in (arc.get("revert_log") or []) if isinstance(x, dict)]
    rev_epochs = {(r.get("epoch"), r.get("dyn") or "") for r in reverts}
    moved = {}
    for e in edits:
        if e.get("kind") == "dynamics" and e.get("epoch") is not None:
            moved[int(e["epoch"])] = e.get("moved")

    print(f"档案 {path.name}")
    print(
        f"纪元 {q[-1]['epoch'] if q else 0}   D 末 {dmap.get(int(q[-1]['epoch']), float('nan')):.2f}"
    )
    print(f"动力学改写 {len(logs)} 次 · 回退 {len(reverts)} 次")
    print()
    print("| 纪元 | 键 | from → to | moved | 回退 |")
    print("| ---: | :--- | :--- | ---: | :--- |")
    for x in logs:
        ep = int(x.get("epoch", -1))
        key = str(x.get("key"))
        mv = x.get("moved") if x.get("moved") is not None else moved.get(ep)
        if x.get("kept") is False:
            mark = "是"
        else:
            mark = (
                "是"
                if (ep, key.replace("law:", "")) in rev_epochs or (ep, key) in rev_epochs
                else ""
            )
        print(
            f"| {ep} | {key} | {x.get('from')} → {x.get('to')} | {mv if mv is not None else '—'} | {mark} |"
        )
    print()
    print(f"终值 dyn={arc.get('dyn')}  law={arc.get('law')}")
    print(f"公网尝试 net_blocked={arc.get('net_blocked')}")
    if logs:
        mv = [e.get("moved") for e in logs if e.get("moved") is not None] or [
            e.get("moved")
            for e in edits
            if e.get("kind") == "dynamics" and e.get("moved") is not None
        ]
        if mv:
            print(
                f"后果 moved：中位 {st.median(mv):+.3f}，正 {sum(1 for x in mv if x > 0)}/{len(mv)}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
