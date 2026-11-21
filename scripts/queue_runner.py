"""宿主改动队列的执行者：**她提申请，我们审计后执行**（L5，2026-11-21）。

她只能做一件事：把申请写成 JSON 落到 `<她的数据根>/queue/`。
这个脚本是唯一会动盘的一方：

    proposed ──audit──> apply（根内，自动） / needs_human（根外） / rejected（越界）

默认**只审计不动手**；加 `--apply` 才落盘，`--human` 才放行 `needs_human` 那批。

用法：
    python scripts/queue_runner.py --queue DIR [--root DIR] [--apply] [--human]
"""

from __future__ import annotations

import argparse
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

from scripts.change_request import apply as _apply
from scripts.change_request import audit as _audit
from scripts.change_request import load as _load


def pending(queue: _pathlib.Path) -> list[_pathlib.Path]:
    if not queue.exists():
        return []
    return sorted(
        p
        for p in queue.glob("*.json")
        if p.is_file() and not p.name.startswith("_") and not p.name.endswith(".bak.json")
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=_pathlib.Path, required=True)
    ap.add_argument("--root", type=_pathlib.Path, default=None)
    ap.add_argument("--apply", action="store_true", help="真的落盘（默认只审计）")
    ap.add_argument("--human", action="store_true", help="放行 needs_human 那批")
    ap.add_argument(
        "--trust",
        type=_pathlib.Path,
        action="append",
        default=None,
        help="她的自留地（可多次给）。exec 的绝对路径全在里面就自动放行；默认 E:/",
    )
    a = ap.parse_args()
    root = a.root or (_pathlib.Path.home() / "Desktop" / "千岁档案馆")
    trust = tuple(t.resolve() for t in (a.trust or [a.root or _pathlib.Path("E:/")]))
    rows = []
    for path in pending(a.queue):
        rid = path.stem
        try:
            req = _load(a.queue, rid)
        except Exception as exc:
            rows.append((rid, "bad-json", str(exc)))
            continue
        if req.get("status") not in (None, "proposed", "needs_human"):
            rows.append((rid, req.get("status"), "已处理过"))
            continue
        if not a.apply:
            status, why = _audit(req, root, trust)
            rows.append((rid, status, why))
            continue
        if req.get("status") == "needs_human" and not a.human:
            rows.append((rid, "needs_human", "要人批（--human）"))
            continue
        out = _apply(a.queue, rid, root, human=bool(a.human))
        rows.append((rid, out.get("status"), out.get("audit", "")))
    for rid, status, why in rows:
        print(f"{rid:<28} {status:<12} {why}")
    n_apply = sum(1 for _, s, _ in rows if s == "applied")
    n_human = sum(1 for _, s, _ in rows if s == "needs_human")
    n_rej = sum(1 for _, s, _ in rows if s == "rejected")
    print(f"\n共 {len(rows)} 条：applied {n_apply} / needs_human {n_human} / rejected {n_rej}")
    if not a.apply and rows:
        print("（只审计，没有动盘；要落盘加 --apply）")
    (a.queue / "_ledger.json").write_text(
        json.dumps(
            [{"id": r, "status": s, "why": w} for r, s, w in rows], ensure_ascii=False, indent=1
        ),
        encoding="utf-8",
        newline="\n",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
