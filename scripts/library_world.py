"""把图书馆的排程读成她的世界 token（外生、可记账）。

`schedule.json` 由 `library_build.py` 生成：第 N 个纪元读哪个文件、从第几个字起、读多少。
**排程与她的状态无关**——这是 L-1 能成立的前提（见 `analysis-full15-world-off`）。

用法：
    from scripts.library_world import read
    toks, info = read(epoch=17, root=Path("E:/library"), vocab=64, need=1024, rows=8)
"""

from __future__ import annotations

import hashlib
import json
import pathlib


def _load_schedule(root: pathlib.Path) -> dict:
    return json.loads((root / "schedule.json").read_text(encoding="utf-8"))


def _file_for(root: pathlib.Path, sid: str) -> pathlib.Path:
    p = root / "books" / f"{sid}.txt"
    if p.exists():
        return p
    return root / "written" / f"{sid}.md"


def read(epoch: int, root: pathlib.Path, vocab: int = 64, need: int = 1024, rows: int = 8):
    """返回 (tokens: list[list[int]], info: dict)。

    **tokens**：`rows × need`，每行是同一段文本的循环铺满（行间同起点，保证可复算）。
    **info**：`id / start / chars / bytes / sha256`——必须写进纪元记录（W-0 的"有记录"）。
    """
    sched = _load_schedule(root)
    rows_sched = sched["rows"]
    row = rows_sched[int(epoch) % len(rows_sched)]
    text = _file_for(root, row["id"]).read_text(encoding="utf-8")
    frag = text[row["start"] : row["start"] + int(row["chars"])]
    if not frag:
        frag = text[: int(row["chars"])]
    ids = [ord(ch) % int(vocab) for ch in frag]
    n = max(1, len(ids))
    line = [ids[i % n] for i in range(int(need))]
    toks = [list(line) for _ in range(int(rows))]
    info = {
        "id": row["id"],
        "start": int(row["start"]),
        "chars": len(frag),
        "bytes": len(frag.encode("utf-8")),
        "sha256": hashlib.sha256(frag.encode("utf-8")).hexdigest(),
        "schedule_seed": sched.get("seed"),
        "epoch_in_schedule": int(epoch) % len(rows_sched),
    }
    return toks, info
