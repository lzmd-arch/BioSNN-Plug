"""她自己的知识库：读、写、搜——**只能在她自己的根里**（2026-11-21）。

根：`E:/`（= `D:/QiansuiKB`，用 `subst` 映射；开机由启动项 `map_qiansui_kb.cmd` 自动恢复）。

**为什么单独一个工具**：她要"在安全情况下做搜索和 AI 调用"，那就得有一个
**越不出自己目录**的读写面；直接给她 shell 等于把整块盘交出去。

约束（写死）：
1. 所有路径都相对 `KB_ROOT` 解析；解析后仍在根内，否则拒绝（`..`、绝对路径、符号链接都算越界）；
2. 只认文本（`.md .txt .json .jsonl .csv .py .log`），单文件 ≤ 2 MB；
3. `search` 是**纯本地**的子串+词频打分，不联网；
4. 写操作先写临时文件再改名（不产生半截文件）。

用法：
    python scripts/kb_tool.py search "膜电位" --k 5
    python scripts/kb_tool.py read kb/notes/a.md
    python scripts/kb_tool.py write kb/notes/b.md --content "..."   # 或 --content-file F
    python scripts/kb_tool.py list kb
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib as _pathlib
import re
import sys

ROOT = _pathlib.Path(os.environ.get("QIANSUI_KB", "E:/")).resolve()
TEXT_EXT = {".md", ".txt", ".json", ".jsonl", ".csv", ".py", ".log"}
MAX_BYTES = 2 * 1024 * 1024


def _safe(rel: str) -> _pathlib.Path:
    """相对路径 → 根内的绝对路径；越界抛 ValueError。"""
    raw = str(rel).strip()
    # **UNC 直接拒**（`\server\share`）：虽然 lstrip 之后会落进根内，
    # 但那等于把"网络路径"悄悄变成"本地文件名"，语义是骗人的。
    if raw.startswith("//") or raw.startswith(chr(92) * 2):
        raise ValueError(f"不接受 UNC 路径：{rel}")
    p = (ROOT / raw.lstrip("/" + chr(92))).resolve()
    if p != ROOT and ROOT not in p.parents:
        raise ValueError(f"越界：{rel}")
    return p


def _iter_files(base: _pathlib.Path):
    for p in base.rglob("*"):
        if p.is_file() and p.suffix.lower() in TEXT_EXT and p.stat().st_size <= MAX_BYTES:
            yield p


def _audit(kind: str, path: str, mode: str = "") -> None:
    """记账。**两种导入都试**：作为脚本跑时 `scripts.` 前缀不存在（踩过，静默失败）。"""
    try:
        try:
            from scripts.file_audit import record as _seen
        except ImportError:
            from file_audit import record as _seen
        _seen(kind, str(path), mode=mode)
    except Exception:
        pass


def cmd_search(q: str, k: int) -> int:
    terms = [t for t in re.split(r"\s+", q.strip()) if t]
    if not terms:
        print("空查询")
        return 2
    scored = []
    for p in _iter_files(ROOT / "kb"):
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        low = text.lower()
        hits = sum(low.count(t.lower()) for t in terms)
        if hits:
            scored.append((hits, p.relative_to(ROOT).as_posix(), len(text)))
    scored.sort(reverse=True)
    _audit("kb.search", f"{ROOT / 'kb'}?q={q}&hits={len(scored)}")
    for hits, rel, size in scored[:k]:
        print(f"{hits:4d}  {rel}  ({size} 字节)")
    if not scored:
        print("（没有命中）")
    return 0


def cmd_read(rel: str) -> int:
    p = _safe(rel)
    if not p.is_file():
        print(f"不是文件：{rel}")
        return 2
    if p.stat().st_size > MAX_BYTES:
        print("文件太大")
        return 2
    _audit("kb.read", str(p))
    sys.stdout.write(p.read_text(encoding="utf-8", errors="replace"))
    return 0


def cmd_write(rel: str, content: str) -> int:
    p = _safe(rel)
    if p.suffix.lower() not in TEXT_EXT:
        print(f"只接受文本扩展名：{sorted(TEXT_EXT)}")
        return 2
    if len(content.encode("utf-8")) > MAX_BYTES:
        print("内容太大")
        return 2
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8", newline="\n")
    tmp.replace(p)
    _audit("kb.write", str(p), mode="w")
    print(f"已写：{p.relative_to(ROOT).as_posix()}（{len(content)} 字）")
    return 0


def cmd_list(rel: str) -> int:
    p = _safe(rel)
    if not p.exists():
        print("不存在")
        return 2
    rows = []
    for q in sorted(p.iterdir()):
        rows.append(
            {
                "name": q.name,
                "dir": q.is_dir(),
                "size": (q.stat().st_size if q.is_file() else None),
            }
        )
    print(json.dumps(rows, ensure_ascii=False, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("--k", type=int, default=5)
    r = sub.add_parser("read")
    r.add_argument("path")
    w = sub.add_parser("write")
    w.add_argument("path")
    w.add_argument("--content", default="")
    w.add_argument("--content-file", type=_pathlib.Path, default=None)
    ls = sub.add_parser("list")
    ls.add_argument("path", default="kb", nargs="?")
    a = ap.parse_args()
    try:
        if a.cmd == "search":
            return cmd_search(a.query, a.k)
        if a.cmd == "read":
            return cmd_read(a.path)
        if a.cmd == "write":
            content = a.content_file.read_text(encoding="utf-8") if a.content_file else a.content
            return cmd_write(a.path, content)
        return cmd_list(a.path)
    except ValueError as exc:
        print(f"拒绝：{exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
