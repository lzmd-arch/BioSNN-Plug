"""她的记忆工具：**Axo 的嵌入召回**（只读、随时可查）。

用户 2026-11-19：「记忆本就应该是她随时可以查询的，我们的记忆系统本就支持她这么做。
直接接 Axo 的嵌入召回，Axo 本就是给她的。」

## 用的是哪一条

真库 `D:/AxoData/memory/mem.db`（只读）里有两个嵌入空间：
- `ollama/nomic-embed-text:latest@768`（336 条）← **用这个**：与 LoCoMo 基线同一模型；
- `local/bge-small-zh-v1.5@512`（336 条），留作后备。

查询：Ollama `nomic-embed-text` → 768 维 → 与库里向量做余弦 → 取 top-k 片段。

## 硬规矩

- **只读**（`mode=ro`）；**正文不进仓库、不进日志**——对外只给 `fingerprint()`；
- 她只在本机运行；**迁移到别的电脑要过审计**（用户 2026-11-19）。
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib as _pathlib
import sqlite3
import struct
import urllib.request

DB = _pathlib.Path("D:/AxoData/memory/mem.db")
SPACE = "ollama/nomic-embed-text:latest@768"
EMBED_MODEL = "nomic-embed-text:latest"
OLLAMA = "http://127.0.0.1:11434/api/embeddings"
SNIPPET = 240  # law=instrument 片段上限（字）


def _embed(text: str) -> list[float] | None:
    """Ollama 嵌入。**绕开系统代理**（loopback 不该进代理）。"""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    body = json.dumps({"model": EMBED_MODEL, "prompt": text}).encode()
    req = urllib.request.Request(OLLAMA, data=body, headers={"Content-Type": "application/json"})
    try:
        with opener.open(req, timeout=60) as fh:
            return json.load(fh).get("embedding")
    except Exception as exc:
        print(f"**嵌入失败**（Ollama 不可用？）：{type(exc).__name__}: {exc}")
        return None


def _vectors() -> list[tuple[list[float], str]]:
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "select e.vec, m.content from embeddings e join memories m using(memory_id) "
            "where e.space_id=?",
            (SPACE,),
        ).fetchall()
    finally:
        con.close()
    out = []
    for blob, content in rows:
        if not isinstance(content, str) or not content or not isinstance(blob, bytes):
            continue
        n = len(blob) // 4
        vec = list(struct.unpack(f"<{n}f", blob))
        out.append((vec, content))
    return out


def _snippet(content: str, q: set[str]) -> str:
    """**记忆是片段，不是整篇**：从第一处命中处截一段。"""
    if len(content) <= SNIPPET:
        return content
    pos = next((i for i, ch in enumerate(content) if ch in q), 0)
    lo = max(0, min(pos - SNIPPET // 3, len(content) - SNIPPET))
    return content[lo : lo + SNIPPET]


def query(text: str, k: int = 3) -> list[str]:
    """嵌入召回。返回最多 `k` 条片段（正文只在内存里）。"""
    if not text.strip():
        return []
    qv = _embed(text)
    if qv is None:
        return []
    qn = math.sqrt(sum(x * x for x in qv)) or 1.0
    scored = []
    for vec, content in _vectors():
        if len(vec) != len(qv):
            continue
        dot = sum(a * b for a, b in zip(qv, vec, strict=True))
        vn = math.sqrt(sum(x * x for x in vec)) or 1.0
        scored.append((dot / (qn * vn), content))
    scored.sort(key=lambda x: -x[0])
    q = set(text)
    return [_snippet(c, q) for _, c in scored[:k]]


def fingerprint(snippets: list[str]) -> str:
    """**可进日志的指纹**：条数与总长 + 哈希前缀。内容本身不出本机。"""
    joined = "\x00".join(snippets)
    return f"{len(snippets)} 条 / {len(joined)} 字 / sha256 {hashlib.sha256(joined.encode()).hexdigest()[:8]}"


if __name__ == "__main__":
    got = query("足球 比赛 记忆 聊天", k=3)
    print("检索结果指纹：", fingerprint(got))
    print("（正文不打印——私有库）")
