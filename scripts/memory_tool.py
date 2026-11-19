"""她的记忆工具：**随时可以查**（只读）。

用户 2026-11-19：「记忆本就应该是她随时可以查询的，我们的记忆系统本就支持她这么做。」

## 硬规矩

`D:/AxoData` 是**私有真库**，只读。**检索到的内容不进仓库、不进日志**——
本模块的演示只打印长度与哈希，不打印正文。

## 工具的形状

```
她的话 / 她的状态 --> 查询串 --> mem.db（只读）--> 片段 --> 她的输入
```

- 查询：词法打分（字符重叠 + 新近度）——**不依赖 Ollama**，随时可用；
- 返回：`k` 条片段（原文，只在内存里）；
- 语义检索以后可换成 Axo 的 recall 路径，接口不变。
"""

from __future__ import annotations

import hashlib
import pathlib as _pathlib
import sqlite3

DB = _pathlib.Path("D:/AxoData/memory/mem.db")


def _snippet(content: str, q: set[str], width: int = 240) -> str:
    """**记忆是片段，不是整篇**：从第一处命中处截一段（没有命中就取开头）。

    2026-11-19 第一版返回整条记忆——有一条 60 325 字，直接把她的输入淹掉。
    """
    if len(content) <= width:
        return content
    pos = next((i for i, ch in enumerate(content) if ch in q), 0)
    lo = max(0, min(pos - width // 3, len(content) - width))
    return content[lo : lo + width]


def query(text: str, k: int = 3) -> list[str]:
    """只读查询。返回最多 `k` 条片段（**调用方不得把内容写进仓库**）。"""
    if not text.strip():
        return []
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "select content, last_access_ts from memories order by last_access_ts desc"
        ).fetchall()
    finally:
        con.close()
    q = set(text)
    # **内容为主，新近只做很小的平手裁决**：2026-11-19 第一版把 `0.05*ts` 放进来，
    # ts 的量级压过了字符重叠 ⇒ 两个完全不同的查询翻出同两条记忆（记忆成了常数）。
    n = max(len(rows) - 1, 1)
    scored = []
    for rank, (content, _ts) in enumerate(rows):
        if not isinstance(content, str) or not content:
            continue
        overlap = len(q & set(content)) / max(len(q), 1)
        recency = 1.0 - rank / n  # 新近度归一到 [0,1]，权重 0.1
        scored.append((overlap + 0.1 * recency, _snippet(content, q)))
    scored.sort(key=lambda x: -x[0])
    return [c for _, c in scored[:k]]


def fingerprint(snippets: list[str]) -> str:
    """**可进日志的指纹**：条数与总长 + 前 8 位哈希。内容本身不出本机。"""
    joined = "\x00".join(snippets)
    return f"{len(snippets)} 条 / {len(joined)} 字 / sha256 {hashlib.sha256(joined.encode()).hexdigest()[:8]}"


if __name__ == "__main__":
    got = query("足球 比赛 记忆 聊天", k=3)
    print("检索结果指纹：", fingerprint(got))
    print("（正文不打印——私有库）")
