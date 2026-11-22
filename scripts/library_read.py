"""她的**阅读**：从自己的图书馆里挑一段读。与 `--world library`（被喂）是两条路。

- **喂**（`--world library`）：外生排程，不看她的状态 —— 用来测"她的符号有没有世界"；
- **读**（本模块）：**她自己挑**，挑哪本由她的状态决定 —— 用来长"她想知道什么"。

选择规则（写死，可复算）：`score = (多久没读 + 1) × (1 − 熟悉度)`，取最大。
熟悉度 = 读完之后她的 `sep`（分离度）的 EMA，截到 [0,1]（`sep` 越大 = 这次读得越分得开）。
没有读数的一律按"不熟"算。
"""

from __future__ import annotations

import json
import pathlib

STATE = "read_state.json"


def _state_path(root: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(root) / STATE


def load(root: pathlib.Path) -> dict:
    p = _state_path(root)
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                d.setdefault("books", {})
                return d
        except Exception:
            pass
    return {"books": {}}


def save(root: pathlib.Path, st: dict) -> None:
    _state_path(root).write_text(
        json.dumps(st, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


def _lengths(root: pathlib.Path) -> dict[str, int]:
    cat = json.loads((pathlib.Path(root) / "catalog.json").read_text(encoding="utf-8"))
    out = {}
    for b in cat.get("books", []):
        out[b["id"]] = int(b.get("chars", 0))
    for w in cat.get("written", []):
        out[w["id"]] = int(w.get("chars", 0))
    return out


def choose(root: pathlib.Path, epoch: int, span: int = 48) -> dict:
    """挑一本、定位一个起点。**只有她自己的账参与**，无随机数。"""
    st = load(root)
    books = st.setdefault("books", {})
    lens = _lengths(root)
    best_id, best = None, -1e18
    for bid in lens:
        b = books.get(bid, {})
        last = int(b.get("last", -1))
        fam = float(b.get("familiarity", 0.0))
        score = (epoch - last) * (1.0 - min(max(fam, 0.0), 1.0))
        if score > best:
            best_id, best = bid, score
    assert best_id is not None
    b = books.setdefault(best_id, {"offset": 0, "familiarity": 0.0, "last": -1})
    n = lens[best_id]
    start = int(b.get("offset", 0)) % max(1, n)
    return {"id": best_id, "start": start, "chars": min(int(span), max(1, n - start))}


def update(root: pathlib.Path, book_id: str, epoch: int, sep: float, rho: float = 0.7) -> None:
    """读完一页：把起点往后推，并按她这次的分离度更新熟悉度。"""
    st = load(root)
    b = st.setdefault("books", {}).setdefault(
        book_id, {"offset": 0, "familiarity": 0.0, "last": -1}
    )
    n = int(_lengths(root).get(book_id, 0))
    b["offset"] = (int(b.get("offset", 0)) + 48) % max(1, n)
    val = min(max(float(sep) / 3.0, 0.0), 1.0) if sep == sep else 0.0
    b["familiarity"] = rho * float(b.get("familiarity", 0.0)) + (1.0 - rho) * val
    b["last"] = int(epoch)
    st["reads"] = int(st.get("reads", 0)) + 1
    save(root, st)
