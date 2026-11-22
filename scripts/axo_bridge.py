"""她与 Axo 之间的**本地信件桥**（2026-11-23）。

用户：「给她 Axo 的接口，这样还可以解决没有人看她的话的问题，这是一个不错的交流窗口。」

**只走文件，不走网络**（唯一硬边界不变）。两边共用 `E:/world/bridge/`：

```
bridge/
  inbox/           人 → 她：每条一个 JSON {id, ts, text}
  outbox.jsonl     她 → 人：一行一条 {epoch, ts, kind, text}
```

她这一侧：每纪元读新到的信（注入输入并记账），写笔记/标记时把自己的话追加到 outbox。
Axo 这一侧：`tools/qiansui_bridge.py --watch` 看她说的话，`--send` 给她写信。
"""

from __future__ import annotations

import json
import pathlib
import time


def _root(root: pathlib.Path | str | None) -> pathlib.Path:
    return pathlib.Path(root or "E:/world/bridge")


def say(root, text: str, *, epoch: int = -1, kind: str = "note") -> pathlib.Path:
    """她说一句：追加到 outbox.jsonl。**不覆盖**，一行一条，谁都能读。"""
    r = _root(root)
    r.mkdir(parents=True, exist_ok=True)
    p = r / "outbox.jsonl"
    rec = {"epoch": int(epoch), "ts": round(time.time(), 3), "kind": str(kind), "text": str(text)}
    with p.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return p


def send(text: str, root=None, *, who: str = "human") -> pathlib.Path:
    """人给她写一封：`inbox/<ts>-<seq>.json`。写文件本身就是投递（她下一纪元会读）。"""
    r = _root(root) / "inbox"
    r.mkdir(parents=True, exist_ok=True)
    ts = time.time()
    p = r / f"{ts:.3f}-{who}.json"
    p.write_text(
        json.dumps({"ts": ts, "who": str(who), "text": str(text)}, ensure_ascii=False),
        encoding="utf-8",
        newline="\n",
    )
    return p


def read_inbox(root, after_ts: float = 0.0) -> tuple[list[dict], float]:
    """读她**还没看过**的信。返回 (新信, 新的水位)。水位只认**成功读到**的最大 ts。"""
    r = _root(root) / "inbox"
    if not r.exists():
        return [], float(after_ts)
    out, top = [], float(after_ts)
    for p in sorted(r.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        ts = float(d.get("ts", 0.0))
        if ts <= float(after_ts):
            continue
        out.append({"ts": ts, "who": d.get("who", "human"), "text": str(d.get("text", ""))})
        top = max(top, ts)
    out.sort(key=lambda x: x["ts"])
    return out, top


def tail_outbox(root, n: int = 20) -> list[dict]:
    """给人看：她最近说的 n 句。"""
    p = _root(root) / "outbox.jsonl"
    if not p.exists():
        return []
    rows = []
    for ln in p.read_text(encoding="utf-8").splitlines()[-int(max(1, n)) :]:
        try:
            rows.append(json.loads(ln))
        except Exception:
            continue
    return rows


def to_tokens(text: str, vocab: int = 64, cap: int = 64) -> list[int]:
    """把信变成她输入里的 token（与其它文本通道同口径：ord % vocab）。"""
    ids = [ord(ch) % int(vocab) for ch in str(text)]
    return ids[: int(cap)]
