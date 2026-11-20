"""她的世界之声：千问 4B 的本地接口（2026-11-20）。

**它是什么**：一个**世界侧**的通道——每 K 纪元，按她的状态向她回一句话，
这句话被映射成 token 追加进她的输入（她听得到）。**不是她的嘴**，是世界的回话。
她的状态 → 提示词 → 千问 → 文字 → token → 她的输入：闭环里她是因，世界是果。

**边界**：只连本机 llama-server（127.0.0.1），不连外网；提示词只含她的数值状态，
不含任何用户数据；不把模型的输出当指令执行。

用法（由 `life_run.py --llm 1` 调用）：
    speak(url, state) -> str
    to_ids(text, vocab=64, cap=32) -> list[int]
"""

from __future__ import annotations

import json
import urllib.request


def _post(url: str, payload: dict, timeout: float = 45.0) -> dict:
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def state_line(state: dict) -> str:
    def g(k, nd=3):
        v = state.get(k)
        if v is None:
            return "?"
        return f"{v:.{nd}f}" if isinstance(v, float) else str(v)

    return (
        f"纪元 {g('epoch', 0)}：D={g('D', 2)}，发放={g('firing', 3)}，E={g('E', 2)}，"
        f"效价={g('valence', 2)}，唤醒={g('arousal', 2)}，状态={g('state', 0)}。"
    )


def speak(url: str, state: dict, *, temperature: float = 0.8, timeout: float = 45.0) -> str:
    """世界回她一句话（≤60 字）。失败抛异常，由调用方记 `llm_ok=False`。"""
    payload = {
        "model": "qwen",
        "messages": [
            {
                "role": "system",
                "content": "你是她世界里的声音。只回一句不超过 30 字的中文短句，"
                "不要解释、不要列表、不要引号。",
            },
            {"role": "user", "content": state_line(state) + "用一句短句回应她。"},
        ],
        "max_tokens": 64,
        "temperature": float(temperature),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    d = _post(url, payload, timeout=timeout)
    txt = (d["choices"][0]["message"].get("content") or "").strip()
    txt = txt.splitlines()[0] if txt else ""
    return txt[:60]


def to_ids(text: str, vocab: int = 64, cap: int = 32) -> list[int]:
    """文字 → 她的词表（取模）。与对话位/工具同一条通道。"""
    return [ord(ch) % vocab for ch in text][:cap]


def health(url: str, timeout: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8")).get("status") == "ok"
    except Exception:
        return False
