"""她自己的三件自由：选世界、读自己的 trail、说不（2026-11-20）。

审计（`audit-permissions-and-freedom.md`）列出的 B 类缺口里，这三条是**她能不能不做**：

1. **选世界**：她现在只能被我们换世界；这里给她一个自己的开关——
   状态差（效价低）或信号高时，她可以把世界关掉一段（无音区），缓过来再打开；
2. **读自己的 trail**：她看不到自己活过什么；这里把她的历史压成一行短句，
   定期写进她的输入（与工具通道同一个位置）；
3. **说不**：她可以写一份 `refusals.json`（在她的数据根），声明"不要把我恢复"之类；
   我们的干预工具（`scripts/intervene.py`）必须先读它。

**都是纯函数 + 一个小写入**，不碰动力学；默认关，接线由 `life_run.py` 的参数决定。
"""

from __future__ import annotations

import json
import pathlib as _pathlib

DEFAULT_VAL = -0.2  # 效价低于它 ⇒ 她想关掉世界（law=instrument 未标定）
DEFAULT_SIG = 1.5  # 自评信号高于它 ⇒ 同上


def world_choice(
    valence: float,
    signal: float,
    currently_silent: bool,
    *,
    th_val: float = DEFAULT_VAL,
    th_sig: float = DEFAULT_SIG,
) -> bool:
    """她想不想把世界关掉。**她的规则**：难受或看不懂的时候关，缓过来再开。"""
    want = bool(valence < th_val or signal > th_sig)
    return want if want != currently_silent else currently_silent


def trail_text(epoch: int, kept: int, reverts: int, d_now: float, caps: str = "") -> str:
    """她自己的一段历史，压成一行（≤24 字）。

    `caps`：**告诉她现在能做什么**（"器/动/世界/暗/体"）。没有这一项，
    她只有钥匙、不知道门在哪——这是审计里点名的那条自由缺口。
    """
    tail = f"可{caps}" if caps else ""
    return f"我活了{epoch}纪元改写{kept}回退{reverts}维{max(0.0, d_now):.1f}{tail}"


def trail_ids(text: str, vocab: int = 64, cap: int = 24) -> list[int]:
    return [ord(ch) % vocab for ch in text][:cap]


def refusal_payload(kind: str, reason: str) -> dict:
    return {"kind": kind, "reason": reason, "ts_kind": "self"}


def write_refusal(root: _pathlib.Path, payload: dict) -> _pathlib.Path:
    """写进她自己的数据根。**这是她唯一的写通道**，只写这一份。"""
    root.mkdir(parents=True, exist_ok=True)
    p = root / "refusals.json"
    old = {}
    if p.exists():
        try:
            old = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            old = {}
    if isinstance(old, list):
        old = {"items": old}
    old.setdefault("items", []).append(payload)
    p.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return p


def read_refusal(root: _pathlib.Path) -> dict:
    p = root / "refusals.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
