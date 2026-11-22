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


def relative_signal(signal_hist: list[float], signal_now: float) -> float:
    """把她的自评信号换成**相对她自己典型值的倍数**（2026-11-23）。

    **为什么必须这样**：`world_choice` 的阈值来自基因组，范围 [1.0, 2.5]；
    而她的 `signal` 实测中位 20.3（1% 分位 4.35）。直接比等于"几乎永远看不懂"，
    一旦关掉世界就永不重开——实测 20 个个体全部 75%–80% 静默。
    换成倍数之后，基因组那组数字的语义才成立（"我自己典型信号的两倍"）。
    """
    vals = [float(v) for v in signal_hist if v == v]
    if not vals:
        return float(signal_now)
    vals.sort()
    # 用 **p75** 而不是中位数：中位数是"一半的时候都算看不懂"，太宽松；
    # p75 = "她自己平时偏高的那一档"，与"看不懂"的语义相符。
    pos = 0.75 * (len(vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    ref = vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)  # 线性插值（与 numpy 的 percentile 同口径）
    return float(signal_now) / max(ref, 1e-6)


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
