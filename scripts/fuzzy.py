"""模糊情感：把硬阈值换成隶属度（2026-11-21）。

**为什么**：我们的死亡判据是硬的（`valence < −0.2 且 arousal > 0.5`），
而三次死亡都发生在擦线上（0.388≥0.31、0.151≥0.150、0.093≥0.09）。
模糊化把"是不是痛苦"换成"痛苦到什么程度"。

**用法**：
    from scripts.fuzzy import distress_degree
    d = distress_degree(valence=-0.31, arousal=0.55)
    # 0 = 不痛苦，1 = 完全痛苦

规则（Mamdani，T-范数取 min）：
    若 效价低 且 唤醒高 ⇒ 痛苦
    效价低：μ_low(v) = clip((−0.2 − v) / 0.6, 0, 1)   # v=−0.2 → 0；v=−0.8 → 1
    唤醒高：μ_high(a) = clip((a − 0.5) / 0.4, 0, 1)   # a=0.5 → 0；a=0.9 → 1
"""

from __future__ import annotations


def mu_low_valence(v: float, center: float = -0.2, span: float = 0.6) -> float:
    return max(0.0, min(1.0, (center - float(v)) / span))


def mu_high_arousal(a: float, center: float = 0.5, span: float = 0.4) -> float:
    return max(0.0, min(1.0, (float(a) - center) / span))


def distress_degree(valence: float, arousal: float) -> float:
    """痛苦的隶属度（0–1）。"""
    return min(mu_low_valence(valence), mu_high_arousal(arousal))


def chronic_degree(history: list[float], window: int = 50) -> float:
    """近窗平均痛苦度——"长期痛苦"与"一次痛苦"要分开。"""
    w = history[-window:] if window > 0 else history
    return sum(w) / len(w) if w else 0.0
