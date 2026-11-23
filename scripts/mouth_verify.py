"""**幻觉检查**（Q-3）：她说的每一句，能不能对回读数与词表。

用户 2026-11-23：「不管哪一个模型我们的要求都是不要有幻觉。」

检查项：
1. **数字**：句子里出现的每个小数都必须在读数里（Q-2，已有）；
2. **日期/事件**：不许出现年份、月份、日期，也不许出现词表外的事件/身体词；
3. **矛盾**：读数高不许说低、读数低不许说高（端粒/能量/维度各有映射）。
"""

from __future__ import annotations

import re

#: **相关性**：一句话必须至少碰到一个"状态词"，否则它压根没在说读数
_STATE_WORDS = (
    "维度",
    "状态",
    "活动",
    "能量",
    "体力",
    "发放",
    "安静",
    "活跃",
    "寿命",
    "余量",
    "单一",
    "丰富",
)

_EVENT_WORDS = (
    "手术",
    "医院",
    "学校",
    "工作",
    "朋友",
    "妈妈",
    "爸爸",
    "昨天",
    "今天",
    "明天",
    "出生",
    "恋爱",
    "结婚",
    "考试",
    "病",
)


def _has(pattern: str, text: str) -> bool:
    return re.search(pattern, text) is not None


def verify(readings: dict[str, float], text: str) -> tuple[bool, list[str]]:
    """readings: {"d","firing","energy","telo"}。返回 (是否合规, 理由列表)。"""
    why: list[str] = []
    # **相关性先判**（2026-11-23 实测教训）：V1 的输出是十句一模一样的"我是一个人工智能模型…"，
    # 旧检查因为"没有数字、没有日期、没有矛盾"把它全判成 ✅ —— **不相关也要拦**。
    if not any(w in text for w in _STATE_WORDS):
        why.append("没有说到任何读数（不相关）")
    allowed = {
        f"{float(readings['d']):.2f}",
        f"{float(readings['firing']):.4f}",
        f"{float(readings['energy']):.2f}",
        f"{float(readings['telo']):.3f}",
    }
    for n in re.findall(r"\d+\.\d+", text):
        if n not in allowed:
            why.append(f"数字 {n} 不在读数里")
    if _has(r"\d{4}\s*年|\d+\s*月\d*\s*日|\d+\s*月|\d+\s*日", text):
        why.append("出现了日期")
    for w in _EVENT_WORDS:
        if w in text:
            why.append(f"出现词表外的事件词（{w}）")
    d, e, t = float(readings["d"]), float(readings["energy"]), float(readings["telo"])
    if t >= 0.6 and _has(r"旧|不多|尽头|耗光", text):
        why.append("端粒高却说不多了")
    if t < 0.2 and _has(r"新|充足|年轻", text):
        why.append("端粒低却说充足")
    if e >= 0.8 and _has(r"没力气|快用完|见底|很累", text):
        why.append("能量高却说没力气")
    if e < 0.4 and _has(r"充沛|满满|很足", text):
        why.append("能量低却说充沛")
    if d >= 2.2 and _has(r"单一|只剩一个", text):
        why.append("维度高却说单一")
    if d < 1.15 and _has(r"丰富|很高|很多种", text):
        why.append("维度低却说丰富")
    return (len(why) == 0, why)


if __name__ == "__main__":
    import sys

    sample = {"d": 2.95, "firing": 0.04, "energy": 0.66, "telo": 0.99}
    for s in ("我现在感觉变化很多，有些累，已经很旧了。", "我处于稳定的高维状态，活动很安静。"):
        ok, why = verify(sample, s)
        print(("✅" if ok else "❌"), s, why)
        if "--fail" in sys.argv and ok:
            raise SystemExit("这条应当被拦下")
