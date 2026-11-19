"""她的工具架：**文明的好工具，给她，不逼她重造**。

用户 2026-11-19：「我们文明的许多好工具没有给她，我们去要求她自己做。」

## 分工

- **工具**：来自我们的文明（最小二乘、统计、记忆、语言模型）；
- **用法**：她的基因组（SiG4 器 50–52：tool_trust / tool_appetite / memory_gain）；
- **判断**：她自己的生活——用坏了就换、就关。

## 架子上的东西

| 工具 | 是什么 | 她拿它做什么 |
| :--- | :--- | :--- |
| `slope` | 最小二乘 `y = a·x + b` | **量她自己的因果斜率**（代替我们硬写的解剖表） |
| `stats` | 中位/分位/稳健离散 | 读她自己的史链 |
| `memory` | Axo 的嵌入召回（只读） | 想起 |
| `llm` | 0.5B 的树读出 | 说/想（下一版接进生命环） |

`choose()` 由她的器官决定用哪件、信多少——**不在本模块里替她选**。
"""

from __future__ import annotations

import statistics


def slope(xs: list[float], ys: list[float]) -> dict[str, float]:
    """最小二乘 `y = a·x + b`。她用它量"我把这个器推一格，D 动多少"。"""
    n = min(len(xs), len(ys))
    if n < 2:
        return {"slope": float("nan"), "intercept": float("nan"), "n": n}
    mx, my = sum(xs[:n]) / n, sum(ys[:n]) / n
    den = sum((x - mx) ** 2 for x in xs[:n])
    if den <= 1e-18:
        return {"slope": float("nan"), "intercept": float("nan"), "n": n}
    a = sum((x - mx) * (y - my) for x, y in zip(xs[:n], ys[:n], strict=True)) / den
    return {"slope": a, "intercept": my - a * mx, "n": n}


def stats(xs: list[float]) -> dict[str, float]:
    """稳健描述：中位、10/90 分位、MAD。**不用均值**——她的分布经常有长尾。"""
    v = sorted(float(x) for x in xs)
    if not v:
        return {"n": 0}
    med = statistics.median(v)
    mad = statistics.median([abs(x - med) for x in v])
    lo = v[int(0.1 * (len(v) - 1))]
    hi = v[int(0.9 * (len(v) - 1))]
    return {"n": len(v), "median": med, "p10": lo, "p90": hi, "mad": mad}


def choose(organs: dict | None, epoch: int) -> str | None:
    """**用哪件工具由她的器官定**：`tool_appetite` 太低就不碰工具。

    返回工具名或 `None`。这里只做"要不要、哪一类"，**不做决策质量的判断**。
    """
    if not organs:
        return None
    appetite = float(organs.get("tool_appetite", 0.0))
    trust = float(organs.get("tool_trust", 0.0))
    import hashlib

    h = int(hashlib.sha256(f"{epoch}".encode()).hexdigest(), 16)
    if (h % 1000) / 1000.0 > appetite:
        return None
    return "memory" if trust > 0.5 else "slope"
