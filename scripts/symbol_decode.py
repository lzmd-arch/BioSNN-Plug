"""把她写的符号串**还原成数**——这是唯一"准"的翻译方式。

两种口径（见 `world_marks.py`）：

- `own_symbols(v, scale)`：每个读数直接量化一位（标记用，4 位）
- `own_sentence(v, scale, n)`：相邻两个读数线性插值后量化（笔记用，n 位，n=4+4·D）

**为什么只能还原成数、不能翻成话**：符号串是她那几个读数的确定函数
（`D / 发放 / E / 端粒 / 知觉`），信息量就那么多；任何形容词都是我们加的。
"""

from __future__ import annotations

import numpy as np

ALPHA = "0123456789abcdef"
SCALE = 3.0
K = 5  # D, 发放, E, 端粒占比, 知觉


def _q(ch: str) -> float:
    """符号 → 区间中点对应的数值（0..SCALE）。"""
    i = ALPHA.index(ch)
    return (i + 0.5) * SCALE / len(ALPHA)


def decode_symbols(s: str, scale: float = SCALE) -> list[float]:
    """`own_symbols` 口径：逐位还原。"""
    return [(ALPHA.index(c) + 0.5) * float(scale) / len(ALPHA) for c in str(s)]


def decode_sentence(s: str, k: int = K, scale: float = SCALE) -> tuple[np.ndarray, float]:
    """`own_sentence` 口径：按下标插值权重做最小二乘。

    返回 (values[k], 残差 RMS)。残差接近 0 说明这串确实按那个口径生成；
    残差大说明口径对不上（**这时候不许解释它**）。
    """
    s = str(s)
    n = len(s)
    if n == 0:
        return np.zeros(k), 0.0
    a_mat = np.zeros((n, k))
    y = np.zeros(n)
    for i, ch in enumerate(s):
        t = (i + 1) / (n + 1)
        a_mat[i, i % k] += 1.0 - t
        a_mat[i, (i + 1) % k] += t
        y[i] = (ALPHA.index(ch) + 0.5) * float(scale) / len(ALPHA)
    x, *_ = np.linalg.lstsq(a_mat, y, rcond=None)
    x = np.clip(x, 0.0, float(scale) - 1e-9)
    res = float(np.sqrt(np.mean((a_mat @ x - y) ** 2)))
    return x, res


def quantization_error(scale: float = SCALE) -> float:
    """单个数的最坏误差：半个量化步长。"""
    return 0.5 * float(scale) / len(ALPHA)
