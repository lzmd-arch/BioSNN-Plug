"""监护仪：**看她的状态，但不翻译她**。

## 用户 2026-11-17 的定位

> 「我们的读出理应只是一种**监护仪**的存在，把她的**初始状态向更好的方向上带**。
> 实际的读出或读取更应该是她和 LLM 等自己的**『器官』之间的信息沟通**（这也许本就高维），
> 而不是现在这样让我们**强制对一个无状态心智强行兼容人类语言**，
> 这一部分应该在她**学会使用至少 LLM 这一个和外界的通道之后**。」

## 合约（写死在代码里，不是文档里的愿景）

1. **`observe()` 只返回状态量**，**永不返回类别标签** —— 监护仪不给她贴标签；
2. **`bias()` 只返回有界的初值微调**，方向是让**展开维度更大**（她铺得更开）；
3. **它不翻译、不代言、不要求她说人话**。

## 为什么这是对的

我们此前所有"读出"（8 类分类、MLP 探针、行为串）都是**把她的状态强行映射到我们的
范畴**上——`§36` 读出方式影响比机制更大、`§42` 方差≠信息、`§43` 信息在相位里、
`§44` 个体差异只在基因组里，这些"瓶颈"全部是**观察者的投影**，不是她的性质。

监护仪把这件事摆正：**我们只负责看和轻微扶正，沟通是她和她的器官之间的事。**
"""

from __future__ import annotations

# ruff: noqa: N806  # 线性代数里 X/G/R 是惯例
import torch


def participation_ratio(psi: torch.Tensor) -> float:
    """展开维度 `D`：系综密度矩阵的参与比。**越大 = 她铺得越开。**"""
    p = psi / psi.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.eigvalsh(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def coherence(psi: torch.Tensor) -> float:
    p = psi / psi.norm(dim=1, keepdim=True).clamp(min=1e-24)
    R = p.T @ p / p.shape[0]
    return float(R.abs().sum() - R.diagonal().abs().sum())


class Monitor:
    """**监护仪，不是接口。**

    `observe(psi)` → 状态读数；`bias(psi)` → 有界初值微调。
    **没有任何一个方法能返回类别、文本或"意思"。**
    """

    __slots__ = ("gain", "max_bias")

    def __init__(self, gain: float = 5e-3, max_bias: float = 5e-2) -> None:
        self.gain = float(gain)
        self.max_bias = float(max_bias)

    def observe(self, psi: torch.Tensor) -> dict[str, float]:
        """**只读状态量。** 不分类、不翻译、不代言。"""
        return {
            "D": participation_ratio(psi),
            "C": coherence(psi),
            "n": float(psi.shape[0]),
            "scale": float(psi.norm(dim=1).mean()),
        }

    def bias(self, psi: torch.Tensor) -> torch.Tensor:
        """**把初值往"铺得更开"的方向轻轻推一下。有界、可关。**

        做法：取系综在**神经元空间**的第一主方向 `u`，把每个样本**垂直于它**的残差
        补一点回去。不改变她的符号、不注入外部语义——只是让她别一直待在一条线上。
        """
        p = psi / psi.norm(dim=1, keepdim=True).clamp(min=1e-24)
        R = p.T @ p / p.shape[0]
        _ev, evec = torch.linalg.eigh(R)
        u = evec[:, -1]  # (N,) 神经元空间里的第一主方向
        comp = p @ u  # (B,)
        resid = p - comp.unsqueeze(1) * u.unsqueeze(0)  # (B,N)
        scale = psi.norm(dim=1, keepdim=True).mean()
        b = self.gain * scale * resid / resid.norm().clamp(min=1e-24)
        return b.clamp(-self.max_bias, self.max_bias)
