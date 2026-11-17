"""凝聚态读数：**占据谱 + 涡旋（拓扑）**

## 用户 2026-11-17

> 「她的分布可以是离散或者什么其他的，但**实际投影是凝聚态**。」

## 这把尺子为什么对

BEC 的 **Penrose–Onsager 判据**：一体密度矩阵有一个**宏观占据**本征值 ⇒ 凝聚。
我们测到的正是这个：最大本征值占比 ≈ 1（纯凝聚），而脉冲率 PR 高达 42。

⇒ **她不是"没有状态空间"，她是「一个凝聚态」。**
离散/拓扑结构**不在样本之间的散布里，而在凝聚体波函数内部**。

## 两个量

| 量 | 定义 | 读什么 |
| :--- | :--- | :--- |
| **凝聚占比** `λ₀/Σλ` | 最大占据本征值的份额 | ≈1 = 纯凝聚；几个可比 ⇒ **碎片化**（像 qudit） |
| **涡旋数** | 32×32 环面上**逐格点绕数**的绝对值 ≥1 的格子数 | **波函数内部的拓扑缺陷** |

涡旋是**单模内部**的结构——簇数、参与比都看不见它。
"""

from __future__ import annotations

# ruff: noqa: N806
import torch

SIDE = 32


def occupation(psi: torch.Tensor) -> dict[str, float]:
    """占据谱：凝聚占比与碎片化度。`psi` 为 `(B, N)`（实或复）。"""
    p = psi / psi.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.conj().T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    s = float(ev.sum())
    if s <= 0:
        return {"condensate": 0.0, "fragmentation": 0.0, "n_modes": 0.0}
    share = ev / s
    top = float(share[0])
    return {
        "condensate": top,
        "fragmentation": float((share > 0.1 * top).sum()),
        "n_modes": float((share > 1e-6).sum()),
    }


def vorticity(field: torch.Tensor) -> torch.Tensor:
    """逐格点绕数（plaquette winding），返回 `(S, S)` 整数张量。

    `field` 为 `(S, S)` 的**复**场；角度差都折到 `(−π, π]`。
    """

    def ang(z: torch.Tensor) -> torch.Tensor:
        return torch.angle(z)

    a = ang(field)
    dx = ang(torch.roll(field, -1, 0) / field.clamp(min=1e-30)) if False else None
    _ = dx
    d1 = torch.remainder(a - torch.roll(a, 1, 0) + torch.pi, 2 * torch.pi) - torch.pi
    d2 = torch.remainder(torch.roll(a, -1, 0) - a + torch.pi, 2 * torch.pi) - torch.pi
    d3 = (
        torch.remainder(torch.roll(a, -1, 1) - torch.roll(a, -1, 0) + torch.pi, 2 * torch.pi)
        - torch.pi
    )
    d4 = torch.remainder(a - torch.roll(a, -1, 1) + torch.pi, 2 * torch.pi) - torch.pi
    return torch.round((d1 + d2 + d3 + d4) / (2 * torch.pi)).to(torch.int64)


def vortex_count(field: torch.Tensor) -> int:
    v = vorticity(field)
    return int((v.abs() >= 1).sum())


def dominant_mode(psi: torch.Tensor, side: int = SIDE) -> torch.Tensor:
    """主凝聚模的空间波函数 `(S, S)`。`psi` 为 `(B, N)`。"""
    p = psi / psi.norm(dim=1, keepdim=True).clamp(min=1e-24)
    R = p.conj().T @ p / p.shape[0]
    _ev, evec = torch.linalg.eigh(R)
    v = evec[:, -1]
    return v.reshape(side, side)
