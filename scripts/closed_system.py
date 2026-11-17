"""封闭系统：**拓扑（环面自同构）与虚数（幺正演化）两条构造**。

## 为什么需要它

`m6_pools.run_spont` **无法表达真正的封闭系统**——泄漏、复位、全局抑制都写死在核心里。
而用户指出的一条自洽性检查要求**封闭端**必须能测：

> 封闭幺正系统 ⇒ 态间距离不衰减 ⇒ `hold = ∞`。

没有封闭端，「越接近封闭 ⇒ hold 越长」这条闸门就没有锚点。

## 两条构造（在本引擎的 32×32 环面上，它们是同一个东西的两种写法）

### 拓扑：环面自同构（Arnold 猫映射）

```
(x, y) ↦ ((2x + y) mod 32, (x + y) mod 32)
```

整数矩阵 `[[2,1],[1,1]]` 行列式为 1 ⇒ 是环面上的**自同构**（面积保持的置换）。
**它同时是混沌的**——这正好用来分清两件事：

> **混沌 ≠ 退相干。** 混沌让轨迹**分离**，退相干让分支**不可分辨**。
> 封闭系统里前者有、后者无。

### 虚数：幺正演化

```
z ← exp(i·H·s) · z ，  H 厄米
```

`exp(iHs)` 是幺正的 ⇒ `⟨z1|z2⟩` 严格不变。

## 用途

1. **仪器锚点**：封闭端的 `hold` 必须是 `∞`（机器精度内的不变）；
2. **对照**：加一点点泄漏，`hold` 必须变成有限——这就是"开放性"这条轴。
"""

from __future__ import annotations

# ruff: noqa: N803, N806  # 物理惯例：H 是哈密顿量
import torch

SIDE = 32


def cat_map_perm(side: int = SIDE) -> torch.Tensor:
    """环面自同构的置换表。`perm[i]` = 第 `i` 个格点在映射后的位置。

    `[[2,1],[1,1]]` 在 `mod side` 下是双射（det = 1），所以**只是一个置换**。
    """
    perm = torch.empty(side * side, dtype=torch.long)
    for y in range(side):
        for x in range(side):
            nx = (2 * x + y) % side
            ny = (x + y) % side
            perm[y * side + x] = ny * side + nx
    return perm


def cat_map_step(state: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """`(B, N)` → 置换后 `(B, N)`。**范数与两态距离都严格不变。**"""
    return state[:, perm]


def cat_map_inverse_perm(side: int = SIDE) -> torch.Tensor:
    """逆置换（`[[1,-1],[-1,2]]`）。用于确认它确实是双射。"""
    p = cat_map_perm(side)
    inv = torch.empty_like(p)
    inv[p] = torch.arange(p.numel())
    return inv


def hermitian_hamiltonian(n: int, seed: int = 0) -> torch.Tensor:
    """随机厄米矩阵。`exp(i·H·s)` 因此是幺正的。"""
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(n, n, generator=g, dtype=torch.complex128)
    return (A + A.conj().T) / 2


def unitary_step(z: torch.Tensor, H: torch.Tensor, s: float) -> torch.Tensor:
    """`z ← exp(i·H·s) z`。**保内积**。"""
    ev, evec = torch.linalg.eigh(H)
    phase = torch.polar(torch.ones_like(ev), ev * s)
    U = evec @ torch.diag(phase) @ evec.conj().T
    return z @ U.T


def hold_of(evolve, z_a: torch.Tensor, z_b: torch.Tensor, steps: int, tol: float = 1e-9) -> float:
    """**分辨力半衰期**：`‖z_a − z_b‖` 衰减到初值一半所需的步数。不衰减返回 `inf`。"""
    d0 = float((z_a - z_b).norm())
    if d0 <= tol:
        return float("nan")
    for t in range(1, steps + 1):
        z_a, z_b = evolve(z_a), evolve(z_b)
        if float((z_a - z_b).norm()) <= 0.5 * d0:
            return float(t)
    return float("inf")
