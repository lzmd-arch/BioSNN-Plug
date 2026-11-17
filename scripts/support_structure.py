"""支撑集结构：**参与比对离散与拓扑是盲的**。

## 用户 2026-11-17

> 「假如是……那么她在**状态空间的分布甚至是拓扑、离散**等很多种我们没有考虑的方式。」

## 为什么必须换观测量

参与比 `D` 只看**二阶矩**。两个反演对称的纯态 `{+v, −v}` 中心化后协方差秩 1 ⇒ `D = 1`，
**但那是一个 qubit**。正三角形三个顶点 ⇒ `D = 2`，**但那是 qutrit**。

⇒ **`D = 1` 不等于"一个点"。** 它只说明"展布张成 1 个方向"，
不说明支撑集是几个点、什么形状。

## 换成什么

| 量 | 测什么 |
| :--- | :--- |
| **簇数** `n_cluster` | 离散程度（有几个可分辨的状态团） |
| **β₀** | 支撑集的连通分量数（比簇数更弱、更稳） |
| **β₁** | 回路数（拓扑结构） |
| **谱** `{λ_i}` | 密度矩阵全谱，而不是一个参与比 |

复用了 `genome_history.betti()`。
"""

from __future__ import annotations

# ruff: noqa: N806
import torch

from scripts.genome_history import betti


def _normalize(z: torch.Tensor) -> torch.Tensor:
    return z / z.norm().clamp(min=1e-24)


def cluster_count(z: torch.Tensor, eps: float) -> int:
    """把样本按 `eps` 半径做单链接聚类，返回簇数。`z` 为 `(B, d)`。"""
    n = z.shape[0]
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if float((z[i] - z[j]).norm()) <= eps:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    return len({find(i) for i in range(n)})


def spectrum(z: torch.Tensor) -> list[float]:
    """系综密度矩阵的非零谱，降序。"""
    p = _normalize(z)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    ev = ev[ev > 1e-12]
    return [float(x) for x in ev]


def structure(z: torch.Tensor, eps: float) -> dict:
    """一次性给出：簇数、`β₀`、`β₁`、谱、参与比。"""
    p = _normalize(z)
    ev = spectrum(z)
    d = (sum(ev) ** 2) / max(sum(x * x for x in ev), 1e-24)
    pts = [[float(x) for x in p[i]] for i in range(p.shape[0])]
    b0, b1 = betti(pts, eps)
    return {
        "n_cluster": cluster_count(p, eps),
        "b0": b0,
        "b1": b1,
        "D": d,
        "n_spec": len(ev),
        "top_share": ev[0] / sum(ev) if ev else 0.0,
    }
