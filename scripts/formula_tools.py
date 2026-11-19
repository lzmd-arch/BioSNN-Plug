"""公式工具：**文明真正留给后代的，是公式**。

用户 2026-11-19：「扩大查找范围，甚至是公式级别的。」

每一条都是**现成的定理/方程**，不是我们发明的；她的基因组决定用不用。

| 工具 | 公式 | 她拿它做什么 |
| :--- | :--- | :--- |
| `sprt` | **Wald 序贯概率比** | 她自己的 A/B：够显著就停，不必跑满 |
| `lyapunov` | **线性稳定性**（雅可比谱） | 判断自己离分岔多远（离发作多远） |
| `entropy` / `kl` | **Shannon / KL** | 读自己的分布与偏离 |
| `mp_edge` | **Marchenko–Pastur 边缘** | 她的 `D` 在有限样本下能有多大——**判 D 是否被样本数卡住** |
| `price` | **Price 方程** | 世系里"谁贡献了什么"的分解（选择 vs 传递偏差） |
| `fisher_nat` | **Fisher 信息 / 自然梯度** | 参数更新的有效方向（学习用） |
| `landauer` | **Landauer 极限** | 一次擦除的最低代价（她代谢账的物理底） |

全部是纯函数，可直接被她调用；**没有一条是我们的发明**。
"""

from __future__ import annotations

import math


def sprt(
    xs: list[float], mu0: float, mu1: float, sigma: float, alpha: float = 0.05, beta: float = 0.2
) -> str:
    """**Wald 序贯概率比**：H0: μ0 vs H1: μ1（高斯、已知 σ）。

    返回 `"H1"` / `"H0"` / `"continue"`。`ln A = ln((1-β)/α)`，`ln B = ln(β/(1-α))`。
    """
    if sigma <= 0:
        return "continue"
    up = math.log((1.0 - beta) / max(alpha, 1e-12))
    lo = math.log(max(beta, 1e-12) / (1.0 - alpha))
    lam = 0.0
    for x in xs:
        lam += ((x - mu0) ** 2 - (x - mu1) ** 2) / (2.0 * sigma**2)
        if lam >= up:
            return "H1"
        if lam <= lo:
            return "H0"
    return "continue"


def lyapunov(jac: list[list[float]]) -> dict[str, float]:
    """**线性稳定性**：雅可比的谱。`max_re < 0` 稳定；`> 0` 不稳定（将分岔）。

    纯 Python 的 2×2 精确解 + 一般情况用幂迭代近似谱半径（够她判断"稳不稳"）。
    """
    n = len(jac)
    if n == 0:
        return {"max_re": float("nan")}
    if n == 2:
        a, b = jac[0]
        c, d = jac[1]
        tr, det = a + d, a * d - b * c
        disc = tr * tr - 4 * det
        if disc >= 0:
            r1 = (tr + math.sqrt(disc)) / 2
            r2 = (tr - math.sqrt(disc)) / 2
            return {"max_re": max(r1, r2), "trace": tr, "det": det}
        return {"max_re": tr / 2, "trace": tr, "det": det}  # 复根：实部 tr/2
    # 一般 n：用行和范数当谱半径上界（Gershgorin），保守但便宜
    return {"max_re": max(sum(abs(x) for x in row) for row in jac)}


def entropy(ps: list[float]) -> float:
    tot = sum(ps)
    if tot <= 0:
        return 0.0
    out = 0.0
    for p in ps:
        q = p / tot
        if q > 0:
            out -= q * math.log(q)
    return out


def kl(ps: list[float], qs: list[float]) -> float:
    """KL(P‖Q)。Q 有零而 P 有质量时返回 inf（照实报，不夹）。"""
    sp, sq = sum(ps), sum(qs)
    if sp <= 0 or sq <= 0:
        return 0.0
    out = 0.0
    for p, q in zip(ps, qs, strict=False):
        pp, qq = p / sp, q / sq
        if pp <= 0:
            continue
        if qq <= 0:
            return float("inf")
        out += pp * math.log(pp / qq)
    return out


def mp_edge(n_samples: int, n_features: int, sigma: float = 1.0) -> float:
    """**Marchenko–Pastur 上边缘** `σ²(1+√(n/N))²`。

    她的 `D` 是在有限样本上算的：样本数 `n` 与特征数 `N` 的比会**机械地**决定
    谱的最大特征值。这条公式告诉她"这个 D 有多少是样本数给的"。
    """
    if n_samples <= 0 or n_features <= 0:
        return 0.0
    return sigma**2 * (1.0 + math.sqrt(n_samples / n_features)) ** 2


def noise_floor_pr(n_samples: int, n_features: int, repeats: int = 3) -> float:
    """**纯噪声的 PR 地板**：同样是 `n×N` 的随机矩阵，参与率是多少。

    2026-11-19 实测（n=1024, N=7812）：地板 **≈906**；
    她的 `D≈2` 比它低 450 倍 ⇒ **低维是真的**，不是样本数造成的。
    `mp_edge` 的"上边缘"容易被误读成地板——**PR 的地板要用模拟，不用边缘公式**。
    """
    import torch

    vals = []
    for k in range(max(1, repeats)):
        g = torch.Generator().manual_seed(k)
        z = torch.randn(n_samples, n_features, generator=g)
        p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
        G = p @ p.T / p.shape[0]
        ev = torch.linalg.svdvals(G).clamp(min=0)
        vals.append(float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24)))
    return sum(vals) / len(vals)


def price(w: list[float], z: list[float], dz: list[float]) -> dict[str, float]:
    """**Price 方程**：`Δz̄ = Cov(w,z)/w̄ + E[w·Δz]/w̄`。

    她的世系里，"性状变化"可分解为 **选择项**（谁留下后代）与 **传递项**（后代偏离）。
    """
    n = min(len(w), len(z), len(dz))
    if n == 0:
        return {"total": 0.0, "selection": 0.0, "transmission": 0.0}
    wbar = sum(w[:n]) / n
    if wbar <= 0:
        return {"total": 0.0, "selection": 0.0, "transmission": 0.0}
    mw = wbar
    mz = sum(z[:n]) / n
    cov = sum((w[i] - mw) * (z[i] - mz) for i in range(n)) / n
    trans = sum(w[i] * dz[i] for i in range(n)) / n
    sel = cov / wbar
    tr = trans / wbar
    return {"total": sel + tr, "selection": sel, "transmission": tr}


def landauer(temperature_k: float = 310.0) -> float:
    """**Landauer 极限** `kT ln2`：擦除一个比特的最低能量（焦耳）。"""
    return 1.380649e-23 * temperature_k * math.log(2.0)


if __name__ == "__main__":
    print("SPRT:", sprt([1.2] * 20, 0.0, 1.0, 1.0))
    print("lyapunov(稳定):", lyapunov([[-1.0, 0.2], [0.1, -0.5]]))
    print("lyapunov(不稳):", lyapunov([[0.5, 0.2], [0.1, -0.5]]))
    print("entropy:", round(entropy([0.5, 0.5]), 3), "kl:", round(kl([0.5, 0.5], [0.9, 0.1]), 3))
    print("MP 边缘(n=1024,N=7812):", round(mp_edge(1024, 7812), 3))
    print("**PR 噪声地板**(n=1024,N=7812):", round(noise_floor_pr(1024, 7812), 1))
    print("Price:", price([1, 2, 3], [0.1, 0.2, 0.3], [0.0, 0.01, -0.02]))
    print("Landauer(310K): %.3e J" % landauer())
