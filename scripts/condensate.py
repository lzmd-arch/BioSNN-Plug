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
    """逐格点绕数（plaquette winding），`(S,S)` 整数张量。

    **2026-11-17 修正**（用户提醒「注意环面上的矢量场」）：
    初版的四条边没拼成**闭合**回路，带符号总和不为零。
    正确做法用**链变量**：

    ```
    lx(i,j) = wrap[θ(i,j+1) − θ(i,j)]        x 方向链
    ly(i,j) = wrap[θ(i+1,j) − θ(i,j)]        y 方向链
    w(i,j)  = lx(i,j) + ly(i,j+1) − lx(i+1,j) − ly(i,j)
    ```

    这样 `Σ_ij w = 0` **按构造成立**（望远镜求和，环面无边界）。
    """
    th = torch.angle(field)
    two_pi = 2 * torch.pi

    def wrap(x: torch.Tensor) -> torch.Tensor:
        return torch.remainder(x + torch.pi, two_pi) - torch.pi

    lx = wrap(torch.roll(th, -1, 1) - th)
    ly = wrap(torch.roll(th, -1, 0) - th)
    w = lx + torch.roll(ly, -1, 1) - torch.roll(lx, -1, 0) - ly
    return torch.round(w / two_pi).to(torch.int64)


def supported_vorticity(field: torch.Tensor, amp_floor: float = 0.0) -> torch.Tensor:
    """**过振幅闸的绕数**：只有四角振幅都够大的格点才算数。

    **默认 `amp_floor = 0`（不过闸）**。2026-11-17 实测纠正：涡旋核正是 `|ψ| → 0`
    的地方，把低振幅格点排除等于**把涡旋本身删掉**——配对被破坏、奇偶性被破坏。
    正确的仪器检查是 `vortex_guards()` 里的两条：带符号和为 0、总数为偶。
    """
    v = vorticity(field)
    a = field.abs()
    # 四角取最小振幅；太小的格点直接抹掉
    quad = torch.minimum(
        torch.minimum(a, torch.roll(a, -1, 0)),
        torch.minimum(torch.roll(a, -1, 1), torch.roll(torch.roll(a, -1, 0), -1, 1)),
    )
    return torch.where(quad >= amp_floor * float(a.max()), v, torch.zeros_like(v))


def vortex_count(field: torch.Tensor, amp_floor: float = 0.0) -> int:
    return int((supported_vorticity(field, amp_floor).abs() >= 1).sum())


def vortex_guards(field: torch.Tensor, amp_floor: float = 0.0) -> dict:
    """**两条零成本守卫**（用户 2026-11-17）。

    1. **带符号总和必为 0** —— 离散旋度是梯度，环面上没有边界；
    2. **总涡旋数必为偶** —— 正负绕数必须配对。**报出奇数 = 仪器 bug，不用问物理。**
    """
    v = supported_vorticity(field, amp_floor)
    signed = int(v.sum())
    total = int((v.abs() >= 1).sum())
    return {
        "signed_sum": signed,
        "total": total,
        "signed_ok": signed == 0,
        "parity_ok": total % 2 == 0,
    }


def dominant_mode(psi: torch.Tensor, side: int = SIDE) -> torch.Tensor:
    """主凝聚模的空间波函数 `(S, S)`。`psi` 为 `(B, N)`。"""
    p = psi / psi.norm(dim=1, keepdim=True).clamp(min=1e-24)
    R = p.conj().T @ p / p.shape[0]
    # **用 SVD 不用 eigh**：2026-11-17 第三次遇到 eigh 不收敛（重复本征值太多）。
    # 对厄米半正定矩阵，右奇异向量就是本征向量，且 SVD 数值稳得多。
    _U, _S, Vh = torch.linalg.svd(R)
    v = Vh[0].conj()
    return v.reshape(side, side)
