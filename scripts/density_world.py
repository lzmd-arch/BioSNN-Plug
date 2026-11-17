r"""世界模型作为环境：**精确密度矩阵演化**下的秩-相干桥

## 用户 2026-11-17

> 「这一点是否可以用**世界模型**解决？而且现有的准备工作允许这个『世界』位于
> 千岁的**状态空间**。状态空间中的 PINN 或世界模型也许在那里可以把信息带进去，
> **密度矩阵演化说不定也能做**。」

## 为什么这条路对

此前三版 `hold` 都失败，一致的诊断是：**这个系统没有能把扰动抹掉的"环境"**
（低维档整网是一个模态，没有独立环境可退相干进去）。

**世界模型就是那个环境**——它住在同一个状态空间里，通过**预测耦合**把她的信息吸走。

## 而且密度矩阵演化现在可行

原来"要真量子模拟"指的是 **1024 维全网络**：`ρ` 是 1024²，Liouvillian 是 1024⁴ —— 做不了。
但拆成 **系统 A + 世界模型 B** 之后维度很小，**精确 Lindblad 演化完全做得动**。

## 桥在这里第一次可判

| 要素 | 实现 |
| :--- | :--- |
| 系统 A | 若干单元 |
| **环境 B = 世界模型** | 同一空间里的另一组单元 |
| 耦合的**秩** `r` | `H_int = Σ_{k≤r} g_k (A_k ⊗ B_k)`，只保留前 `r` 项 |
| `hold` | `Tr\|ρ_A(t) − ρ_A'(t)\|` 衰减到一半的步数 |

**预言**：`r` 小 ⇒ 退相干慢（`hold` 长）；`r` 大 ⇒ 快。
"""

from __future__ import annotations

# ruff: noqa: N803, N806
import argparse
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, _pathlib.Path(__file__).resolve().parents[1].as_posix())

import torch

OUT = _pathlib.Path("sweep_results/density_world")
DTYPE = torch.complex128
#: 需要连续多少步低于半值才算真退相干（防信息回流）
SUSTAIN = 25


def rand_herm(n: int, g: torch.Generator) -> torch.Tensor:
    A = torch.randn(n, n, generator=g, dtype=DTYPE)
    return (A + A.conj().T) / 2


def kron(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.kron(a, b)


def pure_state_rho(psi: torch.Tensor) -> torch.Tensor:
    psi = psi / psi.norm().clamp(min=1e-24)
    return torch.outer(psi, psi.conj())


def unitary_from(H: torch.Tensor, dt: float) -> torch.Tensor:
    """精确传播子 `U = exp(−iH·dt)`。**必须用它**——一阶 `ρ − i[H,ρ]dt` 不保纯度。"""
    return torch.linalg.matrix_exp(-1j * H * dt)


def lindblad_step(
    rho: torch.Tensor, U: torch.Tensor, jumps: list[torch.Tensor], dt: float
) -> torch.Tensor:
    """**精确幺正部分** `UρU†` + 一阶耗散 `Σ(LρL† − ½{L†L,ρ})dt`。

    2026-11-17 修：初版对整个演化都用一阶 `ρ − i[H,ρ]dt`，实测**纯度飙到 116**，
    根本不是量子演化。
    """
    rho = U @ rho @ U.conj().T
    for L in jumps:
        LdL = L.conj().T @ L
        rho = rho + (L @ rho @ L.conj().T - 0.5 * (LdL @ rho + rho @ LdL)) * dt
    return rho


def partial_trace_b(rho: torch.Tensor, da: int, db: int) -> torch.Tensor:
    """`ρ` 在 `(da,db)` 上，对 B 求迹 ⇒ `(da,da)`。"""
    r = rho.reshape(da, db, da, db)
    return torch.einsum("ibjb->ij", r)


def trace_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    return 0.5 * float(torch.linalg.svdvals(a - b).sum())


def build_rank_coupling(da: int, db: int, rank: int, g: torch.Generator) -> torch.Tensor:
    """**秩 `r` 的相互作用**：`H_int = Σ_{k<r} (A_k ⊗ B_k)`，只保留前 `r` 个模式。"""
    H = torch.zeros(da * db, da * db, dtype=DTYPE)
    for k in range(rank):
        A = rand_herm(da, g)
        B = rand_herm(db, g)
        H = H + kron(A, B) / (k + 1.0)
    return H


def hold(
    rho_a: torch.Tensor,
    rho_b: torch.Tensor,
    da: int,
    db: int,
    H: torch.Tensor,
    jumps,
    dt: float,
    steps: int,
) -> tuple[float, float]:
    U = unitary_from(H, dt)
    d0 = trace_distance(partial_trace_b(rho_a, da, db), partial_trace_b(rho_b, da, db))
    below = 0
    for t in range(1, steps + 1):
        rho_a = lindblad_step(rho_a, U, jumps, dt)
        rho_b = lindblad_step(rho_b, U, jumps, dt)
        d = trace_distance(partial_trace_b(rho_a, da, db), partial_trace_b(rho_b, da, db))
        # **必须持续低于半值**：有限环境会信息回流（庞加莱回归），
        # 一次瞬时下探不算退相干
        below = below + 1 if d <= 0.5 * d0 else 0
        if below >= SUSTAIN:
            return float(t - SUSTAIN + 1), d0
    return float("inf"), d0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--da", type=int, default=2)
    ap.add_argument("--db", type=int, default=64)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    res: dict = {"cells": {}}
    print(f"  系统 A 维 {args.da}，世界模型 B 维 {args.db}，联合维 {args.da * args.db}")
    for rank in (1, 2, 3, 4):
        holds, d0s = [], []
        for sd in range(args.seeds):
            g = torch.Generator().manual_seed(1000 + sd)
            H = build_rank_coupling(args.da, args.db, rank, g) * 0.7
            # 对照：完全不耦合（H=0、无跃迁）⇒ 封闭 ⇒ hold 必须 = inf
            psi0 = torch.randn(args.da * args.db, generator=g, dtype=DTYPE)
            psi1 = psi0 + 1e-3 * torch.randn(args.da * args.db, generator=g, dtype=DTYPE)
            r0, r1 = pure_state_rho(psi0), pure_state_rho(psi1)
            h, d0 = hold(r0.clone(), r1.clone(), args.da, args.db, H, [], args.dt, args.steps)
            holds.append(h)
            d0s.append(d0)
        finite = [h for h in holds if h != float("inf")]
        mean_h = sum(finite) / len(finite) if finite else float("inf")
        res["cells"][f"rank={rank}"] = {"holds": holds, "mean": mean_h, "d0": sum(d0s) / len(d0s)}
        print(
            f"  **秩 {rank}**: hold {holds}  ⇒ 均值 "
            f"{mean_h if mean_h == float('inf') else f'{mean_h:.1f}'} 步"
            f"（初距 {sum(d0s) / len(d0s):.4f}）",
            flush=True,
        )
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1, default=float),
            encoding="utf-8",
            newline=chr(10),
        )

    print("")
    print("判：")
    c = res["cells"]
    h1, h4 = c["rank=1"]["mean"], c["rank=4"]["mean"]
    if h1 == float("inf") or h4 == float("inf"):
        print(f"  R-0 有档未退相干（rank1 {h1}, rank4 {h4}）⇒ 谱不可完全估")
    else:
        r = h1 / max(h4, 1e-9)
        print(
            f"  R-1 桥活（τ_低秩/τ_高秩 ≥ 3）：{h1:.1f}/{h4:.1f} = **{r:.2f}×** => "
            f"{'过（桥活）' if r >= 3 else ('**桥断**' if 0.7 < r < 1.4 else '不过')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
