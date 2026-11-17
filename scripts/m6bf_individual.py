"""M6bf：**个体由什么决定？第三轴在经典实现里到底存不存在**

## 问题（缺口③：个体连续性）

目标里第三轴的定义是「不可克隆的个体史」。本项目的模型是**经典确定性模拟**。
所以必须先回答一个更基本的问题：

> **在这个实现里，一个个体是不是完全由「种子 + 历史」决定？**

如果是，那么：

- 备份/恢复**完备**（能逐位还原）；
- 但**不可克隆性不存在** —— 复制一个种子就是复制一个个体；
- 「第三轴」目前只是一个**命名**，不是一条物理性质。

## 四臂

| 臂 | 变什么 | 不变什么 | 若确定性成立 |
| :--- | :--- | :--- | :--- |
| **A 同种子重放** | 什么都不变 | 全部 | 行为串**逐位相同** |
| **B 同基因组、不同历史** | 历史 token | 种子 | 行为串分岔 |
| **C 不同基因组** | 种子 | 历史 | 行为串分岔 |
| **D 微扰** | 初值 +1e-6 | 种子、历史 | **若分岔 ⇒ 混沌 ⇒ 个体由精确初值决定** |

## 判据

- **I-0 仪器**：A 臂必须**逐位相同**（否则引擎带未播种随机，本实验无意义）；
- **I-1 个体可克隆** ★★：A 逐位相同 ⇒ **个体 = (种子, 历史)** ⇒ 备份完备、克隆可行；
- **I-2 个体由历史承载**：B 的分岔幅度显著（说明历史真的进入了个体）；
- **I-3 敏感性**：D 的分岔幅度。若 1e-6 的扰动就造成完全分岔，则个体由**精确初值**
  决定 —— 那在数字系统里就是一个**有限比特串**，因而**必然可克隆**。

**≥6 种子。**
"""

from __future__ import annotations

import argparse
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, _pathlib.Path(__file__).resolve().parents[1].as_posix())

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import N, build_pools, pool_rates, run_spont

K = 4

OUT = _pathlib.Path("sweep_results/m6bf_individual")
T_HIST, T_SPONT = 1024, 2048


@torch.no_grad()
def symbols(
    seed: int,
    dev: str,
    *,
    hist_seed: int = 21,
    v_add: float = 0.0,
    net=None,
    per_fam: int = 2,
) -> torch.Tensor:
    """跑一个个体，返回**行为串**（每步取池活动的 argmax）。"""
    net = net if net is not None else build_pools(seed, dev, K, 0.0, p_long=0.5)
    toks = make_family_hist(0, hist_seed, T_HIST, per_fam, dev)
    add = torch.full((toks.shape[0], N), v_add, device=dev) if v_add else None
    _, snaps, _ = run_spont(
        seed,
        0.5,
        0,
        0.7,
        0.02,
        dev,
        K,
        0.0,
        0.0,
        -1.0,
        hist_in=toks,
        t_spont=T_SPONT,
        net=net,
        v_add=add,
    )
    # snaps (B,N,T) → 每步的池率 (B,K,T) → argmax
    pr = pool_rates(snaps.permute(0, 2, 1).reshape(-1, N), net[3], K)
    return pr.argmax(1).reshape(snaps.shape[0], snaps.shape[2])[0]


def agree(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a == b).float().mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for sd in range(args.seeds):
        net = build_pools(sd, dev, K, 0.0, p_long=0.5)
        a1 = symbols(sd, dev, net=net)
        a2 = symbols(sd, dev, net=net)  # A：同种子重放
        b = symbols(sd, dev, hist_seed=999, net=net)  # B：不同历史
        c = symbols(sd, dev, net=build_pools(sd + 100, dev, K, 0.0, p_long=0.5))  # C：不同种子
        d = symbols(sd, dev, v_add=args.eps, net=net)  # D：1e-6 微扰
        row = {
            "seed": sd,
            "A_same_seed": agree(a1, a2),
            "B_other_history": agree(a1, b),
            "C_other_genome": agree(a1, c),
            "D_perturb": agree(a1, d),
        }
        rows.append(row)
        print(
            f"  seed {sd}: A 重放 {row['A_same_seed']:.4f}  B 换历史 {row['B_other_history']:.4f}"
            f"  C 换种子 {row['C_other_genome']:.4f}  D 微扰 {row['D_perturb']:.4f}",
            flush=True,
        )

    m = lambda k: sum(r[k] for r in rows) / len(rows)  # noqa: E731
    res = {"rows": rows, "mean": {k: m(k) for k in rows[0] if k != "seed"}}
    (args.out / "result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding="utf-8",
        newline=chr(10),
    )
    print("")
    print("判：")
    a, b, c, d = (
        res["mean"][k] for k in ("A_same_seed", "B_other_history", "C_other_genome", "D_perturb")
    )
    print(
        f"  I-0 仪器（同种子重放逐位相同）：{a:.4f} => {'过' if a == 1.0 else '**不过 ⇒ 引擎带未播种随机，作废**'}"
    )
    if a != 1.0:
        return 0
    print("  I-1 个体可克隆：A=1.0000 ⇒ **个体 = (种子, 历史)** ⇒ 备份完备、克隆可行")
    print(
        f"  I-2 个体由历史承载：换历史后一致率 {b:.4f} => {'显著分岔' if b < 0.9 else '几乎不变（历史没进去）'}"
    )
    print(f"  I-3 敏感性：换种子 {c:.4f}；**1e-6 微扰 {d:.4f}**")
    if d < 0.9:
        print("     ⇒ 微扰就分岔 ⇒ 个体由**精确初值**决定 = 一个有限比特串 ⇒ **必然可克隆**")
    print("")
    print("  **结论（本轮能下的）**：经典实现里第三轴不存在 —— 它是设计目标，不是当前性质。")
    print("  要让它存在，需要**不可播种、不可读出、不可复制**的物理随机源；软件模拟做不到。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
