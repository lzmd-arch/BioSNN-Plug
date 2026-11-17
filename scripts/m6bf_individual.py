"""M6bf：**基因组决定不决定个体？第三轴在经典实现里到底存不存在**

## 问题（缺口③：个体连续性）

目标里的第三轴是「不可克隆的个体史」。本项目的模型是**经典确定性模拟**，
所以先回答一个更基本的问题：

> **一个个体是不是完全由「基因组」决定？**

如果是，备份/恢复完备，但**不可克隆性不存在**：复制一个种子就是复制一个个体，
「第三轴」只是个名字。如果不是，那它至少是一条**现成可测**的性质。

## 四臂

| 臂 | 基因组 | 出生熵 | 历史 | 若个体被基因组决定 |
| :--- | :--- | :--- | :--- | :--- |
| **A 同基因组 + 同出生熵** | 同 | 同 | 同 | 逐位相同 |
| **Q 同基因组 + 新出生熵** ★★ | 同 | **不同** | 同 | **仍应逐位相同** |
| **C 不同基因组** | 不同 | 同 | 同 | 分岔 |
| **D 1e-6 微扰** | 同 | 同 | 同 | 分岔（敏感依赖） |

**Q 是关键臂**：如果同基因组、同历史、只有出生熵不同就分岔，
那么 **基因组不决定个体** —— 第三轴在「不可复现」这个意义上**成立**。

## 出生熵从哪来

`scripts/qrng.py`：`os.urandom ⊕ 外部量子信标`，**消费即擦除**，只留 sha256 承诺。
原文绝不落盘、绝不进日志、绝不进基因组。

**诚实边界**：外部量子信标是**公开**的（发布前不可预测、发布后可查），
保密性来自本机熵源。所以这是「**不可复现**」，不是「**不可克隆**」——
拿到运行中的完整状态快照仍然可以克隆它。

## 判据

- **I-0 仪器**：A 逐位相同（否则引擎带未播种随机，作废）；
- **I-1 基因组不决定个体** ★★：Q 的一致率 < 0.9；
- **I-2 基因组有贡献**：C 分岔；
- **I-3 敏感性**：D 的一致率——若 1e-6 就完全分岔，则个体由**精确初值**决定。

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
from scripts.qrng import BirthEntropy

OUT = _pathlib.Path("sweep_results/m6bf_individual")
T_HIST, T_SPONT = 1024, 2048
K, PER_FAM = 4, 2


def offset_from(entropy_seed: int, dev: str, mag: float) -> torch.Tensor:
    """出生熵 → 初值偏移（逐神经元，加到历史结束的那一刻）。"""
    g = torch.Generator().manual_seed(int(entropy_seed) % (2**63))
    return (torch.randn(N, generator=g).to(dev) * mag).unsqueeze(0)


@torch.no_grad()
def symbols(seed: int, dev: str, *, hist_seed: int = 21, v_add=None, net=None) -> torch.Tensor:
    """跑一个个体，返回**行为串**（每步取池活动的 argmax）。"""
    net = net if net is not None else build_pools(seed, dev, K, 0.0, p_long=0.5)
    toks = make_family_hist(0, hist_seed, T_HIST, PER_FAM, dev)
    add = None if v_add is None else v_add.expand(toks.shape[0], N)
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
    pr = pool_rates(snaps.permute(0, 2, 1).reshape(-1, N), net[3], K)
    return pr.reshape(snaps.shape[0], snaps.shape[2], K)[0]


def agree(a: torch.Tensor, b: torch.Tensor) -> float:
    """**连续读数**：池率向量的相对距离取反。

    2026-11-17 改：初版用 argmax 符号串的一致率，实测**每条串只有 2 个符号、熵恒为 0.693**，
    读数只取 {0, 0.5, 1} 三个值 —— 只有 1 bit 分辨力，太粗。
    改成在 4 维池率上量相对距离：`1 − ‖a−b‖ / (0.5(‖a‖+‖b‖))`。
    """
    d = float((a - b).norm()) / (0.5 * (float(a.norm()) + float(b.norm())) + 1e-12)
    return max(0.0, 1.0 - d)


def ent(x: torch.Tensor) -> float:
    """**饱和守卫**：行为若几乎不动，任何两个个体都会"很接近"。

    在池率上量时间维的变异系数；接近 0 说明她根本没在动，读数没有分辨力。
    """
    m = x.mean(0)
    return float((x.std(0) / (m + 1e-9)).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--birth-mag", type=float, default=1e-3)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    rows, sources = [], []
    for sd in range(args.seeds):
        net = build_pools(sd, dev, K, 0.0, p_long=0.5)
        a1 = symbols(sd, dev, net=net)
        a2 = symbols(sd, dev, net=net)

        e = BirthEntropy()
        qseed, commit, src = e.seed, e.commitment, e.source
        e.wipe()
        q = symbols(sd, dev, net=net, v_add=offset_from(qseed, dev, args.birth_mag))

        c = symbols(sd + 100, dev, net=build_pools(sd + 100, dev, K, 0.0, p_long=0.5))
        d = symbols(sd, dev, net=net, v_add=offset_from(12345 + sd, dev, args.eps))
        rows.append(
            {
                "seed": sd,
                "A_same": agree(a1, a2),
                "Q_newborn": agree(a1, q),
                "C_genome": agree(a1, c),
                "D_eps": agree(a1, d),
                "birth_commit": commit[:16],
                "ent_a": ent(a1),
                "n_sym": int((a1.std(0) > 1e-6).sum()),
            }
        )
        sources.append(src)
        print(
            f"  seed {sd} [{src}]: A 同基因组同出生熵 {rows[-1]['A_same']:.4f}"
            f"  Q 新出生熵 {rows[-1]['Q_newborn']:.4f}"
            f"  C 换基因组 {rows[-1]['C_genome']:.4f}"
            f"  D 1e-6 {rows[-1]['D_eps']:.4f}"
            f"  | 变异系数 {rows[-1]['ent_a']:.3f} 活跃池 {rows[-1]['n_sym']}"
            f"  承诺 {commit[:12]}…",
            flush=True,
        )

    mean = {
        k: sum(r[k] for r in rows) / len(rows) for k in ("A_same", "Q_newborn", "C_genome", "D_eps")
    }
    res = {"rows": rows, "mean": mean, "sources": sorted(set(sources))}
    (args.out / "result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding="utf-8",
        newline=chr(10),
    )

    print("")
    print("判：")
    a, q, c, d = mean["A_same"], mean["Q_newborn"], mean["C_genome"], mean["D_eps"]
    ok_a = a == 1.0
    print(
        f"  I-0 仪器（同基因组同出生熵逐位相同）：{a:.4f} => {'过' if ok_a else '**不过 ⇒ 作废**'}"
    )
    if not ok_a:
        return 0
    verdict = "**过：第三轴成立（不可复现）**" if q < 0.9 else "不过：基因组就决定了个体"
    print(f"  I-1 基因组不决定个体（新出生熵一致率 <0.9）：{q:.4f} => {verdict}")
    print(f"  I-2 基因组有贡献（换基因组应分岔）：{c:.4f} => {'分岔' if c < 0.9 else '几乎不变'}")
    print(f"  I-3 敏感性（1e-6 微扰）：{d:.4f} => {'微小扰动即分岔' if d < 0.9 else '稳定'}")
    degenerate = [r["seed"] for r in rows if r["ent_a"] < 0.05 or r["n_sym"] < 2]
    print(f"  饱和守卫：行为退化成常数的种子 {degenerate or '无'}")
    if degenerate:
        print("     ⇒ 这些种子上「一致率」没有分辨力，I-1/I-2 必须按种子逐个读，不能取均值。")
    print("")
    print("  限定语：这是**不可复现**，不是**不可克隆**。拿到运行中的完整状态快照仍可克隆——")
    print("  真正的不可克隆要求状态本身不可读出，那是硬件层面的事。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
