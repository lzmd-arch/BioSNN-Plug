"""她的"核"是几维的？——把平台问题从"算子"改写成"核"（2026-11-22）。

**为什么**：用户问"我们真的是有限维算子吗"。
答案：**状态是有限维（N=1024），但起作用的不是 N×N 矩阵，是特征映射 φ: 输入序列 → R^N
所诱导的核 K(x,x') = ⟨φ(x), φ(x')⟩**。这个核的理想版本是**无限维**的；
我们的 N 只是它的**秩上限**。

⇒ **平台 = 核退化**：如果不同输入都被映到几乎同一个状态，K 的秩就塌到 1，
D 自然 = 1.0。**这不是"维度低"，是"她分不开不同的世界"。**

本脚本量这个秩：取一份档案的机体（wrec / pre / w_in），喂 K 个**不同的输入族**，
求各族平均状态的 Gram 矩阵，算有效秩（参与比）。

用法：
    python scripts/kernel_rank.py --arc <档案路径> --families 8
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools, run_spont


def _eff_rank(gram: torch.Tensor) -> float:
    ev = torch.linalg.eigvalsh(gram).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arc", type=pathlib.Path, required=True)
    ap.add_argument("--families", type=int, default=8)
    ap.add_argument("--t", type=int, default=512)
    a = ap.parse_args()
    d = json.loads(a.arc.read_text(encoding="utf-8"))
    body = d.get("body") or {}
    if not body.get("archived"):
        print("这份档案没有机体（终档在崩溃后写的话就没有）")
        return 2
    dev = "cpu"
    net_seed = int(d.get("net_seed") or 0)
    k0, b0 = 4, 0.0
    base = build_pools(net_seed, dev, k0, b0)
    w_in = torch.tensor(body["w_in"], dtype=torch.float32).reshape(base[0].shape)
    pre = torch.tensor(body["pre"], dtype=torch.long).reshape(base[1].shape)
    wrec = torch.tensor(body["wrec"], dtype=torch.float32).reshape(base[2].shape)
    net = (w_in, pre, wrec, base[3])

    feats = []
    for fam in range(a.families):
        hist = make_family_hist(fam, 1000 + fam, a.t, 4, dev)
        rates, _snaps, _ = run_spont(
            net_seed, 0.5, 0, 1.0, 0.02, dev, k0, t_hist=a.t, t_spont=a.t,
            record_len=128, hist_in=hist, net=net,
        )
        feats.append(rates.mean(dim=0))  # (N,)
    r_feats = torch.stack(feats)  # (K, N)
    rn = r_feats / r_feats.norm(dim=1, keepdim=True).clamp(min=1e-24)
    gram = rn @ rn.T
    off = gram - torch.eye(len(feats)) * gram.diagonal()
    print(f"档案 {a.arc.name}")
    print(f"  输入族 {len(feats)} 个｜核的有效秩 = {_eff_rank(gram):.2f}")
    print(f"  族间平均相似度 = {float(off.sum()) / max(1, len(feats) * (len(feats) - 1)):.4f}")
    print("  判读：秩≈1 且相似度≈1 ⇒ **她分不开不同的世界**（核退化）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
