"""R-1：**她的脉冲里到底有没有那套结构**

用户 2026-11-18：
> 「让她工作在高维……哪怕网络只输出电位的二进制我们都可读。」
> 「用脉冲训练一个线性解码器，线性且不说对不对，我们本就有树读出。」

⇒ 不用线性。用**仓库里已有的 `TreeReadout`**（Huffman 树 + 每节点局部更新），
并遵守本仓的规矩：**两种差异很大的读出**同时报（无参数原型 + 会学的树）。

## 判据

| # | |
| :-- | :--- |
| **R-1a** | 树读出的留出准确率 **> 2× 机会（1/8）** |
| **R-1b** | 无参数原型也高于机会 |
| **R-1c** | 两种读出的结论**一致**；不一致 ⇒ 读数不可信（本仓已有先例） |

**按纪元切分**（前 3/4 训练、后 1/4 测试），不是按样本随机切——同纪元 8 条历史是相关的。
"""

from __future__ import annotations

import pathlib as _pathlib
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts.hist_families import make_family_hist  # noqa: E402
from scripts.m6_pools import build_pools, run_spont  # noqa: E402

OUT = ROOT / "sweep_results" / "r1_spike_decoding"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
K = 8


@torch.no_grad()
def collect(epochs: int = 48) -> tuple[torch.Tensor, torch.Tensor]:
    """跑一个个体，收她每个族的脉冲；**特征就是脉冲计数**（不加工、不降维）。"""
    net = build_pools(7, DEV, 4, 0.0, p_long=0.0)
    feats, labels = [], []
    for ep in range(epochs):
        fam = ep % K
        toks = make_family_hist(fam, 7 * 809 + fam * 43 + ep * 7919, 1024, 8, DEV)
        _r, snaps, _e = run_spont(
            ep,
            0.5,
            0,
            0.7,
            0.02,
            DEV,
            4,
            0.0,
            0.0,
            -1.0,
            hist_in=toks,
            t_spont=1024,
            record_len=256,
            net=net,
            field_radius=12,
            g_field=0.25,
            g_local=2.0,
            f_target=0.08,
        )
        # (8, N, 256) → 每条历史的脉冲计数 (8, N)
        feats.append(snaps.float().mean(dim=2).cpu())
        labels.append(torch.full((snaps.shape[0],), fam))
    return torch.cat(feats), torch.cat(labels)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    x_all, y_all = collect()
    n_ep = x_all.shape[0] // K
    mu, sd = x_all[: int(n_ep * 0.75) * K].mean(0), x_all[: int(n_ep * 0.75) * K].std(0) + 1e-6
    x_n = (x_all - mu) / sd
    split = int(n_ep * 0.75) * K
    x_tr, y_tr, x_te, y_te = x_n[:split], y_all[:split], x_n[split:], y_all[split:]

    # ---- 读出 A：无参数原型（每类均值，最近质心）----
    cent = torch.stack([x_tr[y_tr == c].mean(0) for c in range(K)])
    acc_a = float((torch.cdist(x_te, cent).argmin(1) == y_te).float().mean())

    # ---- 读出 B：仓库里的树读出 ----
    from research.sel.lm.hierarchical import TreeReadout, build_huffman_paths

    counts = torch.bincount(y_tr, minlength=K).float()
    paths = build_huffman_paths(counts)
    tr = TreeReadout(paths, x_tr.shape[1], lr_out=0.5)
    for _ in range(30):
        for i in range(0, x_tr.shape[0], 32):
            tr.step(x_tr[i : i + 32], y_tr[i : i + 32])
    nll = torch.stack([tr.nll(x_te, torch.full_like(y_te, c)) for c in range(K)], dim=1)
    acc_b = float((nll.argmin(1) == y_te).float().mean())

    chance = 1.0 / K
    lines = [
        "# R-1：她的脉冲里有没有那套结构",
        "",
        f"- 样本：{x_all.shape[0]}（{n_ep} 纪元 × {K} 族），特征 = 每个神经元的脉冲计数（{x_all.shape[1]} 维）",
        f"- 切分：按纪元，前 75% 训练、后 25% 测试（测试 {x_te.shape[0]} 个样本）",
        f"- 机会水平：{chance:.3f}",
        "",
        f"- **读出 A（无参数原型）**：{acc_a:.3f}  ⇒ {'过' if acc_a > 2 * chance else '**不过**'}",
        f"- **读出 B（树读出）**：{acc_b:.3f}  ⇒ {'过' if acc_b > 2 * chance else '**不过**'}",
        "",
        f"**R-1c 一致性**：{'一致' if (acc_a > 2 * chance) == (acc_b > 2 * chance) else '**不一致 ⇒ 读数不可信**'}",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
