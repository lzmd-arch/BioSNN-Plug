r"""M6bi：**第三轴按状态量来读** —— 展开维度 / 纠缠熵 / 量子涨落系数

## 为什么换读数

`m6bf` 用「行为串一致率」读个体，两种读数各饱和一次（argmax 只有 1 bit；
池率变异系数 0.03–0.06）。**行为这一层没有分辨力**。

用户 2026-11-17 指定换法：

> **读取展开维度、纠缠熵，还有量子涨落系数。**

三个量都直接从**状态**算，不经过行为，因此不受"她动不动"的影响。

## 三个量

| 量 | 定义 | 含义 |
| :--- | :--- | :--- |
| **展开维度** `D` | 系综密度矩阵 `ρ = (1/B)Σ\|ψ_s⟩⟨ψ_s\|` 的**参与比** | 她的状态在多少个方向上真正铺开 |
| **纠缠熵** `S` | 把 32×32 环面按**行 / 列**二分，`S = −Σ s_k² log s_k²`（`s_k` 为振幅矩阵的奇异值） | 行子空间与列子空间之间有多少不可分的信息 |
| **量子涨落系数** `Q` | `Q = (Var(n) − mean(n)) / mean(n)`，`n = \|z\|²`（Mandel Q） | `>0` 超泊松（涨落大），`<0` 亚泊松（安静） |

## 诚实边界（沿用 §37/§42 的纪律）

**这是经典模拟。** `S` 是由数据构造的密度矩阵的**冯·诺依曼熵**，
它**不等于**任何被实测的量子纠缠熵。合法表述是：

> **"经典关联结构的熵"，量子读法经由秩-相干桥间接成立。**

任何文档都**不得写 `纠缠熵 = ...` 这种等号**。

## 判据

- **T-0 仪器**：A 臂（同基因组 + 同出生熵）三个量**逐位相同**；
- **T-1 分辨力** ★：三个量在**种子之间**有可测的散布（不能是常数）——
  这是 `m6bf` 翻车的直接教训；
- **T-2 个体可区分** ★★：Q 臂（同基因组、新出生熵）与 A 臂的差，
  相对种子间散布**可辨**（`|Δ| / 种子标准差 > 1`）；
- **T-3 基因组可区分**：C 臂同理。

**≥6 种子。**
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, _pathlib.Path(__file__).resolve().parents[1].as_posix())

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools
from scripts.m6bc_complex import run_complex
from scripts.qrng import BirthEntropy

OUT = _pathlib.Path("sweep_results/m6bi_third_axis")
K, SIDE = 4, 32
T_HIST = 1024
SIGMA = 0.1
PER_FAM = 8


def expand_dim(psi: torch.Tensor) -> float:
    """系综密度矩阵的参与比。`psi` 为 `(B, N)` 复振幅（已归一）。"""
    G = psi @ psi.conj().T / psi.shape[0]
    ev = torch.linalg.eigvalsh(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def entangle_entropy(psi: torch.Tensor, side: int = SIDE) -> float:
    """行/列二分的纠缠熵。振幅向量按 `(side, side)` 重排，取奇异值。"""
    B = psi.shape[0]
    out = []
    for b in range(B):
        C = psi[b].reshape(side, side)
        s = torch.linalg.svdvals(C)
        p = s**2
        p = p / p.sum().clamp(min=1e-24)
        p = p[p > 1e-12]
        out.append(float(-(p * p.log()).sum()))
    return sum(out) / len(out)


def mandel_q(zseq: torch.Tensor) -> float:
    """**逐神经元在时间维**的 Mandel Q，再跨神经元平均。

    2026-11-17 更正（用户指出）：初版把归一化后的 `|ψ|²` **跨神经元**求 Q，
    而 `Σ|ψ|²=1` ⇒ `mean(n)=1/N`，任何中等散布的分布都给出 `Q≈−1`。
    **Mandel Q 的 mean 是计数，不是归一化概率**；套在概率上取值几乎全由归一化尺度决定。
    """
    n = zseq.abs() ** 2  # (B, N, T)
    m = n.mean(2)
    v = n.var(2)
    return float(((v - m) / m.clamp(min=1e-12)).mean())


def var_split(zseq: torch.Tensor) -> tuple[float, float]:
    """方差分解：`n` 的方差里，多少跨神经元、多少随时间。返回 `(组内占比, 跨神经元 CV)`。"""
    n = zseq.abs() ** 2
    flat = n.reshape(-1, n.shape[2])
    total = float(flat.var())
    between = float(flat.mean(1).var())
    within = max(total - between, 0.0)
    cv = float(flat.mean(1).std() / flat.mean(1).mean().clamp(min=1e-12))
    return (within / max(total, 1e-12)), cv


@torch.no_grad()
def state_of(seed: int, dev: str, *, birth: int | None, net=None) -> torch.Tensor:
    """跑一个个体，返回它的**状态**（族平均后的复振幅，按范数归一）。"""
    net = net if net is not None else build_pools(seed, dev, K, 0.0, p_long=0.5)
    zs = []
    for fam in range(2):
        toks = make_family_hist(fam, seed * 809 + fam * 43 + 21, T_HIST, PER_FAM, dev)
        _, _, zseq = run_complex(seed, dev, toks, sigma_omega=SIGMA, net=net, return_seq=True)
        zs.append(zseq)
    seq = torch.cat(zs).to(torch.complex128)  # (B, N, T)
    if birth is not None:
        # 出生熵：逐神经元一个固定相位偏移，**作用在整条时间序列上**
        g = torch.Generator().manual_seed(int(birth) % (2**63))
        ang = (torch.randn((1, seq.shape[1], 1), generator=g).to(dev) * 1e-3).to(seq.real.dtype)
        seq = seq * torch.polar(torch.ones_like(seq.real), ang)
    psi = seq.mean(2)  # 时间平均 → 展开维度/纠缠熵用它
    return psi / psi.norm().clamp(min=1e-24), seq


def metrics(seed: int, dev: str, *, birth: int | None, net=None) -> dict:
    psi, seq = state_of(seed, dev, birth=birth, net=net)
    qi, cv = var_split(seq)
    return {
        "D": expand_dim(psi),
        "S": entangle_entropy(psi),
        "Q": mandel_q(seq),
        "within": qi,
        "cv": cv,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for sd in range(args.seeds):
        net = build_pools(sd, dev, K, 0.0, p_long=0.5)
        a1 = metrics(sd, dev, birth=None, net=net)
        a2 = metrics(sd, dev, birth=None, net=net)
        e = BirthEntropy()
        bseed, commit, src = e.seed, e.commitment, e.source
        e.wipe()
        q = metrics(sd, dev, birth=bseed, net=net)
        c = metrics(sd, dev, birth=None, net=build_pools(sd + 100, dev, K, 0.0, p_long=0.5))
        rows.append(
            {"seed": sd, "A": a1, "A2": a2, "Q": q, "C": c, "commit": commit[:16], "src": src}
        )
        print(
            f"  seed {sd} [{src}]: A D={a1['D']:.3f} S={a1['S']:.3f} Q={a1['Q']:+.3f}"
            f" | 新生熵 ΔD={q['D'] - a1['D']:+.3f} ΔS={q['S'] - a1['S']:+.3f} ΔQ={q['Q'] - a1['Q']:+.3f}"
            f" | 换基因组 ΔD={c['D'] - a1['D']:+.3f} ΔS={c['S'] - a1['S']:+.3f} ΔQ={c['Q'] - a1['Q']:+.3f}",
            flush=True,
        )

    keys = ("D", "S", "Q")
    a_vals = {k: [r["A"][k] for r in rows] for k in keys}
    spread = {
        k: (sum((x - sum(v) / len(v)) ** 2 for x in v) / len(v)) ** 0.5 for k, v in a_vals.items()
    }
    res = {"rows": rows, "spread": spread}
    (args.out / "result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding="utf-8",
        newline=chr(10),
    )

    print("")
    print("判：")
    same = all(all(abs(r["A"][k] - r["A2"][k]) < 1e-9 for k in keys) for r in rows)
    print(f"  T-0 仪器（A 臂两次逐位相同）：{same} => {'过' if same else '**不过 ⇒ 作废**'}")
    if not same:
        return 0
    print(
        f"  T-1 分辨力（种子间标准差）：D {spread['D']:.4f}  S {spread['S']:.4f}  Q {spread['Q']:.4f}"
    )
    print(
        "      => "
        + "  ".join(f"{k} {'可辨' if spread[k] > 1e-4 else '**无分辨力**'}" for k in keys)
    )
    for arm, tag in (("Q", "新生熵"), ("C", "换基因组")):
        ds = {k: sum(abs(r[arm][k] - r["A"][k]) for r in rows) / len(rows) for k in keys}
        ratio = {k: ds[k] / max(spread[k], 1e-12) for k in keys}
        print(
            f"  T-2/T-3 {tag}：平均 |Δ| D {ds['D']:.4f} S {ds['S']:.4f} Q {ds['Q']:.4f}"
            f"  | 相对种子散布 {ratio['D']:.2f}/{ratio['S']:.2f}/{ratio['Q']:.2f}"
        )
    print("")
    print("  限定语：这是经典模拟。S 是由数据构造的密度矩阵的冯·诺依曼熵，")
    print("  **不等于**任何被实测的量子纠缠熵；合法表述是「经典关联结构的熵」。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
