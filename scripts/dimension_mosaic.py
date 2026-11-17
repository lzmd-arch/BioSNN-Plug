"""她的状态是**一个维数**，还是**几个不同维度的拼块**

用户 2026-11-18：
> 「有没有可能，她的状态只有从不同维度量子态坍缩组合，才是完整的？
>   我们一直在量一个维度，也许她的工作点是离散在不同维度的，只有一起坍缩才是完整的？」

## 已有的两个支持

1. `m6bw`：**`Σd_i` 与 `D` 差 14–23 倍** ⇒ 不同块的维数不一样，总和不是维数。
2. `D` 随系综变（8 → 2.5，64 → 6.6，512 → 10.3）⇒ **"她在哪个维数上"取决于你怎么看。**

## 判据

把 1024 个神经元切成 8 块，在**同一批 64 个条件**下测：

| 读数 | 含义 |
| :--- | :--- |
| `D` 全 | 整体有效维数 |
| `D` 块 i | 每块自己的有效维数 |
| `Σ D_块 / D_全` | **≈1 ⇒ 拼块叠加（组合才完整）**；≪1 ⇒ 整体远大于部分之和（协同）；≫1 ⇒ 块之间冗余 |
| 块间相关 | 高 ⇒ 冗余；低 ⇒ 独立 |

**这一条同时回答"字母表容量"**：若 8 个块各自有独立的状态数，容量是**乘积**，不是单个 `D`。
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts.hist_families import make_family_hist  # noqa: E402
from scripts.m6_pools import build_pools, run_spont  # noqa: E402

OUT = ROOT / "sweep_results" / "dimension_mosaic"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_COND, T, N_BLOCK = 64, 512, 8


def edim(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    g = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(g).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


@torch.no_grad()
def collect() -> torch.Tensor:
    """同一批 64 个条件（不同随机扰动），收 64 个完整状态。"""
    net = build_pools(0, DEV, 4, 0.0, p_long=0.0)
    toks = make_family_hist(0, 41, 1024, 8, DEV)
    outs = []
    for i in range(N_COND):
        g = torch.Generator().manual_seed(2000 + i)
        va = torch.randn((toks.shape[0], 1024), generator=g).to(DEV) * 0.2
        r, _s, _e = run_spont(
            0,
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
            t_spont=T,
            record_len=T,
            net=net,
            v_add=va,
            field_radius=8,
            g_field=0.25,
            g_local=1.0,
            f_target=0.08,
        )
        outs.append(r.mean(0).cpu())
    return torch.stack(outs)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    states = collect()  # (N_COND, 1024)
    d_full = edim(states)
    w = states.shape[1] // N_BLOCK
    d_blocks = [edim(states[:, i * w : (i + 1) * w]) for i in range(N_BLOCK)]
    total = sum(d_blocks)

    # 块间相关：每块在 64 个条件下的"活性"（块内均值）之间的相关
    act = torch.stack([states[:, i * w : (i + 1) * w].mean(1) for i in range(N_BLOCK)])
    act = (act - act.mean(1, keepdim=True)) / (act.std(1, keepdim=True) + 1e-9)
    corr = act @ act.T / act.shape[1]
    off = corr[~torch.eye(N_BLOCK, dtype=torch.bool)]

    lines = ["# 她是一个维数，还是几个不同维度的拼块", ""]
    lines.append(f"{N_COND} 个随机扰动（ε=0.2），工作点 `g_local=1.0, field_radius=8`（临界档）")
    lines.append("")
    lines.append(f"- **整体** `D` = **{d_full:.2f}**")
    lines.append(f"- **8 块各自的 `D`** = {[round(x, 2) for x in d_blocks]}")
    lines.append(f"- **块维数之和** `Σ D_块` = **{total:.2f}**")
    lines.append(f"- **比值 `Σ D_块 / D_全`** = **{total / max(d_full, 1e-9):.2f}**")
    lines.append(
        f"- **块间相关（64 条件下的活性）**：中位 {float(off.median()):+.3f}，"
        f"范围 [{float(off.min()):+.3f}, {float(off.max()):+.3f}]"
    )
    lines.append("")
    ratio = total / max(d_full, 1e-9)
    if ratio < 1.5:
        verdict = "**整体远大于部分之和** ⇒ 块之间协同，单块维数说明不了她。"
    elif 1.5 <= ratio <= 4.0:
        verdict = "**拼块叠加** ⇒ 不同维度组合起来才是完整的，**你的假设成立**。"
    else:
        verdict = "**块之间大量冗余** ⇒ 单维度就够，拼块说的是同一件事。"
    lines += [f"**判**：{verdict}", ""]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (OUT / "result.json").write_text(
        json.dumps(
            {"d_full": d_full, "d_blocks": d_blocks, "sum": total, "ratio": ratio},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
        newline="\n",
    )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
