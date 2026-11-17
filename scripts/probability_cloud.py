"""高维展开 + 每维多值：**容量是乘积，不是维数**

用户 2026-11-18：
> 「两者可以结合，这可能也揭示了：在高维展开下，她每个维度不止一个，可能是概率云的。」

## 这一条把容量问题变成可测的

若每个主方向上的分布是**多峰**，那"这一维有几个值"就是峰数，
**容量 ≈ Π 峰数**。`D=6.6` × 每维 2 峰 ⇒ ~100 个状态，够一套语言。
单峰 ⇒ 每维一个值 ⇒ 容量 = 1，她仍是一个点，只是高维的点。

## 判据

在高维工作点（`fr=12, g_local=2.0`，已验证 `D≈6.6`）上：

1. 收大量状态（历史 × 时刻）；
2. PCA，取前 `K` 个主方向；
3. 每个方向的分布按"显著间隙"数峰（间隙 > `3×` 典型间隙算一个分界）；
4. 报每维峰数与**乘积**。

| 结果 | 判 |
| :--- | :--- |
| 前几维**多峰** | **概率云成立**，容量是乘积 |
| 全部**单峰** | 每维一个值，容量 = 1 |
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

OUT = ROOT / "sweep_results" / "probability_cloud"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
FAMS, T, K_PC = 8, 512, 8


def bimodality(v: torch.Tensor) -> float:
    """**双峰系数** `BC = (偏度² + 1) / (峰度 + 3)`。`BC > 0.555` ⇒ 多峰。

    换掉了原来"按显著间隙数峰"的做法：连续分布 + 大量样本会让中位间隙趋近 0，
    那个判据会把**任何连续分布**切成几百"峰"。**不带任意阈值**是这里唯一安全的做法。
    """
    x = v.float()
    m = x.mean()
    sd = x.std()
    if float(sd) < 1e-12:
        return 0.0
    z = (x - m) / sd
    skew = float((z**3).mean())
    kurt = float((z**4).mean())  # 未减 3 的峰度
    return (skew**2 + 1.0) / (kurt + 3.0)


@torch.no_grad()
def collect() -> torch.Tensor:
    """**每个条件一个状态**（跨条件口径，与 `m6bz` 的 `D=6.6` 可比）。"""
    net = build_pools(0, DEV, 4, 0.0, p_long=0.0)
    rows = []
    for fam in range(FAMS):
        for sd in range(8):
            toks = make_family_hist(fam, 700 + fam * 31 + sd, 1024, 8, DEV)
            _r, snaps, _e = run_spont(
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
                field_radius=12,
                g_field=0.25,
                g_local=2.0,
                f_target=0.08,
            )
            rows.append(snaps.cpu().mean(0).mean(1))  # 条件内先平均 → 一个状态
    return torch.cat(rows, dim=0).reshape(FAMS * 8, -1) if False else torch.stack(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    x = collect()
    x = x - x.mean(0, keepdim=True)
    u, sv, _vt = torch.linalg.svd(x, full_matrices=False)
    pcs = (u[:, :K_PC] * sv[:K_PC]).T  # (K_PC, 样本)
    d_eff = float((sv.clamp(min=0).sum() ** 2) / max(float((sv.clamp(min=0) ** 2).sum()), 1e-24))

    bcs = [bimodality(pcs[i]) for i in range(K_PC)]
    counts = [2 if b > 0.555 else 1 for b in bcs]
    cap = 1
    for c in counts:
        cap *= c
    lines = ["# 高维展开 + 每维多值：容量是乘积吗", ""]
    lines.append(
        f"{x.shape[0]} 个状态样本（8 族 × 4 种子 × 时间切片），工作点 `fr=12, g_local=2.0`"
    )
    lines.append("")
    lines.append(f"- **有效维数 `D`** = **{d_eff:.2f}**")
    lines.append(f"- **前 {K_PC} 个主方向的 BC** = {[round(b, 3) for b in bcs]}")
    lines.append(f"- **按 BC>0.555 判的多峰位形** = {counts}")
    lines.append(f"- **容量乘积** = **{cap}**")
    lines.append("")
    multi = sum(1 for c in counts if c > 1)
    if multi >= 3:
        verdict = f"**概率云成立**：{multi}/{K_PC} 个主方向多峰，容量 ≈ {cap}。"
    elif multi == 0:
        verdict = "**全部单峰** ⇒ 每维一个值，容量 = 1；她是一个高维的点，不是云。"
    else:
        verdict = f"**只有 {multi} 维多峰**，容量 ≈ {cap}，不足以撑语言。"
    lines += [f"**判**：{verdict}", ""]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (OUT / "result.json").write_text(
        json.dumps({"d_eff": d_eff, "peaks": counts, "cap": cap}, ensure_ascii=False, indent=1),
        encoding="utf-8",
        newline="\n",
    )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
