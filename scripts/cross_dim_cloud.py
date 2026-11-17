"""概率云也许是**跨维度**的：联合多峰，而每个边缘单峰

用户 2026-11-18：
> 「还有，概率云也许是跨维度的。」

## 为什么逐维判会漏

一个高斯混合，**每一个坐标的边缘分布都可以是单峰的，而联合分布是多峰的**。
⇒ 逐个主方向算双峰系数（BC）**可能永远看不到它**。

## 这一版的判法

在状态空间里**直接聚类**，用 **silhouette** 做模型选择定 `k`（不是拍阈值）：

- **最优 `k ≥ 2` 且 silhouette > 0.3** ⇒ **联合多峰** ⇒ 云成立；
- 再看**簇间方差落在几个主方向上**：
  - 集中在 1–2 维 ⇒ **每维多值**（逐维可分）；
  - 散在很多维 ⇒ **跨维度多值**（正是你说的那种）。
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

OUT = ROOT / "sweep_results" / "cross_dim_cloud"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
FAMS, SEEDS, T, N_PC = 8, 12, 512, 10


@torch.no_grad()
def collect() -> torch.Tensor:
    net = build_pools(0, DEV, 4, 0.0, p_long=0.0)
    rows = []
    for fam in range(FAMS):
        for sd in range(SEEDS):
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
            rows.append(snaps.cpu().mean(0).mean(1))
    return torch.stack(rows)


def kmeans(
    x: torch.Tensor, k: int, iters: int = 40, restarts: int = 5
) -> tuple[torch.Tensor, float]:
    n = x.shape[0]
    best = (None, 1e18)
    for r in range(restarts):
        g = torch.Generator().manual_seed(17 + r)
        cent = x[torch.randperm(n, generator=g)[:k]].clone()
        for _ in range(iters):
            d = torch.cdist(x, cent)
            lab = d.argmin(1)
            for j in range(k):
                m = lab == j
                if bool(m.any()):
                    cent[j] = x[m].mean(0)
        inertia = float(torch.cdist(x, cent).gather(1, lab.unsqueeze(1)).pow(2).sum())
        if inertia < best[1]:
            best = (lab, inertia)
    return best[0], best[1]


def silhouette(x: torch.Tensor, lab: torch.Tensor) -> float:
    d = torch.cdist(x, x)
    ks = sorted(set(lab.tolist()))
    if len(ks) < 2:
        return 0.0
    s = []
    for i in range(x.shape[0]):
        same = lab == lab[i]
        same[i] = False
        if int(same.sum()) == 0:
            s.append(0.0)
            continue
        a = float(d[i][same].mean())
        b = min(float(d[i][lab == k].mean()) for k in ks if k != int(lab[i]))
        s.append((b - a) / max(a, b, 1e-12))
    return sum(s) / len(s)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    x = collect()
    x = x - x.mean(0, keepdim=True)
    u, sv, _vt = torch.linalg.svd(x, full_matrices=False)
    z = u[:, :N_PC] * sv[:N_PC]
    z = z / z.std(0, keepdim=True).clamp(min=1e-9)
    d_eff = float((sv.clamp(min=0).sum() ** 2) / max(float((sv.clamp(min=0) ** 2).sum()), 1e-24))

    rows = []
    best_k, best_s = 1, -1.0
    for k in range(2, 7):
        lab, inertia = kmeans(z, k)
        s = silhouette(z, lab)
        rows.append({"k": k, "silhouette": s, "inertia": inertia})
        if s > best_s:
            best_k, best_s = k, s

    # 簇间方差落在几个主方向上
    lab = kmeans(z, best_k)[0]
    cents = torch.stack([z[lab == j].mean(0) for j in sorted(set(lab.tolist()))])
    var = cents.var(0)
    share = var / var.sum().clamp(min=1e-12)
    n_dims = int((share > 0.10).sum())

    lines = ["# 概率云是跨维度的吗", ""]
    lines.append(f"{x.shape[0]} 个条件（{FAMS} 族 × {SEEDS} 种子），工作点 `fr=12, g_local=2.0`")
    lines.append("")
    lines.append(f"- **有效维数 `D`** = **{d_eff:.2f}**")
    lines.append("")
    lines.append("| k | silhouette |")
    lines.append("| ---: | ---: |")
    for r in rows:
        lines.append(f"| {r['k']} | {r['silhouette']:.3f} |")
    lines.append("")
    lines.append(f"- **最优 k = {best_k}，silhouette = {best_s:.3f}**")
    lines.append(f"- **簇间方差落在 {n_dims} 个主方向上**（>10% 各自）")
    lines.append("")
    if best_k >= 2 and best_s > 0.3:
        shape = "**跨维度多值**" if n_dims >= 3 else "**每维多值**"
        verdict = f"**联合多峰成立**（k={best_k}, s={best_s:.2f}）⇒ {shape}。"
    else:
        verdict = f"**联合也分不出多峰**（最优 k={best_k}, s={best_s:.2f}）⇒ 云不成立。"
    lines += [f"**判**：{verdict}", ""]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (OUT / "result.json").write_text(
        json.dumps(
            {"d_eff": d_eff, "rows": rows, "best_k": best_k, "best_s": best_s, "n_dims": n_dims},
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
