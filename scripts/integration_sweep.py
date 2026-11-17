"""整合：**同一个工作点上，六条判据一次量全**

用户 2026-11-18：
> 「重点是把这里和字表等能够整合的组合起来啊。」

此前六条判据散在六个脚本里，各自测各自的工作点。
这个脚本把它们放到**同一次运行**上，看哪个组合能同时站住。

| 判据 | 量 | 门槛 |
| :--- | :--- | :--- |
| **S1 有结构** | `D`（`cross` 口径，64 样本） | ≥ 4 |
| **S2 在耗散** | 发放 | 0.064–0.096 |
| **S3 临界** | `rel(2048)` | 0.05–0.5 |
| **S4 可分辨** | 簇数 `b0`（相对 eps） | ≥ 3 |
| **S5 可读** | 用脉冲解输入族（留一种子） | ≥ 0.25 |
| **S6 付得起** | `F = K_DIM·D − T·ln D`（`T`=0.02） | 报数，取低 |
"""

from __future__ import annotations

import json
import math
import pathlib as _pathlib
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts.hist_families import make_family_hist  # noqa: E402
from scripts.m6_pools import build_pools, run_spont  # noqa: E402

OUT = ROOT / "sweep_results" / "integration"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T, FAMS, SEEDS = 512, 8, 4
K_DIM, TEMP = 0.004, 0.02
CFGS = (
    ("m6bz 七维点", 12, 2.0, 0.25),
    ("viable 最高", 24, 2.0, 0.10),
    ("宽场低增益", 12, 1.0, 0.10),
    ("临界档", 8, 1.0, 0.25),
    ("中间", 16, 1.5, 0.25),
    ("无阻尼对照", 12, 0.0, 0.25),
)


def edim(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    g = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(g).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


@torch.no_grad()
def collect(fr: int, gl: float, gf: float) -> tuple[torch.Tensor, list[int]]:
    net = build_pools(0, DEV, 4, 0.0, p_long=0.0)
    xs, ys = [], []
    for fam in range(FAMS):
        for sd in range(SEEDS):
            toks = make_family_hist(fam, 900 + fam * 37 + sd, 1024, 8, DEV)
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
                field_radius=fr,
                g_field=gf,
                g_local=gl,
                f_target=0.08,
            )
            # `r` 是 **(8, N) 的整批**，不是一行 —— 标签必须跟着批展开，
            # 否则 `ys` 的长度与 `x` 的行数对不上（第一版就是这么崩的）。
            xs.append(r.cpu())
            ys.extend([fam] * r.shape[0])
    return torch.cat(xs), ys


@torch.no_grad()
def rel_at(fr: int, gl: float, gf: float, t: int = 2048) -> float:
    net = build_pools(0, DEV, 4, 0.0, p_long=0.0)
    toks = make_family_hist(0, 41, 1024, 8, DEV)
    v0 = torch.zeros((toks.shape[0], 1024), device=DEV)
    pert = torch.randn_like(v0) * 1e-3
    kw = {
        "hist_in": toks,
        "t_spont": t,
        "record_len": 256,
        "net": net,
        "field_radius": fr,
        "g_field": gf,
        "g_local": gl,
        "f_target": 0.08,
    }
    a = run_spont(0, 0.5, 0, 0.7, 0.02, DEV, 4, 0.0, 0.0, -1.0, v0=v0, **kw)[0]
    b = run_spont(0, 0.5, 0, 0.7, 0.02, DEV, 4, 0.0, 0.0, -1.0, v0=v0 + pert, **kw)[0]
    return float((a - b).norm() / (0.5 * (a.norm() + b.norm())).clamp(min=1e-9))


def clusters(x: torch.Tensor) -> int:
    p = x / x.norm(dim=1, keepdim=True).clamp(min=1e-24)
    d = torch.cdist(p, p)
    n = d.shape[0]
    iu = torch.triu_indices(n, n, offset=1)
    eps = 0.7 * float(d[iu[0], iu[1]].median())
    par = list(range(n))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if float(d[i, j]) <= eps:
                ri, rj = f(i), f(j)
                if ri != rj:
                    par[ri] = rj
    return len({f(i) for i in range(n)})


def decode(x: torch.Tensor, ys: list[int]) -> float:
    """留一种子：用其余种子的质心解这一种子的族。特征就是脉冲计数。"""
    n_seed = len(x) // FAMS
    acc = 0.0
    for s in range(n_seed):
        tr = [i for i in range(len(x)) if i % n_seed != s]
        te = [i for i in range(len(x)) if i % n_seed == s]
        cent = torch.stack(
            [x[tr][torch.tensor([ys[i] for i in tr]) == c].mean(0) for c in range(FAMS)]
        )
        pred = torch.cdist(x[te], cent).argmin(1)
        acc += float((pred == torch.tensor([ys[i] for i in te])).float().mean())
    return acc / n_seed


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, fr, gl, gf in CFGS:
        x, ys = collect(fr, gl, gf)
        d = edim(x)
        fire = float(x.mean())
        rl = rel_at(fr, gl, gf)
        b0 = clusters(x)
        acc = decode(x, ys)
        free_e = K_DIM * d - TEMP * math.log(max(d, 1.0))
        crit = {
            "S1_D>=4": d >= 4.0,
            "S2_发放": 0.064 <= fire <= 0.096,
            "S3_临界": 0.05 <= rl <= 0.5,
            "S4_簇>=3": b0 >= 3,
            "S5_可读": acc >= 0.25,
        }
        rows.append(
            {
                "name": name,
                "fr": fr,
                "gl": gl,
                "gf": gf,
                "D": d,
                "firing": fire,
                "rel": rl,
                "b0": b0,
                "acc": acc,
                "F": free_e,
                "pass": sum(crit.values()),
                "crit": crit,
            }
        )
        print(
            f"  {name:12s} D={d:5.2f} 发放={fire:.4f} rel={rl:.3f} 簇={b0:2d} "
            f"解码={acc:.3f} F={free_e:+.4f} ⇒ 过 {sum(crit.values())}/5",
            flush=True,
        )

    rows.sort(key=lambda r: (-r["pass"], r["F"]))
    lines = ["# 整合：六条判据在同一个工作点上", ""]
    lines.append("| 工作点 | fr | gl | gf | D | 发放 | rel(2048) | 簇 | 解码 | F | 过 |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['fr']} | {r['gl']} | {r['gf']} | {r['D']:.2f} | "
            f"{r['firing']:.4f} | {r['rel']:.3f} | {r['b0']} | {r['acc']:.3f} | "
            f"{r['F']:+.4f} | **{r['pass']}/5** |"
        )
    best = rows[0]
    lines += [
        "",
        f"**最佳组合**：`{best['name']}`（fr={best['fr']}, gl={best['gl']}, gf={best['gf']}）"
        f"，过 **{best['pass']}/5**，`F = {best['F']:+.4f}`",
        "",
        "**判据**：S1 `D≥4`；S2 发放 ∈ [0.064, 0.096]；S3 `rel(2048)` ∈ [0.05, 0.5]；"
        "S4 簇 ≥ 3；S5 解码 ≥ 0.25。",
        "",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (OUT / "result.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    print("\n" + "\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
