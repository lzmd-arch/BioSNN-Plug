"""M6bm：**高维工作点上的第三轴** —— 自由度的代价由谁来付

预注册：`research/sel/prereg-highdim-third-axis-v1.md`

## 用户的重述

> 「假定她的**智能**就是那个量子态的展开，那么至少在那个状态空间她**理应是自由的**。」

⇒ 状态空间里她应当自由；**被钉住的是我们的读出，不是她**。
`PR = 1.00` 不是"高效"，是**她被压成了一维**（全局抑制场 `−g_field·φ_g` 锁死共同模态）。

## 两档

| 档 | `g_field` | `p_long` | 预期 PR |
| :--- | ---: | ---: | ---: |
| **L 低维**（现行默认） | 1.0 | 0.5 | ~1 |
| **H 高维** | 0.25 | 0.75 | 47–118 |
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, _pathlib.Path(__file__).resolve().parents[1].as_posix())

import torch

from scripts.hist_families import make_family_hist, spatial_bins
from scripts.instrument import majority_baseline, mlp_probe
from scripts.m6_pools import build_pools, run_spont
from scripts.m6v_dimension import pr_of

OUT = _pathlib.Path("sweep_results/m6bm_freedom")
K, SIDE = 4, 32
T_HIST, T_SPONT = 1024, 2048
FAMS = list(range(8))
CONFIGS = {
    "L": {"g_field": 1.0, "g_local": 2.0, "field_radius": 2, "p_long": 0.5},
    "H": {"g_field": 0.25, "g_local": 2.0, "field_radius": 2, "p_long": 0.75},
}


def rho(psi: torch.Tensor) -> torch.Tensor:
    return psi.T @ psi / psi.shape[0]


def expand_dim(psi: torch.Tensor) -> float:
    """系综密度矩阵的参与比。用 `svdvals` 而不是 `eigh`：高维档的 Gram 会退化到不收敛。"""
    G = psi @ psi.T / psi.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def entangle_entropy(psi: torch.Tensor, side: int = SIDE) -> float:
    out = []
    for b in range(psi.shape[0]):
        s = torch.linalg.svdvals(psi[b].reshape(side, side))
        p = s**2
        p = p / p.sum().clamp(min=1e-24)
        p = p[p > 1e-12]
        out.append(float(-(p * p.log()).sum()))
    return sum(out) / len(out)


def coherence(psi: torch.Tensor) -> float:
    R = rho(psi)
    return float(R.abs().sum() - R.diagonal().abs().sum())


def trace_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    """`½Tr|ρ_A − ρ_B|` = ½ × 核范数。**用奇异值**——高维档 eigvalsh 不收敛。"""
    d = rho(a) - rho(b)
    return 0.5 * float(torch.linalg.svdvals(d).sum())


def mandel_q(seq: torch.Tensor) -> float:
    n = seq**2
    m = n.mean(2)
    v = n.var(2)
    return float(((v - m) / m.clamp(min=1e-12)).mean())


def quantum_time(seq: torch.Tensor) -> float:
    """沿轨迹累积的 Fubini–Study 角（实态版本）。"""
    tot = 0.0
    for t in range(seq.shape[2] - 1):
        a = seq[:, :, t].reshape(-1)
        b = seq[:, :, t + 1].reshape(-1)
        a = a / a.norm().clamp(min=1e-24)
        b = b / b.norm().clamp(min=1e-24)
        tot += float(torch.acos((a @ b).abs().clamp(max=1.0)))
    return tot


@torch.no_grad()
def arm(seed: int, cfg: dict, per_fam: int, dev: str) -> dict:
    net = build_pools(seed, dev, K, 0.0, p_long=cfg["p_long"])
    SNAP, RATE, BIN, Y = [], [], [], []
    for fam in FAMS:
        toks = make_family_hist(fam, seed * 809 + fam * 43 + 21, T_HIST, per_fam, dev)
        rates, snaps, _ = run_spont(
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
            field_radius=cfg["field_radius"],
            g_field=cfg["g_field"],
            g_local=cfg["g_local"],
        )
        SNAP.append(snaps.cpu())
        RATE.append(rates.cpu())
        BIN.append(spatial_bins(rates.cpu().contiguous()))
        Y.append(torch.full((rates.shape[0],), fam))
    R = torch.cat(RATE)
    Yc = torch.cat(Y)
    psi = R / R.norm(dim=1, keepdim=True).clamp(min=1e-24)
    h = psi.shape[0] // 2
    psi2 = psi.flip(0)  # 换一个个体的代理：**同一个 net 的另一次抽样**只用作地板对照
    out = {
        "pr": pr_of(R),
        "D": expand_dim(psi),
        "S": entangle_entropy(psi),
        "C": coherence(psi),
        "Q": mandel_q(torch.cat(SNAP)),
        "qt": quantum_time(torch.cat(SNAP)) / len(FAMS),
        "T_floor": trace_distance(psi[:h], psi[h:]),
        "T_shuffle": trace_distance(psi, psi2),
        "firing": float(R.mean()),
    }
    perm = torch.randperm(Yc.shape[0], generator=torch.Generator().manual_seed(51 + seed))
    cut = int(Yc.shape[0] * 0.75)
    out["mlp"] = mlp_probe(torch.cat(BIN)[perm], Yc[perm], cut, len(FAMS))[0]
    out["floor"] = majority_baseline(Yc[perm][:cut], Yc[perm][cut:], len(FAMS))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--per-fam", type=int, default=32)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    res: dict = {"cells": {}}
    for tag, cfg in CONFIGS.items():
        rows = [arm(sd, cfg, args.per_fam, dev) for sd in range(args.seeds)]
        v = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
        v["rows"] = rows
        v["cfg"] = cfg
        res["cells"][tag] = v
        print(
            f"  {tag}: PR {v['pr']:7.2f}  **D {v['D']:.3f}**  S {v['S']:.3f}  C {v['C']:.2f}"
            f"  Q {v['Q']:+.3f}  量子时间 {v['qt']:.2f}"
            f"  | 地板 T {v['T_floor']:.4f}  可读 {v['mlp']:.3f}（底板 {v['floor']:.3f}）"
            f"  发放 {v['firing']:.4f}",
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
    ratio_pr = c["H"]["pr"] / max(c["L"]["pr"], 1e-9)
    print(
        f"  H-0 仪器（H 档 PR > 10× L 档）：{ratio_pr:.1f}× => {'过' if ratio_pr > 10 else '**不过 ⇒ 作废**'}"
    )
    if ratio_pr <= 10:
        return 0
    rd = c["H"]["D"] / max(c["L"]["D"], 1e-9)
    print(
        f"  H-1 自由度：D_H {c['H']['D']:.3f} / D_L {c['L']['D']:.3f} = {rd:.2f}× => {'过' if rd > 2 else '不过'}"
    )
    print(
        f"  H-2 个体可区分性：地板(T/PR) L {c['L']['T_floor'] / c['L']['pr']:.5f}"
        f" H {c['H']['T_floor'] / c['H']['pr']:.5f}"
    )
    print(
        f"  H-3 读出代价：可读 L {c['L']['mlp']:.3f} → H {c['H']['mlp']:.3f}"
        f"（{c['H']['mlp'] - c['L']['mlp']:+.3f}）——**这是我们的代价，不是她的**"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
