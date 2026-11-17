"""M6bu：**造一个 S² 真空流形** —— 池间竞争（侧抑制）能不能把 D 推过 3

## 推理链

`D ≥ 3` ⇔ 真空流形至少 S²（维数 2）⇔ 需要 **≥2 个破缺生成元**。
现在的引擎只有一个全局场（U(1) ⇒ S¹ ⇒ 最多 D=2），36 组调参因此卡在 1.8。

**造 S² 的最直接办法：让 4 个池互相竞争（侧抑制）**——
样本各自落进不同的池 ⇒ 系综张成池单纯形 ⇒ D 上升。

引擎里**已经有这个旋钮**：`g_inh` 就是 `cur += g_inh·(phk[:,pid] − mean)`，
即**池间侧抑制**。它**从来没被扫过**。

## 预注册式判据（写死）

- **S2-0 仪器**：`g_inh=0` 时 D 应与已知基线一致（≈1.0–1.8）；
- **S2-1 真空流形出现** ★★：存在 `g_inh` 使 **D ≥ 3**；
- **S2-2 破缺证据** ★：该档的池率分布应**多峰**（不同样本占领不同池），
  而不是单峰聚集——单峰只是"同一个真空"，不是 S²；
- **S2-3 若 D 单调升但不过 3** ⇒ 记下曲线，说明侧抑制是**部分相关**算符。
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
from scripts.m6_pools import build_pools, pool_rates, run_spont

OUT = _pathlib.Path("sweep_results/m6bu_sphere")
K = 4
T_HIST, T_SPONT = 1024, 2048
FAMS = list(range(8))


def expand_dim(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


@torch.no_grad()
def cell(sd: int, g_inh: float, g_field: float, per_fam: int, dev: str) -> dict:
    net = build_pools(sd, dev, K, 0.0, p_long=0.5)
    P, R = [], []
    for fam in FAMS:
        toks = make_family_hist(fam, sd * 809 + fam * 43 + 21, T_HIST, per_fam, dev)
        rates = run_spont(
            sd,
            0.5,
            0,
            0.7,
            0.02,
            dev,
            K,
            0.0,
            g_inh,
            -1.0,
            hist_in=toks,
            t_spont=T_SPONT,
            net=net,
            field_radius=32,
            g_field=g_field,
            g_local=0.0,
        )[0]
        P.append(pool_rates(rates.cpu(), net[3], K))
        R.append(rates.cpu())
    pr = torch.cat(P)  # (B, 4) 池率
    r = torch.cat(R)
    # 多峰性：每个样本的 argmax 池的分布熵（0 = 全部同一个池）
    am = pr.argmax(1)
    cnt = torch.bincount(am, minlength=K).float()
    pp = cnt / cnt.sum()
    pp = pp[pp > 0]
    return {
        "D_pool": expand_dim(pr),
        "D_rate": expand_dim(r),
        "firing": float(r.mean()),
        "pool_entropy": float(-(pp * pp.log()).sum()),
        "n_pools_used": int((cnt > 0).sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--per-fam", type=int, default=8)
    ap.add_argument("--ginhs", default="0,1,2,4,8,16,32")
    ap.add_argument("--gfs", default="0.5,1.0")
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    res: dict = {"cells": []}
    for gf in [float(x) for x in args.gfs.split(",")]:
        for gi in [float(x) for x in args.ginhs.split(",")]:
            rows = [cell(sd, gi, gf, args.per_fam, dev) for sd in range(args.seeds)]
            v = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
            v["g_inh"] = gi
            v["g_field"] = gf
            res["cells"].append(v)
            flag = " **<-- D≥3**" if v["D_rate"] >= 3 else ""
            print(
                f"  g_field={gf:<4g} g_inh={gi:<5g} | **D_rate {v['D_rate']:6.3f}**"
                f"  D_pool {v['D_pool']:.3f}  池熵 {v['pool_entropy']:.3f}"
                f"  用池 {v['n_pools_used']:.0f}  发放 {v['firing']:.4f}{flag}",
                flush=True,
            )
            (args.out / "result.json").write_text(
                json.dumps(res, ensure_ascii=False, indent=1, default=float),
                encoding="utf-8",
                newline=chr(10),
            )

    print("")
    cells = res["cells"]
    base = [c for c in cells if c["g_inh"] == 0]
    print(
        "  S2-0 基线（g_inh=0）D_rate："
        + "  ".join(f"{c['g_field']:g}:{c['D_rate']:.2f}" for c in base)
    )
    hi = [c for c in cells if c["D_rate"] >= 3]
    print(f"  S2-1 **D≥3 的配置：{len(hi)}**")
    for c in hi:
        print(
            f"     g_field={c['g_field']:g} g_inh={c['g_inh']:g}  D {c['D_rate']:.3f}"
            f"  池熵 {c['pool_entropy']:.3f}  用池 {c['n_pools_used']:.0f}"
        )
    best = max(cells, key=lambda c: c["D_rate"])
    print(f"  最高 D：{best['D_rate']:.3f} @ g_field={best['g_field']:g} g_inh={best['g_inh']:g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
