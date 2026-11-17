"""M6bt：**相干性 = 环路干涉可见度**（holonomy）

预注册：`research/sel/prereg-holonomy-coherence-v1.md`

两个旋钮（`sigma_omega`、`hetero`）在参数平面上画圈，正向/反向各走一遍：

```
V = |⟨ψ_正|ψ_反⟩|    γ = arg⟨ψ_正|ψ_反⟩
```

**H-2 是判决性的**：周长相同、面积不同的两条圈，若 `γ` 不同 ⇒ **几何相位**。
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import json
import math
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, _pathlib.Path(__file__).resolve().parents[1].as_posix())

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools
from scripts.m6bc_complex import run_complex

OUT = _pathlib.Path("sweep_results/m6bt_holonomy")
K = 4
T_HIST = 1024
PER_FAM = 6


@torch.no_grad()
def state_at(sd: int, dev: str, sigma: float, het: float, net) -> torch.Tensor:
    toks = make_family_hist(0, sd * 809 + 21, T_HIST, PER_FAM, dev)
    _, zm = run_complex(sd, dev, toks, sigma_omega=sigma, hetero=het, net=net)
    v = zm.reshape(-1).to(torch.complex128)
    return v / v.norm().clamp(min=1e-24)


def loop_points(shape: str, r: float, n: int) -> list[tuple[float, float]]:
    """参数平面上的闭合圈。`circle` 与 `ellipse`（**同周长、不同面积**）。"""
    pts = []
    for k in range(n):
        th = 2 * math.pi * k / n
        if shape == "circle":
            a, b = r, r
        else:  # 面积极小的椭圆，周长近似相同
            a, b = r * 2.0, r * 0.134
        pts.append((0.12 + a * math.cos(th), 0.12 + b * math.sin(th)))
    return pts


def holonomy(sd: int, dev: str, shape: str, r: float, n: int, net, backward: bool) -> complex:
    pts = loop_points(shape, r, n)
    if backward:
        pts = list(reversed(pts))
    psi = state_at(sd, dev, *pts[0], net)
    total = torch.tensor(1.0 + 0j, dtype=torch.complex128)
    for p in pts[1:]:
        q = state_at(sd, dev, *p, net)
        total = total * torch.dot(psi.conj(), q)
        psi = q
    return complex(total)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    res: dict = {"cells": {}}
    for tag, shape in (("circle", "circle"), ("ellipse", "ellipse")):
        rows = []
        for sd in range(args.seeds):
            net = build_pools(sd, dev, K, 0.0, p_long=0.5)
            f = holonomy(sd, dev, shape, 0.10, args.n, net, False)
            b = holonomy(sd, dev, shape, 0.10, args.n, net, True)
            V = abs(f * b.conjugate())
            gamma = math.atan2((f * b.conjugate()).imag, (f * b.conjugate()).real)
            rows.append({"V": float(V), "gamma": float(gamma)})
            print(f"  {shape:8s} seed {sd}: V {V:.4f}  γ {gamma:+.4f} rad", flush=True)
        v = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
        res["cells"][tag] = {**v, "rows": rows}
        (args.out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1, default=float),
            encoding="utf-8",
            newline=chr(10),
        )

    print("")
    print("判：")
    c = res["cells"]
    print(
        f"  V-0 可见度：circle {c['circle']['V']:.4f}  ellipse {c['ellipse']['V']:.4f}"
        f" => {'过（接近 1，只差相位）' if min(c['circle']['V'], c['ellipse']['V']) > 0.9 else '有退相干'}"
    )
    dg = abs(c["circle"]["gamma"] - c["ellipse"]["gamma"])
    print(
        f"  H-2 **同周长、不同面积**的 γ 差：{dg:.4f} rad"
        f" => {'**几何相位成立**' if dg > 0.1 else '不过 ⇒ 只是动力学相位'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
