"""长跑维修/优化：反复跑合并后的引擎，检查不变量，并持续回归 MG-0。

**为什么要它**：合并之后引擎会继续被改。每改一次都可能悄悄碰坏默认路径。
这个脚本把"默认路径逐位不变"变成一条**持续**的检查，而不是只在提交前跑一次。

每轮做两件事：
1. **MG-0 回归**：拿主树（合并前）的 `m6_pools` 与当前 worktree 的对比，
   `omega=None` 下 `rates`/`snaps`/`early`/末态 `v` 必须 `torch.equal`。
2. **不变量**：在一组 (σω, gain) 上跑复值路径，检查
   无 NaN/Inf、发放 ∈ [1e-4, 0.6]、`D`/`D_phase` 有限、σω>0 ⇒ `|w|>0`。

用法：
    python scripts/complex_soak.py --iters 200 --sleep 5
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import N, build_pools, run_spont

MAIN = pathlib.Path("D:/Projects/BioSNN-Plug")


def _load_baseline():
    """从主树加载合并前的 m6_pools（作为 MG-0 的基准）。"""
    src = MAIN / "scripts" / "m6_pools.py"
    if not src.exists():
        return None
    spec = importlib.util.spec_from_file_location("_baseline_m6", src)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    except Exception:
        return None
    return mod


def _eff(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def _run(seed, sigma, gain, t, families, dev):
    net = build_pools(seed, dev, 4, 0.0)
    net = (net[0], net[1], net[2] * gain, net[3])
    hist = make_family_hist(0, 1000, t, families, dev, conc=0.7)
    om = None
    if sigma > 0:
        om = torch.randn(N, generator=torch.Generator().manual_seed(seed + 60601)) * sigma
    wb: list = []
    out = run_spont(
        seed,
        0.5,
        0,
        1.0,
        0.02,
        dev,
        4,
        t_hist=t,
        t_spont=t,
        record_len=min(64, t),
        hist_in=hist,
        net=net,
        omega=om,
        w_out=wb,
        g_local=0.0,
        g_field=1.0,
        field_radius=8.0,
        inh_frac=0.0,
        hetero_tau=0.0,
        stdp=0.0,
        field_modes=1,
        field_mode_gain=1.0,
        slow_frac=0.0,
        eta_gain=-1.0,
    )
    rates, snaps = out[0], out[1]
    s = snaps.float()
    return {
        "fire": float(rates.mean()),
        "D": _eff(rates.float()),
        "D_phase": _eff(torch.cat([s[:, :, 0::2].mean(-1), s[:, :, 1::2].mean(-1)], dim=0)),
        "w_abs": float(wb[-1].abs().mean()) if wb else 0.0,
        "finite": bool(torch.isfinite(rates).all()),
    }


def _mg0(base, seed, t, families, dev) -> bool:
    """默认路径必须与合并前**逐位**相同。"""
    if base is None:
        return False
    net = build_pools(seed, dev, 4, 0.0)
    hist = make_family_hist(0, 1000, t, families, dev, conc=0.7)
    kw = {
        "t_hist": t,
        "t_spont": t,
        "record_len": min(64, t),
        "hist_in": hist,
        "net": net,
        "g_local": 0.0,
        "g_field": 1.0,
        "field_radius": 8.0,
        "inh_frac": 0.0,
        "hetero_tau": 0.0,
        "stdp": 0.0,
        "field_modes": 1,
        "field_mode_gain": 1.0,
        "slow_frac": 0.0,
        "eta_gain": -1.0,
    }
    a = base.run_spont(seed, 0.5, 0, 1.0, 0.02, dev, 4, return_state=True, **kw)
    b = run_spont(seed, 0.5, 0, 1.0, 0.02, dev, 4, return_state=True, **kw)
    return all(torch.equal(a[i], b[i]) for i in range(4))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--sleep", type=float, default=5.0)
    ap.add_argument("--t", type=int, default=192)
    ap.add_argument("--families", type=int, default=4)
    ap.add_argument(
        "--out", type=pathlib.Path, default=pathlib.Path("sweep_results/complex_life/soak.jsonl")
    )
    a = ap.parse_args()
    dev = "cpu"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    base = _load_baseline()
    print(
        f"基准（主树 m6_pools）：{'已加载' if base else '**加载失败 —— MG-0 会记 False**'}",
        flush=True,
    )

    grid = [(0.0, 1.0), (0.02, 0.85), (0.05, 0.75), (0.1, 0.7)]
    bad = 0
    with a.out.open("a", encoding="utf-8", newline="\n") as fh:
        for i in range(a.iters):
            seed = 613 + (i % 5)
            mg0 = _mg0(base, seed, a.t, a.families, dev)
            rows = []
            for sigma, gain in grid:
                r = _run(seed, sigma, gain, a.t, a.families, dev)
                r["sigma"], r["gain"] = sigma, gain
                ok = (
                    r["finite"]
                    and 1e-4 <= r["fire"] <= 0.6
                    and r["D"] == r["D"]
                    and r["D_phase"] == r["D_phase"]
                    and (sigma == 0.0 or r["w_abs"] > 0.0)
                )
                r["ok"] = ok
                bad += 0 if ok else 1
                rows.append(r)
            rec = {"iter": i, "seed": seed, "mg0": mg0, "rows": rows, "ts": time.time()}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(
                f"[{i:>4}] MG-0 {'逐位相同' if mg0 else '**不同**'} ｜ "
                + " ".join(f"σ={r['sigma']}:{r['fire']:.3f}/{r['D_phase']:.2f}" for r in rows)
                + f" ｜ 违例累计 {bad}",
                flush=True,
            )
            if i + 1 < a.iters:
                time.sleep(a.sleep)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
