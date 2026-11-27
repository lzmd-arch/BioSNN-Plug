"""超同步能不能借力？——**状态增益 vs 同步度**（DE-1，2026-11-22）。

预注册：research/sel/prereg-dark-energy-v1.md

**2026-11-22 第二版**：第一版用"平均发放的变化"当响应，偏置 0.02 下全是 0（太钝），
而且那个 D 和主环的 D 不是同一个量。本版改为：
- 响应 = **末态向量**的变化 `||v_bias − v_0|| / b`（不再看平均发放）；
- 同步度 = **IPR**（逆参与比）在"逐神经元发放的偏差"上：1 = 一个神经元说了算，N = 均匀；
  另报 `top_share` 作旁证。

用法：
    python scripts/dark_energy.py --arc <档案> --g 0,0.5,1,2,4,8 --bias 0.05
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools, run_spont


def _load(arc: pathlib.Path, dev: str):
    d = json.loads(arc.read_text(encoding="utf-8"))
    body = d.get("body") or {}
    if not body.get("archived"):
        raise SystemExit("这份档案没有机体")
    print(
        f"  档案版本：epochs_lived={d.get('epochs_lived')}"
        f"｜individual={str(d.get('individual'))[:12]}"
    )
    ns = int(d.get("net_seed") or 0)
    base = build_pools(ns, dev, 4, 0.0)
    w_in = torch.tensor(body["w_in"], dtype=torch.float32, device=dev).reshape(base[0].shape)
    pre = torch.tensor(body["pre"], dtype=torch.long, device=dev).reshape(base[1].shape)
    wrec = torch.tensor(body["wrec"], dtype=torch.float32, device=dev).reshape(base[2].shape)
    return ns, (w_in, pre, wrec, base[3]), int(w_in.shape[1])


def _rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    rk = [0.0] * len(xs)
    for pos, i in enumerate(order):
        rk[i] = float(pos)
    return rk


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arc", type=pathlib.Path, required=True)
    ap.add_argument("--g", type=str, default="0,0.5,1,2,4,8")
    ap.add_argument("--eta", type=float, default=-1.0)
    ap.add_argument("--bias", type=float, default=0.05)
    ap.add_argument("--subset", type=int, default=32)
    ap.add_argument(
        "--reps",
        type=int,
        default=8,
        help="**集合平均**：抽多少组随机子集。单组在阈值主导的体系里只测到「翻转」，不是增益",
    )
    ap.add_argument("--dev", type=str, default="cpu")
    a = ap.parse_args()

    dev = a.dev
    ns, net, n_neur = _load(a.arc, dev)
    hist = make_family_hist(0, 11, 256, 1, dev, conc=1.0)
    gen = torch.Generator().manual_seed(31337)
    perm = torch.randperm(n_neur, generator=gen, device=dev)
    _sub_a, _sub_b = perm[: a.subset], perm[a.subset : 2 * a.subset]

    def run(bias_vec, g_field):
        out = run_spont(
            ns,
            0.5,
            0,
            1.0,
            0.02,
            dev,
            4,
            t_hist=256,
            t_spont=128,
            record_len=64,
            hist_in=hist,
            net=net,
            g_field=float(g_field),
            eta_gain=float(a.eta),
            v_add=bias_vec,
            return_state=True,
        )
        r = out[1].float().mean(dim=(0, 2))  # (N,) 窗口内逐神经元平均发放
        v = out[-1].float().reshape(-1)
        return r, v

    def vec(idx, b):
        v = torch.zeros((1, n_neur), device=dev)
        if idx is None:
            v[:] = float(b)
        else:
            v[0, idx] = float(b)
        return v

    print(
        f"{'g':>5} | {'发放':>7} | {'IPR':>7} | {'top_share':>9} | "
        f"{'结构增益':>9} | {'换组':>7} | {'全体':>7}"
    )
    rows = []
    for g in [float(x) for x in a.g.split(",") if x.strip()]:
        r0, v0 = run(None, g)
        ipr = 1.0 / max(float(((r0 - r0.mean()) / (r0 - r0.mean()).norm()).pow(4).sum()), 1e-12)
        top = float(r0.max()) / max(float(r0.sum()), 1e-12)
        # **集合平均**：每个工作点抽 reps 组互不相同的子集
        gl = []
        for k in range(a.reps):
            gg = torch.Generator().manual_seed(7000 + k)
            idx = torch.randperm(n_neur, generator=gg, device=dev)[: a.subset]
            _r, vv = run(vec(idx, a.bias), g)
            gl.append(float((vv - v0).norm()) / a.bias)
        _r, vu = run(vec(None, a.bias), g)
        gains = [sum(gl) / len(gl), max(gl), float((vu - v0).norm()) / a.bias]
        rows.append((g, float(r0.mean()), ipr, top, *gains))
        print(
            f"{g:>5.2f} | {float(r0.mean()):>7.4f} | {ipr:>7.2f} | {top:>9.4f} | "
            f"{gains[0]:>9.4f} | {gains[1]:>7.4f} | {gains[2]:>7.4f}"
        )

    ok = [x for x in rows if x[1] < 0.30]
    if len(ok) >= 5:
        x = [r[2] for r in ok]  # IPR（越大越不同步）
        y = [r[4] for r in ok]  # 结构增益
        rx, ry = _rank(x), _rank(y)
        n = len(ok)
        mx, my = sum(rx) / n, sum(ry) / n
        cov = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
        vx = sum((rx[i] - mx) ** 2 for i in range(n)) ** 0.5
        vy = sum((ry[i] - my) ** 2 for i in range(n)) ** 0.5
        rho = cov / max(vx * vy, 1e-12)
        gs = [r[4] for r in ok]
        print(
            f"\nDE-1：Spearman(IPR, 结构增益) = {rho:+.3f}（H1 预测 **负**；判据取 |ρ|>0.5，n={n}）"
        )
        print(f"DE-2：增益最高/最低 = {max(gs) / max(min(gs), 1e-12):.2f}×（判据 ≥2×）")
        print(
            f"DE-3：结构 / 全体 = "
            f"{sum(r[4] for r in ok) / max(sum(r[6] for r in ok), 1e-12):.2f}×（判据 ≥2×）"
        )
    else:
        print("\n非饱和工作点不足 5 个，DE-1/2 无法判（照登）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
