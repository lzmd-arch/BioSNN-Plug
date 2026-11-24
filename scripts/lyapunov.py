"""她的动力学是收缩的还是扩张的？——**给"不收缩"一个可算的量**（2026-11-22）。

背景：核秩随自发窗衰减（第 1 步 6.60 → 第 128 步 3.08），说明轨迹在收缩。
"收缩"的确切意思是：**两条只差一点的轨迹越走越近**。
这个脚本直接量它：同一份机体、同一段输入，初态差 δ·u，看差多少。

用法：
    python scripts/lyapunov.py --arc <档案> --ts 4,8,16,32,64,128,256,512 --dirs 8

输出每个 T 的 Δ/δ 与 λ_T = log(Δ/δ)/T；λ<0 = 收缩，λ>0 = 扩张（混沌）。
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
    net_seed = int(d.get("net_seed") or 0)
    base = build_pools(net_seed, dev, 4, 0.0)
    n = int(body["n"])
    w_in = torch.tensor(body["w_in"], dtype=torch.float32, device=dev).reshape(base[0].shape)
    pre = torch.tensor(body["pre"], dtype=torch.long, device=dev).reshape(base[1].shape)
    wrec = torch.tensor(body["wrec"], dtype=torch.float32, device=dev).reshape(base[2].shape)
    return net_seed, (w_in, pre, wrec, base[3]), n


def _twin(net_seed, net, n, seeds, t_hist, dev, v0, dv, kw, scale=1.0):
    """两条轨迹各自走到 t_hist 末；返回末态距离。"""
    hist = make_family_hist(0, seeds, t_hist, 1, dev, conc=1.0)
    a = run_spont(
        net_seed,
        0.5,
        0,
        float(scale),
        0.02,
        dev,
        4,
        t_hist=t_hist,
        t_spont=2,
        record_len=2,
        hist_in=hist,
        net=net,
        v_start=v0,
        return_state=True,
        **kw,
    )
    b = run_spont(
        net_seed,
        0.5,
        0,
        float(scale),
        0.02,
        dev,
        4,
        t_hist=t_hist,
        t_spont=2,
        record_len=2,
        hist_in=hist,
        net=net,
        v_start=v0 + dv,
        return_state=True,
        **kw,
    )
    # 第 3 个返回值 `early` 才是"每步发放率"；`rates` 被 T_LATE 归一过，t_spont 很小时会小几十倍
    return float((b[-1] - a[-1]).norm()), float(a[2].mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arc", type=pathlib.Path, required=True)
    ap.add_argument("--ts", type=str, default="4,8,16,32,64,128,256,512")
    ap.add_argument("--dirs", type=int, default=4, help="随机扰动方向的个数（取中位）")
    ap.add_argument("--delta", type=float, default=1e-3)
    ap.add_argument("--g-field", type=float, default=None)
    ap.add_argument("--inh-frac", type=float, default=0.0)
    ap.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="输入驱动强度（**临界性的另一个旋钮**；1 = 原来的 1.0）",
    )
    ap.add_argument(
        "--wrec-scale",
        type=float,
        default=1.0,
        help="把循环权重整体乘这个倍数（**混沌边缘实验的旋钮**；1 = 原机体）",
    )
    ap.add_argument("--dev", type=str, default="cpu")
    a = ap.parse_args()

    dev = a.dev
    net_seed, net, n = _load(a.arc, dev)
    if a.wrec_scale != 1.0:
        w_in, pre, wrec, pid = net
        net = (w_in, pre, wrec * float(a.wrec_scale), pid)
    kw = {} if a.g_field is None else {"g_field": float(a.g_field)}
    kw["inh_frac"] = float(a.inh_frac)

    ts = [int(x) for x in a.ts.split(",") if x.strip()]
    v0 = torch.zeros((1, n), device=dev)
    print(
        f"档案 {a.arc.name}｜N={n}｜δ={a.delta}｜方向 {a.dirs} 个｜场 {kw.get('g_field', '默认')}"
    )
    print(f"{'T':>6} | {'Δ/δ 中位':>12} | {'λ_T':>10} | {'零距':>4} | {'发放':>8}")
    for t in ts:
        vals = []
        zeros = 0
        for k in range(a.dirs):
            g = torch.Generator().manual_seed(9000 + k)
            u = torch.randn((1, n), generator=g, device=dev)
            u = u / u.norm()
            dv = u * a.delta
            dist, fire = _twin(net_seed, net, n, 11, t, dev, v0, dv, kw, a.scale)
            if dist <= 0.0:
                zeros += 1
            else:
                vals.append(dist)
        if vals:
            d = sorted(vals)
            med = d[len(d) // 2]
            lam = med / a.delta
            lam = float(torch.log(torch.tensor(max(lam, 1e-300))) / t)
            print(f"{t:>6} | {med / a.delta:>12.3e} | {lam:>10.4f} | {zeros:>4} | {fire:>8.4f}")
        else:
            print(f"{t:>6} | {'—':>12} | {'—':>10} | {zeros:>4} | {fire:>8.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
