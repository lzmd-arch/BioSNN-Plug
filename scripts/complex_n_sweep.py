"""神经元数扫描（NSC-0..NSC-4，预注册 CL-v1 §四）。

每个 N 必须**单独一个进程**：`N` 是 `m6_pools` 的模块常量，由环境变量 `SIG_LATTICE` 决定。

对每个 N：
1. 用 `--target-fire` 二分 `wrec` 行和增益，把实测发放钉到靶值 ± tol；
2. 在钉住的点上量 `D`（整窗平均）与 `D_phase`（偶相/奇相各算一个样本）；
3. 报 `|w|`（虚部活没活）。

用法：
    SIG_LATTICE=32 python scripts/complex_n_sweep.py --omega-sigma 0.02
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import L, N, build_pools, run_spont


def _eff(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def _measure(
    seed, dev, gain, omega_sigma, families, t, conc, target_kw, knob="scale", fp=0, gl=0.0
):
    """返回 (发放中位, D, D_phase, |w| 末)。"""
    net = build_pools(seed, dev, 4, 0.0)
    # **AMEND-19**：`scale` 走 run_spont 的 scale 参数（乘 W_in）；`wrec` 乘递推。
    _theta = 0.5
    if knob == "wrec":
        net = (net[0], net[1], net[2] * float(gain), net[3])
        _scale = 1.0
    elif knob == "theta":
        # **AMEND-21**：第三个旋钮——改兴奋性，不碰输入也不碰递推。
        _scale = 1.0
        _theta = float(gain)
    else:
        _scale = float(gain)
    # 种子必须与 life_run 同一条规则（S_net+60601），否则标定搬不过去
    g = torch.Generator().manual_seed(seed + 60601)
    om = torch.randn(N, generator=g) * omega_sigma
    hist = make_family_hist(0, 1000, t, families, dev, conc=conc)
    box: list = []
    wbox: list = []
    rates, snaps, _ = run_spont(
        seed,
        0.5,
        0,
        _scale,
        0.02,
        dev,
        4,
        t_hist=t,
        t_spont=t,
        record_len=min(128, t),
        hist_in=hist,
        net=net,
        omega=om,
        w_out=wbox,
        theta=_theta,
        field_phase=int(fp),
        g_field=1.0,
        field_radius=8.0,
        inh_frac=0.0,
        hetero_tau=0.0,
        stdp=0.0,
        field_modes=1,
        field_mode_gain=1.0,
        slow_frac=0.0,
        eta_gain=-1.0,
        **target_kw,
    )
    d_hist = _eff(rates.float())
    s = snaps.float()
    d_phase = _eff(torch.cat([s[:, :, 0::2].mean(-1), s[:, :, 1::2].mean(-1)], dim=0))
    return float(rates.mean()), d_hist, d_phase, float(wbox[-1].abs().mean()) if wbox else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=613)
    ap.add_argument("--omega-sigma", type=float, default=0.02)
    ap.add_argument("--target", type=float, default=0.063)
    ap.add_argument("--tol", type=float, default=0.002)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--families", type=int, default=8)
    ap.add_argument("--t", type=int, default=512)
    ap.add_argument("--conc", type=float, default=0.7)
    ap.add_argument(
        "--knob",
        type=str,
        default="scale",
        choices=("scale", "wrec", "theta"),
        help="二分哪个量：scale=外部驱动（引擎里 W_in*scale）；wrec=递推（AMEND-19）",
    )
    ap.add_argument("--field-phase", type=int, default=0)
    ap.add_argument("--g-local", type=float, default=0.0)
    ap.add_argument("--g-lo", type=float, default=0.2)
    ap.add_argument("--g-hi", type=float, default=8.0)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    a = ap.parse_args()

    dev = "cpu"
    got: dict = {}

    def ev(gain):
        if gain not in got:
            got[gain] = _measure(
                a.seed,
                dev,
                gain,
                a.omega_sigma,
                a.families,
                a.t,
                a.conc,
                {"g_local": float(a.g_local)},
                a.knob,
                int(a.field_phase),
                float(a.g_local),
            )
        return got[gain]

    lo, hi = float(a.g_lo), float(a.g_hi)
    # **`theta` 的方向是反的**：阈值越大、发放越少。二分必须知道这一点，
    # 否则会朝错误的方向收（AMEND-21）。
    _inc = a.knob != "theta"
    gain = float(a.g_lo if a.knob == "theta" else 1.0)
    fire, dh, dp, wm = ev(gain)
    hit = abs(fire - a.target) <= a.tol
    if not hit:
        # 先用幂律猜一个点（发放对增益次线性）
        _r = a.target / max(fire, 1e-9) if _inc else max(fire, 1e-9) / a.target
        g2 = min(max(gain * _r**0.6, lo), hi)
        # **求解器的洞**：初值落在边界时，`g2` 被夹回 `gain` 本身 ⇒ 缓存命中 ⇒
        # 一次评测都做不了、却报出一个像结论的数。这里强制往区间内部走一步。
        if g2 == gain:
            g2 = 0.5 * (lo + hi) if lo < gain < hi else min(max(gain + (hi - lo) * 0.1, lo), hi)
            if g2 == gain:
                g2 = gain + (hi - lo) * 0.25 if gain <= lo else gain - (hi - lo) * 0.25
                g2 = min(max(g2, lo), hi)
        f2 = ev(g2)[0]
        if (f2 < a.target) == _inc:
            lo = g2
        else:
            hi = g2
        for _ in range(a.steps):
            gain = 0.5 * (lo + hi)
            fire, dh, dp, wm = ev(gain)
            if abs(fire - a.target) <= a.tol:
                hit = True
                break
            if (fire < a.target) == _inc:
                lo = gain
            else:
                hi = gain

    row = dict(
        N=N,
        L=L,
        omega_sigma=a.omega_sigma,
        knob=a.knob,
        gain=gain,
        fire=fire,
        fire_hit=hit,
        D=dh,
        D_phase=dp,
        w_abs=wm,
        evals=len(got),
    )
    out = a.out or pathlib.Path(f"sweep_results/complex_life/n_{N}_s{a.omega_sigma}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(row, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(
        f"N={N:>5} (L={L:>2}) σω={a.omega_sigma} g={gain:.3f} "
        f"发放={fire:.4f}{'' if hit else ' **打不到靶**'} D={dh:.2f} "
        f"D_phase={dp:.2f} |w|={wm:.3f} 评测{len(got)}次"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
