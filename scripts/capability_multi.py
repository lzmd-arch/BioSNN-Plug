"""能力读数的**读出族**（预注册：research/sel/prereg-capability-v2-multireadout.md）。

一次采集，四种读出：
- `centroid`：无参数、留一最近质心（v1 用的就是它，最弱的基线）；
- `ridge`：线性、会学权重（核岭回归 + 线性核，闭式）；
- `krr`：**非线性**（RBF 核岭回归，闭式）；
- 全部可选**多抽头**（`--taps K`：记录窗切成 K 段，各段平均发放率拼接）。

留一法用闭式解（核矩阵），不做超参搜索：λ 固定，γ 由样本间中位距离定 ⇒ 无自由度可调。

用法：
    python scripts/capability_multi.py --arc <final.json> --theta 0.08 --taps 4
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

torch.set_num_threads(1)

N_FAM = 8


def load(arc: pathlib.Path):
    d = json.loads(arc.read_text(encoding="utf-8"))
    body = d.get("body") or {}
    net_seed = int(d.get("net_seed") or 0)
    base = build_pools(net_seed, "cpu", 4, 0.0)
    w_in = torch.tensor(body["w_in"], dtype=torch.float32).reshape(base[0].shape)
    pre = torch.tensor(body["pre"], dtype=torch.long).reshape(base[1].shape)
    wrec = torch.tensor(body["wrec"], dtype=torch.float32).reshape(base[2].shape)
    return net_seed, (w_in, pre, wrec, base[3])


def tap_rates(snaps: torch.Tensor, taps: int) -> torch.Tensor:
    """把记录窗切成 `taps` 段，每段的神经元平均发放率拼接成一维特征。"""
    s = snaps.float().mean(0)  # (N, T)：**先对 batch 求平均**（B=4，v1 的 rates 也是批量平均）
    T = s.shape[1]
    edges = [round(i * T / taps) for i in range(taps + 1)]
    parts = [s[:, edges[i] : edges[i + 1]].mean(1) for i in range(taps)]
    return torch.cat(parts)


def collect(
    net,
    net_seed: int,
    theta: float,
    trials: int,
    t: int,
    taps: int,
    base: int = 5000,
    rl: int = 128,
    omega: torch.Tensor | None = None,
    phasor: bool = False,
    state: bool = False,
    mech: dict | None = None,
):
    xs, ys = [], []
    for fam in range(N_FAM):
        for k in range(trials):
            hist = make_family_hist(fam, base + fam * 1000 + k, 32, 4, "cpu", conc=0.7)
            ps: list = []
            st: list = []
            _, snaps, _ = run_spont(
                net_seed,
                0.5,
                0,
                1.0,
                0.02,
                "cpu",
                4,
                t_hist=32,
                t_spont=t,
                record_len=rl,
                hist_in=hist,
                net=net,
                theta=theta,
                omega=omega,
                phasor_snaps=ps if phasor else None,
                state_snaps=st if state else None,
                **((mech or {})),
            )
            if state:
                S = torch.stack(st, 0).mean(0)  # (2,B,N) 或 (1,B,N)
                feats = torch.cat([S[i].mean(0) for i in range(S.shape[0])])
                xs.append(feats)
            elif phasor:
                # **相位通道**：每个神经元的平均相量（cos 与 sin 各 N 维）
                P = torch.stack(ps, 0).mean(0)  # (B,N) complex
                m = P.mean(0)
                xs.append(torch.cat([m.real, m.imag]))
            else:
                xs.append(tap_rates(snaps, taps))
            ys.append(fam)
    return torch.stack(xs), torch.tensor(ys)


def _onehot(y: torch.Tensor, k: int = N_FAM) -> torch.Tensor:
    Y = torch.zeros(y.numel(), k)
    Y[torch.arange(y.numel()), y] = 1.0
    return Y


def loo_centroid(Z: torch.Tensor, y: torch.Tensor) -> float:
    correct = 0
    for i in range(Z.shape[0]):
        mask = torch.arange(Z.shape[0]) != i
        cents = torch.stack([Z[mask & (y == k)].mean(0) for k in range(N_FAM)])
        correct += int(int(((Z[i] - cents) ** 2).sum(1).argmin()) == int(y[i]))
    return correct / Z.shape[0]


def loo_kernel_acc(K: torch.Tensor, y: torch.Tensor, lam: float) -> float:
    """核岭回归的留一准确率（闭式：f_i^loo = y_i − alpha_i / A_ii）。"""
    n = K.shape[0]
    A = K + lam * torch.eye(n)
    alpha = torch.linalg.solve(A, _onehot(y))
    diag = torch.diagonal(torch.linalg.inv(A))
    pred = _onehot(y) - alpha / diag.unsqueeze(1)
    return float((pred.argmax(1) == y).float().mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arc", type=pathlib.Path, default=None)
    ap.add_argument("--body-seed", type=int, default=-1, help=">0：直接用 build_pools 建一个合成机体（标定集用）")
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--t", type=int, default=512)
    ap.add_argument("--taps", type=int, default=4)
    ap.add_argument("--seed-base", type=int, default=5000)
    ap.add_argument("--perm", action="store_true", help="标签置换零分布")
    ap.add_argument("--omega-sigma", type=float, default=0.0, help=">0 = 走**复值引擎**（她原本的引擎）")
    ap.add_argument("--phasor", action="store_true", help="读相位通道（需要 --omega-sigma）")
    ap.add_argument("--inverse-beta", type=float, default=0.0, help="I-1 强度（0=关）")
    ap.add_argument("--inverse-modes", type=int, default=4)
    ap.add_argument("--inverse-every", type=int, default=8)
    ap.add_argument("--inverse-window", type=int, default=64)
    ap.add_argument("--inh-gain", type=float, default=0.0, help="I-3 强度（0=关）")
    ap.add_argument("--inh-tau", type=float, default=20.0)
    ap.add_argument("--state", action="store_true", help="读**模拟态**通道：窗口内平均 v（复值路径下还有 w）")
    ap.add_argument("--lam", type=float, default=0.1, help="岭回归的相对正则（核已按对角线均值归一）")
    ap.add_argument(
        "--record-len",
        type=int,
        default=128,
        help="快照窗（默认 128 = v1 口径）。256 会把自发期前段的静默段也平均进来，特征被稀释（实测）",
    )
    a = ap.parse_args()
    if a.body_seed > 0:
        net_seed = int(a.body_seed)
        net = build_pools(net_seed, "cpu", 4, 0.0)
        tag = f"body-{net_seed}"
    else:
        net_seed, net = load(a.arc)
        tag = a.arc.name
    omega = None
    if a.omega_sigma > 0.0:
        _g = torch.Generator().manual_seed(int(net_seed) + 60601)
        omega = torch.randn(1024, generator=_g) * float(a.omega_sigma)
    X, y = collect(
        net, net_seed, a.theta, a.trials, a.t, a.taps, a.seed_base, a.record_len, omega, a.phasor, a.state,
        {"inverse_beta": a.inverse_beta, "inverse_modes": a.inverse_modes,
         "inverse_every": a.inverse_every, "inverse_window": a.inverse_window,
         "inh_gain": a.inh_gain, "inh_tau": a.inh_tau},
    )
    Z = (X - X.mean(0)) / X.std(0).clamp(min=1e-6)

    cent = loo_centroid(Z, y)

    Klin = Z @ Z.T
    d_lin = torch.diagonal(Klin).mean()
    ridge = loo_kernel_acc(Klin / d_lin, y, a.lam)

    d2 = torch.cdist(Z, Z) ** 2
    med = torch.median(d2[d2 > 0])
    Krbf = torch.exp(-d2 / med)
    krr = loo_kernel_acc(Krbf, y, 1e-2)

    chance = 1.0 / N_FAM
    if a.perm:
        import random as _r

        yl = y.tolist()
        _r.Random(0).shuffle(yl)
        y = torch.tensor(yl)
        cent_p = loo_centroid(Z, y)
        ridge_p = loo_kernel_acc(Klin / d_lin, y, a.lam)
        krr_p = loo_kernel_acc(Krbf, y, 1e-2)
        print(
            f"{tag}: taps={a.taps} n={X.shape[0]} **[置换零分布]** | "
            f"centroid {cent_p:.3f} | ridge {ridge_p:.3f} | krr {krr_p:.3f} | 机会 {chance:.3f}"
        )
        return 0
    print(
        f"{tag}: {('模拟态' if a.state else ('相位' if a.phasor else f'抽头 {a.taps}')) + ('' if a.omega_sigma <= 0 else '+复值')} n={X.shape[0]} 特征维={X.shape[1]} | "
        f"centroid {cent:.3f} | ridge {ridge:.3f} | krr {krr:.3f} | 机会 {chance:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
