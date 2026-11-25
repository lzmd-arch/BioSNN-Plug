"""能力读数：她的发放里"世界"可不可分（8 族，留一法最近质心）。

与 `kernel_rank.py` 不同——那个量的是**核的结构**（秩、相似度）；这个问的是
**能不能用**：给一份发放向量，能不能判出它来自哪个世界。两者不互为充分条件。

用法：
    python scripts/capability_probe.py --arc <final.json> [--theta 0.08] [--trials 20]

判读：8 族的机会水平是 12.5%。20 试次/族（共 160）时二项标准误约 2.6pp，
但同族样本相关，**真实标准误更大**；跨臂比较要用同一批试次。
本脚本只报数，不设通过线（通过线要写进预注册）。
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


def collect(
    net,
    net_seed: int,
    theta: float,
    trials: int,
    t: int,
    same: bool = False,
    scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for fam in range(N_FAM):
        for k in range(trials):
            dom = 0 if same else fam  # 同世界对照：所有"族"用同一个主导符号，只换种子
            hist = make_family_hist(dom, 5000 + fam * 1000 + k, 32, 4, "cpu", conc=0.7)
            rates, _, _ = run_spont(
                net_seed,
                0.5,
                0,
                scale,
                0.02,
                "cpu",
                4,
                t_hist=32,
                t_spont=t,
                record_len=128,
                hist_in=hist,
                net=net,
                theta=theta,
            )
            xs.append(rates.mean(0))
            ys.append(fam)
    return torch.stack(xs), torch.tensor(ys)


def loo_centroid(X: torch.Tensor, y: torch.Tensor, persample: bool = False) -> float:
    """留一法最近质心（标准化后）。质心用其余样本算。

    `persample=True`：先按样本 L2 归一 ⇒ 去掉"整体发放水平"，只留**模式**。
    这是用来分辨"她在读世界"还是"她在读自己有多活跃"的对照。
    """
    if persample:
        X = X / X.norm(dim=1, keepdim=True).clamp(min=1e-9)
    Z = (X - X.mean(0)) / X.std(0).clamp(min=1e-6)
    correct = 0
    for i in range(Z.shape[0]):
        mask = torch.arange(Z.shape[0]) != i
        cents = torch.stack([Z[mask & (y == k)].mean(0) for k in range(N_FAM)])
        pred = int(((Z[i] - cents) ** 2).sum(1).argmin())
        correct += int(pred == int(y[i]))
    return correct / Z.shape[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arc", type=pathlib.Path, required=True)
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--t", type=int, default=512)
    ap.add_argument("--scale", type=float, default=1.0, help="输入尺度（发放匹配对照用）")
    ap.add_argument("--same", action="store_true", help="同世界对照（噪声地板）")
    ap.add_argument(
        "--persample-norm", action="store_true", help="按样本 L2 归一（去掉整体发放水平）"
    )
    a = ap.parse_args()
    net_seed, net = load(a.arc)
    X, y = collect(net, net_seed, a.theta, a.trials, a.t, same=a.same, scale=a.scale)
    acc = loo_centroid(X, y, persample=a.persample_norm)
    import random as _r

    _r.Random(0).shuffle(y_sh := y.tolist())  # 置换对照：标签打乱后应回到机会
    perm_acc = loo_centroid(X, torch.tensor(y_sh), persample=a.persample_norm)
    n = X.shape[0]
    se = (0.125 * 0.875 / n) ** 0.5
    print(
        f"{a.arc.name}: θ={a.theta} 试次/族={a.trials}{' [同世界]' if a.same else ''} "
        f"留一最近质心准确率 = {acc:.3f}（置换对照 {perm_acc:.3f}）"
        f"，平均发放 {float(X.mean()):.4f}"
        f"（机会 0.125，标准误约 {se:.3f}，n={n}）"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
