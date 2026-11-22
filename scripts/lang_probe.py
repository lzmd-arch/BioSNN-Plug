"""语言探针 L-1/L-2：她的状态里有没有世界，世界走了还记不记得。

预注册：`research/sel/prereg-language-l1-2026-11-23.md`（判据写于跑之前）。

用法（冒烟）：
    python scripts/lang_probe.py --quick
完整：
    python scripts/lang_probe.py --epochs 30 --delays 64,256,512,1024,2048

**世界是外生的**：族序列由固定种子随机抽，与她的状态无关（不用 `--world-choice`）。
**读数窗口在输入停止之后**：`t_spont` 就是"世界走了多少步才去看"。
"""

from __future__ import annotations

# ruff: noqa: N806, N803
import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from scripts.m6_pools import T_LATE, build_pools, pool_rates, run_spont
from scripts.m7_history import T_HIST

N_SYM = 8


def fam_hist(fams: np.ndarray, seed: int, T: int, conc: float) -> np.ndarray:
    """每道按自己的族抽 token。族 k 占 conc，其余均分（与 `hist_families` 同口径）。"""
    rng = np.random.default_rng(int(seed))
    rows = []
    for f in fams:
        p = np.full(N_SYM, (1.0 - conc) / (N_SYM - 1))
        p[int(f)] = conc
        rows.append(rng.choice(N_SYM, size=T, p=p))
    return np.stack(rows)


def participation(snaps: torch.Tensor, blocks: int = 4) -> np.ndarray:
    """窗内的时间维度核秩 D（与她报的 D 同口径：对**子窗均值**求参与比）。

    `snaps (B,N,T)` → 每道切成 `blocks` 个子窗、每神经元取均值 → `(N,blocks)`
    → Gram 的参与比 ∈ [1, blocks]。
    """
    B, Nn, T = snaps.shape
    sub = T // blocks
    x = snaps[:, :, : sub * blocks].reshape(B, Nn, blocks, sub).mean(dim=3)  # (B,N,blocks)
    out = []
    for b in range(B):
        z = x[b]
        G = z.T @ z / Nn
        ev = torch.linalg.svdvals(G).clamp(min=0)
        out.append(float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24)))
    return np.asarray(out)


def fit_acc(X: np.ndarray, y: np.ndarray, folds: int = 6, lam: float = 1.0) -> float:
    """**LDA**（共享协方差 + 岭）——按时间块切六折，返回准确率。

    AMEND-2（2026-11-23）：原写"岭回归 one-hot"，但 LP-0 自检暴露它不是一致分类器：
    一维特征、8 个分隔良好的类，one-hot 最小二乘给出的 8 条仿射函数在数据范围内
    只有两端能赢（实测 0.25，而理论可解）。改成 LDA：闭式、无调参、一维时等价于
    最近类心，多维时用伍德伯里恒等式避免求 d×d 逆（d=1024 > n）。
    """
    n = X.shape[0]
    C = int(y.max()) + 1
    correct = 0
    for f in range(folds):
        lo = f * n // folds
        hi = (f + 1) * n // folds
        tr = np.ones(n, dtype=bool)
        tr[lo:hi] = False
        # **标准化只用训练折**
        mu, sd = X[tr].mean(0), X[tr].std(0).clip(min=1e-9)
        Ztr = (X[tr] - mu) / sd
        Zte = (X[lo:hi] - mu) / sd
        ytr = y[tr]
        mus = np.stack([Ztr[ytr == c].mean(0) for c in range(C)])
        Zc = Ztr - mus[ytr]
        m, d = Zc.shape
        V = Zte[:, None, :] - mus[None, :, :]  # (n_te, C, d)
        if d <= m:
            S = Zc.T @ Zc / m + lam * np.eye(d)
            Sinv = np.linalg.inv(S)
            dist = np.einsum("tcd,de,tce->tc", V, Sinv, V)
        else:
            A = Zc / np.sqrt(m)
            K = A @ A.T + lam * np.eye(m)
            Kinv = np.linalg.inv(K)
            Av = np.einsum("md,tcd->tmc", A, V)  # (n_te, m, C)
            q = np.einsum("tmc,mk,tkc->tc", Av, Kinv, Av)
            dist = ((V**2).sum(-1) - q) / lam
        pred = np.argmin(dist, axis=1)
        correct += int((pred == y[lo:hi]).sum())
    return correct / n


def null95(X: np.ndarray, y: np.ndarray, n_perm: int, seed: int) -> tuple[float, float]:
    g = np.random.default_rng(seed)
    accs = []
    for _ in range(n_perm):
        accs.append(fit_acc(X, g.permutation(y)))
    accs = np.asarray(accs)
    return float(np.percentile(accs, 95)), float(accs.mean())


def collect(
    delay: int,
    arm: str,
    seed: int,
    epochs: int,
    batch: int,
    conc: float,
    dev: str,
    verbose: bool = True,
    adapt_base: float = 0.0,
):
    """跑一条延迟曲线的一个点；返回特征、标签、知觉。"""
    net = build_pools(seed, dev, 4, 0.0)
    pid = net[3]
    sched = np.random.default_rng(seed * 7919 + delay).integers(0, N_SYM, size=(epochs, batch))
    v = None
    X6, XN, Per, Y, fires = [], [], [], [], []
    t0 = time.perf_counter()
    for e in range(epochs):
        h = fam_hist(sched[e], seed * 104729 + e * 17 + delay, T_HIST, conc)
        hist = torch.from_numpy(h).to(dev)
        out = run_spont(
            seed,
            0.5,
            0,
            1.0,
            0.02,
            dev,
            4,
            t_hist=T_HIST,
            t_spont=delay,
            record_len=T_LATE,
            hist_in=hist,
            net=net,
            theta=0.5,
            g_local=0.3083,
            g_field=0.2524,
            field_radius=7.68,
            inh_frac=0.0,
            hetero_tau=0.0,
            stdp=0.0,
            field_modes=1,
            field_mode_gain=1.0,
            slow_frac=0.0,
            eta_gain=-1.0,
            # **C 臂用 `v_start`（输入期的初值），不是 `v0`**（输入期之后的覆盖）。
            # `v0` 会把本纪元的输入整个丢掉——第一次跑就是那么错的（见 AMEND-3）。
            v_start=(v if arm.startswith("C") else None),
            adapt_base=float(adapt_base),
            return_state=True,
        )
        r, _s, _early, v_new = out
        _s = _s
        if arm == "C":
            v = v_new
        rr = r.detach().float().cpu()
        pr = pool_rates(rr.to(dev), pid, 4).cpu().numpy()
        D = participation(_s.detach().float().cpu()) if _s is not None else np.ones(len(pr))
        X6.append(np.c_[pr, rr.mean(1).numpy(), D])
        XN.append(rr.numpy())
        Per.append(h.mean(axis=1) / 7.0)
        Y.append(sched[e])
        fires.append(float(rr.mean()))
        if verbose and (e + 1) % 10 == 0:
            print(
                f"    epoch {e + 1}/{epochs}  {time.perf_counter() - t0:.0f}s  发放 {np.mean(fires):.4f}"
            )
    return (
        np.concatenate(X6),
        np.concatenate(XN),
        np.concatenate(Per)[:, None],
        np.concatenate(Y),
        float(np.mean(fires)),
        time.perf_counter() - t0,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=900)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8, help="并行的道数（每道独立经历）")
    ap.add_argument("--conc", type=float, default=0.7)
    ap.add_argument("--delays", type=str, default="64,256,512,1024,2048")
    ap.add_argument("--arms", type=str, default="C,R", help="C=携带末态，R=每纪元重置")
    ap.add_argument("--perm", type=int, default=100)
    ap.add_argument(
        "--adapt-base", type=float, default=0.0, help="自适应基线的 κ（B 方案）；0 = 关"
    )
    ap.add_argument("--quick", action="store_true", help="2 纪元 × 1 档，只验管线")
    ap.add_argument("--out", type=str, default="sweep_results/lang_probe")
    a = ap.parse_args()
    if a.quick:
        a.epochs, a.delays, a.arms, a.perm = 2, "64", "C", 20
    delays = [int(x) for x in a.delays.split(",")]
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备 {dev}  每档 {a.epochs} 纪元 × {a.batch} 道 = {a.epochs * a.batch} 样本")

    rows = []
    for arm in arms:
        for delay in delays:
            print(f"[{arm}] t_spont={delay}")
            X6, XN, Per, Y, fire, secs = collect(
                delay, arm, a.seed, a.epochs, a.batch, a.conc, dev, adapt_base=a.adapt_base
            )
            # ---- LP-0 仪器自检：知觉必须解得出，随机特征必须在瞎猜 ----
            acc_per = fit_acc(Per, Y)
            g = np.random.default_rng(a.seed + 5)
            acc_rand = fit_acc(g.normal(size=(len(Y), 16)), Y)
            n95_6, nmean_6 = null95(X6, Y, a.perm, a.seed + 11)
            n95_N, nmean_N = null95(XN, Y, a.perm, a.seed + 13)
            acc6 = fit_acc(X6, Y)
            accN = fit_acc(XN, Y)
            row = {
                "arm": arm,
                "adapt_base": a.adapt_base,
                "delay": delay,
                "n": len(Y),
                "fire": round(fire, 5),
                "secs": round(secs, 1),
                "percept_acc": round(acc_per, 4),
                "random_acc": round(acc_rand, 4),
                "acc6": round(acc6, 4),
                "null95_6": round(n95_6, 4),
                "nullmean_6": round(nmean_6, 4),
                "accN": round(accN, 4),
                "null95_N": round(n95_N, 4),
                "nullmean_N": round(nmean_N, 4),
            }
            rows.append(row)
            print(
                f"  知觉 {acc_per:.3f}（须 ≥0.95）｜随机 {acc_rand:.3f}（须 ≈0.125）｜"
                f"6维 {acc6:.3f} vs 零95 {n95_6:.3f}｜1024维 {accN:.3f} vs 零95 {n95_N:.3f}"
            )
            if fire < 0.005 or fire > 0.35:
                print(f"  ⚠ 工作点异常：平均发放 {fire:.4f}，读数无意义（LP-0 不过）")

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "quick" if a.quick else f"seed{a.seed}"
    (out / f"{tag}.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    print(f"→ {out / (tag + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
