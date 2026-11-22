"""果蝇式「度 × 权重」耦合的对照（FLY-1..FLY-5）。

预注册：`research/sel/prereg-fly-informed-v1.md`

**不改 `build_pools`**：本脚本在原地复刻它的 RNG 顺序，因此 `deg=8 / 权重=均匀`
那一臂与 `build_pools(seed, dev, 4, 0.0)` **逐位相同**（用来做对照）。

用法：
    python scripts/fly_topology_probe.py --net-seed 613
    python scripts/fly_topology_probe.py --arms U8,L8,U16,U32,U64,M64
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
from scripts.lyapunov import _twin
from scripts.m6_pools import RAD, L, N, V, pool_id, run_spont


def _eff_rank(gram: torch.Tensor) -> float:
    ev = torch.linalg.eigvalsh(gram).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def build(
    seed: int,
    dev: str,
    deg: int = 8,
    dist: str = "uniform",
    sigma: float = 0.8,
    k: int = 4,
    mix: bool = False,
    mix_median: float = 8.0,
    mix_max: int = 64,
    arc: pathlib.Path | None = None,
    gain: float = 1.0,
):
    """复刻 `build_pools(K=K, beta=0, p_long=0)` 的 RNG 顺序，把度与权重形状参数化。

    `deg` 是每个神经元的入度（`mix=True` 时是**上限**，实际度逐神经元不同）。
    权重**每行仍归一化到 1.2**：改的是**分布**，不是总驱动。
    """
    gen = torch.Generator().manual_seed(seed)
    idx = torch.arange(N)
    x = (idx % L).float().to(dev)
    y = (idx // L).float().to(dev)
    ax = torch.arange(-RAD, RAD + 1).float()
    ox, oy = torch.meshgrid(ax, ax, indexing="ij")
    ox, oy = ox.reshape(-1).to(dev), oy.reshape(-1).to(dev)
    C = ox.numel()
    cx = (x.unsqueeze(1) + ox.unsqueeze(0)) % L
    cy = (y.unsqueeze(1) + oy.unsqueeze(0)) % L
    d = torch.sqrt((ox.unsqueeze(0) ** 2 + oy.unsqueeze(0) ** 2).expand(N, C))
    w = torch.exp(-d / 4.0)
    w[:, (ox == 0) & (oy == 0)] = 0.0
    score = w * (1.0 + 0.5 * torch.rand(N, C, generator=gen).to(dev))
    lin = (cy * L + cx).long()
    pid = pool_id(dev, k)
    idx_top = score.topk(deg, dim=1).indices
    pre = lin.gather(1, idx_top)

    # 逐神经元度（混合臂）：对数正态，中位 mix_median，夹到 [2, deg]
    if mix:
        z = torch.randn(N, generator=gen).to(dev) * 0.8
        di = (mix_median * torch.exp(z)).round().clamp(2, deg).long()
    else:
        di = torch.full((N,), deg, dtype=torch.long, device=dev)

    if dist == "uniform":
        wrec = torch.rand(N, deg, generator=gen).to(dev)
    elif dist == "lognormal":
        wrec = torch.exp(torch.randn(N, deg, generator=gen).to(dev) * sigma)
    else:
        raise SystemExit(f"未知权重分布 {dist}")

    if mix:
        rank = torch.arange(deg, device=dev).unsqueeze(0)
        keep = rank < di.unsqueeze(1)
        wrec = torch.where(keep, wrec, torch.zeros_like(wrec))
        # 被裁掉的列：源指向自己（权重为 0，不发生作用）
        pre = torch.where(keep, pre, idx.to(dev).unsqueeze(1).expand(N, deg))

    wrec = wrec * (1.2 * float(gain) / wrec.sum(1, keepdim=True).clamp(min=1e-12))
    w_in = (torch.randn(V, N, generator=gen) / N**0.5).to(dev)
    if arc is not None:
        # **用她真实的输入权重**（只换接线与循环权重形状）——与
        # `design-fly-informed-snn.md` §三 的那次测量同口径。RNG 顺序不变，
        # 所以 pre / wrec 与不给 --arc 时逐位相同。
        d = json.loads(arc.read_text(encoding="utf-8"))
        body = d.get("body") or {}
        if not body.get("archived"):
            raise SystemExit(f"{arc.name} 没有机体")
        w_in = torch.tensor(body["w_in"], dtype=torch.float32).reshape(V, N).to(dev)
    return w_in, pre, wrec, pid


def measure(
    net_seed: int,
    net,
    dev: str,
    families: int,
    t: int,
    t_hist: int,
    conc: float,
    scale: float,
    g_local: float,
    g_field: float | None,
    fam_seed: int = 1000,
) -> tuple[float, list[float]]:
    """返回 (核的有效秩, 每族均值发放率)。"""
    kw: dict = {
        "g_local": float(g_local),
        "field_radius": 8.0,
        "inh_frac": 0.0,
        "hetero_tau": 0.0,
        "ref_mode": 0,
        "thr_gain": 0.3,
        "thr_decay": 0.9,
        "stdp": 0.0,
        "field_modes": 1,
        "field_mode_gain": 1.0,
        "slow_frac": 0.0,
        "slow_tau": 500.0,
        "slow_isolated": 0,
        "slow_bias": 0.0,
        "eta_gain": -1.0,
    }
    if g_field is not None:
        kw["g_field"] = float(g_field)

    feats = []
    for fam in range(families):
        hist = make_family_hist(fam % 8, fam_seed + fam, t_hist, 4, dev, conc=conc)
        rates, _snaps, _ = run_spont(
            net_seed,
            0.5,
            0,
            float(scale),
            0.02,
            dev,
            4,
            t_hist=t_hist,
            t_spont=t,
            record_len=128,
            hist_in=hist,
            net=net,
            **kw,
        )
        feats.append(rates.mean(dim=0))
    r_feats = torch.stack(feats)
    rn = r_feats / r_feats.norm(dim=1, keepdim=True).clamp(min=1e-24)
    gram = rn @ rn.T
    return _eff_rank(gram), [float(r.mean()) for r in feats]


def lyap(
    net_seed: int,
    net,
    dev: str,
    t: int,
    dirs: int,
    g_local: float,
    g_field: float | None,
) -> float:
    kw: dict = {"g_local": float(g_local), "inh_frac": 0.0}
    if g_field is not None:
        kw["g_field"] = float(g_field)
    v0 = torch.zeros((1, N), device=dev)
    vals = []
    for k in range(dirs):
        g = torch.Generator().manual_seed(9000 + k)
        u = torch.randn((1, N), generator=g, device=dev)
        u = u / u.norm()
        dist, _fire = _twin(net_seed, net, N, 11, t, dev, v0, u * 1e-3, kw, 1.0)
        if dist > 0.0:
            vals.append(dist)
    if not vals:
        return float("nan")
    vals.sort()
    med = vals[len(vals) // 2]
    return float(torch.log(torch.tensor(med / 1e-3)).item() / t)


ARMS = {
    "ORIG": {},  # 只在与 --arc 同用时有效：**她档案里的原样机体**（复现既有数字）
    "U8": {"deg": 8, "dist": "uniform"},
    "L8": {"deg": 8, "dist": "lognormal"},
    "U16": {"deg": 16, "dist": "uniform"},
    "L16": {"deg": 16, "dist": "lognormal"},
    "U32": {"deg": 32, "dist": "uniform"},
    "L32": {"deg": 32, "dist": "lognormal"},
    "U64": {"deg": 64, "dist": "uniform"},
    "L64": {"deg": 64, "dist": "lognormal"},
    "M64": {"deg": 64, "dist": "lognormal", "mix": True},
}


AP_DEFAULT = ",".join(ARMS)


def _solve_gain(evaluate, target: float, tol: float, steps: int):
    """二分 wrec 增益，直到实测发放落在 target ± tol。

    `evaluate(g)` 返回 `(net, rank, fires)`。**只做测量，不做插值**（FLY-13）。
    返回 `(g, net, rank, fires, hit)`；打不到靶时 `hit=False`。
    """
    got: dict = {}

    def ev(g):
        if g not in got:
            got[g] = evaluate(g)
        return got[g]

    def med(fires):
        v = sorted(fires)
        return v[len(v) // 2]

    g = 1.0
    net, rank, fires = ev(g)
    if abs(med(fires) - target) <= tol:
        return g, net, rank, fires, True
    # 用幂律猜第二个点（发放对增益是次线性的）
    g2 = min(max(g * (target / max(med(fires), 1e-9)) ** 0.6, 0.2), 8.0)
    net, rank, fires = ev(g2)
    if abs(med(fires) - target) <= tol:
        return g2, net, rank, fires, True
    lo, hi = (g, g2) if med(got[g][2]) < target else (g2, g)
    for _ in range(steps):
        g3 = 0.5 * (lo + hi)
        net, rank, fires = ev(g3)
        if abs(med(fires) - target) <= tol:
            return g3, net, rank, fires, True
        if med(fires) < target:
            lo = g3
        else:
            hi = g3
    return g3, net, rank, fires, False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--net-seed", type=int, default=613)
    ap.add_argument(
        "--arc",
        type=pathlib.Path,
        default=None,
        help="给一份档案 ⇒ 用她**真实的 w_in**，只换接线与循环权重形状",
    )
    ap.add_argument("--arms", type=str, default=AP_DEFAULT)
    ap.add_argument("--families", type=int, default=8)
    ap.add_argument("--t", type=int, default=512)
    ap.add_argument("--t-hist", type=int, default=512)
    ap.add_argument("--conc", type=float, default=1.0)  # 与设计文档 §三 同口径（1.0 = 纯 one-hot）
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--g-local", type=float, default=1.0)
    ap.add_argument("--g-field", type=float, default=None)
    ap.add_argument("--lyap-t", type=int, default=64)
    ap.add_argument("--lyap-dirs", type=int, default=4)
    ap.add_argument(
        "--fam-seed",
        type=int,
        default=1000,
        help="输入族的抽样基种子（1000 + fam）；换它 = 重抽一批世界，量秩的抽样噪声",
    )
    ap.add_argument(
        "--wrec-gain",
        type=float,
        default=1.0,
        help="把 wrec 的行和从 1.2 乘这个增益（AMEND-2：分离度与发放）",
    )
    ap.add_argument(
        "--target-fire",
        type=float,
        default=None,
        help="AMEND-9：二分 wrec 增益把实测发放打到这个靶值，再读秩（None = 不二分）",
    )
    ap.add_argument("--fire-tol", type=float, default=0.002, help="发放匹配容差")
    ap.add_argument("--bisect-steps", type=int, default=6, help="二分最多再走几步")
    ap.add_argument("--no-lyap", action="store_true")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    a = ap.parse_args()

    dev = "cpu"
    names = [s.strip() for s in a.arms.split(",") if s.strip()]
    if a.arc is not None and a.arms == AP_DEFAULT and "ORIG" not in names:
        names = ["ORIG", *names]
    rows = []
    print(
        f"对照 {a.net_seed}｜族 {a.families}｜t={a.t}｜conc={a.conc}"
        f"｜gl={a.g_local}｜场 {a.g_field}"
    )
    if a.arc is not None:
        _d = json.loads(a.arc.read_text(encoding="utf-8"))
        print(
            f"机体：{a.arc.name}｜epochs_lived={_d.get('epochs_lived')}"
            f"｜wrec_mean={(_d.get('body') or {}).get('wrec_mean')}"
        )
    head = (
        f"{'臂':>4} | {'秩':>6} | {'λ':>9} | {'发放中位':>9} | {'发放范围':>18} | {'CV':>5} | 说明"
    )
    print(head)
    u8_rank = None
    for nm in names:
        cfg = ARMS[nm]

        def _mk(gain_val, _cfg=cfg, _nm=nm):
            if _nm == "ORIG":
                if a.arc is None:
                    raise SystemExit("ORIG 臂需要 --arc")
                _d = json.loads(a.arc.read_text(encoding="utf-8"))["body"]
                _n, _deg = int(_d["n"]), int(_d["deg"])
                return (
                    torch.tensor(_d["w_in"], dtype=torch.float32).reshape(V, N),
                    torch.tensor(_d["pre"], dtype=torch.long).reshape(N, _deg),
                    torch.tensor(_d["wrec"], dtype=torch.float32).reshape(N, _deg),
                    pool_id(dev, 4),
                )
            return build(a.net_seed, dev, arc=a.arc, gain=gain_val, **_cfg)

        def _eval(gain_val):
            n_ = _mk(gain_val)
            r_, f_ = measure(
                a.net_seed,
                n_,
                dev,
                a.families,
                a.t,
                a.t_hist,
                a.conc,
                a.scale,
                a.g_local,
                a.g_field,
                a.fam_seed,
            )
            return n_, r_, f_

        hit = True
        if a.target_fire is not None and nm != "ORIG":
            g_used, net, r, fr, hit = _solve_gain(
                _eval, float(a.target_fire), float(a.fire_tol), int(a.bisect_steps)
            )
        else:
            g_used = a.wrec_gain
            net, r, fr = _eval(a.wrec_gain)
        wrec = net[2]
        if nm == "U8":
            u8_rank = r
        lam = (
            float("nan")
            if a.no_lyap
            else lyap(a.net_seed, net, dev, a.lyap_t, a.lyap_dirs, a.g_local, a.g_field)
        )
        fr_s = sorted(fr)
        med = fr_s[len(fr_s) // 2]
        cv = float(wrec.std(dim=1).mean() / wrec.mean(dim=1).mean())
        note = "" if 0.01 <= med <= 0.25 else "不可判（发放出带）"
        rows.append(
            {
                "arm": nm,
                "cfg": cfg,
                "rank": r,
                "lam": lam,
                "fire_med": med,
                "fire_min": min(fr),
                "fire_max": max(fr),
                "wrec_cv": cv,
                "gain_used": g_used,
                "fire_hit": hit,
                "note": note,
            }
        )
        print(
            f"{nm:>4} | {r:6.2f} | {lam:9.4f} | {med:9.4f} | "
            f"{min(fr):8.4f}-{max(fr):8.4f} | {cv:5.2f} | g={g_used:.3g} | {note}"
        )

    # ---- 判据读数（预注册 §四）----
    print()
    if u8_rank is not None:
        print(
            f"FLY-0 对照复现：U8 秩 {u8_rank:.2f}（预注册基准 3.69，差 {abs(u8_rank - 3.69):.2f}）"
        )
    by = {x["arm"]: x for x in rows}
    for d in (16, 32, 64):
        u, lk = f"U{d}", f"L{d}"
        if u in by and lk in by:
            print(f"FLY-1 delta_w({d}) = {by[lk]['rank'] - by[u]['rank']:+.2f}")
    us = [by[f"U{d}"]["rank"] for d in (8, 16, 32, 64) if f"U{d}" in by]
    if len(us) >= 2:
        curve = ", ".join(f"{v:.2f}" for v in us)
        print(f"FLY-3 均匀臂曲线 [{curve}]（U8 到最大：{us[-1] - us[0]:+.2f}）")

    tag = a.arc.stem.split("-")[0] if a.arc is not None else f"seed{a.net_seed}"
    out = a.out or pathlib.Path("sweep_results/fly_topology") / f"arms_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    work = {k: v for k, v in vars(a).items() if k != "out"}
    work["out"] = str(out)
    out.write_text(
        json.dumps(
            {"net_seed": a.net_seed, "work": work, "rows": rows},
            ensure_ascii=False,
            indent=1,
            default=str,
        ),
        encoding="utf-8",
        newline="\n",
    )
    print(f"\n已写 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
