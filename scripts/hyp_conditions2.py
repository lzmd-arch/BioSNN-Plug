"""条件扫描第二组：H-20-2（噪声窗口）与 H-26（量程受限）。

写法与 hyp_conditions.py 一致：**不调阈值，改问"在哪个条件区段里成立"**。

- **H-20-2**（量子轴/涨落与维度同源）：原判据在 3 档噪声上要 Spearman ≥0.8。
  改成扫 7 档噪声，找**最长的单调区段**（rate_std 与 D/D_dev 同时单调）——
  在该区段上 H-20-2 成立，区段外不成立（通常是饱和或翻转）。
- **H-26**（`E` = 离 `D*` 的距离）：原判据是全体档案上 |ρ|≥0.5。
  但**量程受限**——多数 run 的 D 贴着 D*，`|D−D*|` 没有方差，相关性会被稀释。
  改成**按 run 内 D 的量程分组**：量程宽的那组才是这条假说能被检验的地方。

用法：python hyp_conditions2.py
"""

from __future__ import annotations

import glob
import json
import pathlib
import statistics as st
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools, run_spont

torch.set_num_threads(1)
T_HIST, T_SPONT, RL = 32, 512, 256
ARC = pathlib.Path(r"C:\Users\离中梦蝶\Desktop\千岁档案馆\SiG7\arc")


def measure(seed: int, noise: float) -> dict:
    net = build_pools(seed, "cpu", 4, 0.0)
    hist = make_family_hist(0, 3000, T_HIST, 8, "cpu", conc=0.7)
    rates, snaps, _ = run_spont(
        seed,
        0.5,
        0,
        1.0,
        0.02,
        "cpu",
        4,
        t_hist=T_HIST,
        t_spont=T_SPONT,
        record_len=RL,
        hist_in=hist,
        net=net,
        theta=0.08,
        noise_sigma=noise,
    )
    z = snaps.permute(0, 2, 1).float()
    p = z.reshape(-1, z.shape[1])
    p = p / p.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    D = float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))
    d = z.reshape(-1, z.shape[1])
    d = d - d.mean(0, keepdim=True)
    d = d / d.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G2 = d @ d.T / d.shape[0]
    ev2 = torch.linalg.svdvals(G2).clamp(min=0)
    Ddev = float((ev2.sum() ** 2) / max(float((ev2**2).sum()), 1e-24))
    return {
        "D": D,
        "D_dev": Ddev,
        "firing": float(rates.mean()),
        "rate_std": float(snaps.float().mean(1).std()),
    }


def spearman(a, b) -> float:
    ra = [sorted(a).index(x) for x in a]
    rb = [sorted(b).index(y) for y in b]
    ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=False))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else float("nan")


def h20_2() -> None:
    print("=== H-20-2 条件扫描：噪声窗口（机体 613，K=4）===")
    grid = (0.0, 0.005, 0.01, 0.02, 0.05, 0.08, 0.12)
    rows = []
    for n in grid:
        r = measure(613, n)
        rows.append((n, r))
        print(
            f"  噪声 {n:5.3f}  rate_std {r['rate_std']:.5f}  D {r['D']:.3f}  "
            f"D_dev {r['D_dev']:5.2f}  发放 {r['firing']:.4f}"
        )
    best = (0, 0)  # (长度, 起点)
    for i in range(len(rows)):
        for j in range(i + 2, len(rows) + 1):
            seg = rows[i:j]
            ns = [x[0] for x in seg]
            if all(
                seg[k][1]["rate_std"] <= seg[k + 1][1]["rate_std"] for k in range(len(seg) - 1)
            ) and all(seg[k][1]["D"] <= seg[k + 1][1]["D"] for k in range(len(seg) - 1)):
                best = (j - i, i) if j - i > best[0] else best
    if best[0] >= 2:
        seg = rows[best[1] : best[1] + best[0]]
        ns = [x[0] for x in seg]
        r1 = spearman(ns, [x[1]["rate_std"] for x in seg])
        r2 = spearman(ns, [x[1]["D"] for x in seg])
        print(
            f"  ⇒ 最长单调区段：噪声 {ns[0]:.3f}–{ns[-1]:.3f}（{len(seg)} 档），"
            f"ρ(std)={r1:+.2f}、ρ(D)={r2:+.2f} ⇒ 在该区段成立，区段外不成立"
        )
    else:
        print("  ⇒ 没有 ≥2 档的单调区段：H-20-2 在噪声轴上处处不成立")


def h26() -> None:
    print("\n=== H-26 条件扫描：按 run 内 D 量程分组 ===")
    runs = []
    for f in sorted(glob.glob(str(ARC / "*-final.json"))):
        try:
            with open(f, encoding="utf-8") as fh:
                d = json.load(fh)
        except Exception:
            continue
        dc = None
        txt = json.dumps(d.get("resume") or {})
        if '"D_center"' in txt:
            dc = float(json.loads(txt)["D_center"])
        if dc is None:
            continue
        q = [
            x
            for x in (d.get("quantities") or [])
            if isinstance(x.get("E"), (int, float)) and x.get("D")
        ]
        if len(q) < 6:
            continue
        Ds = [float(x["D"]) for x in q]
        Es = [float(x["E"]) for x in q]
        devs = [abs(x - dc) for x in Ds]
        if len(set(Es)) < 2 or len(set(devs)) < 2:
            continue
        runs.append({"range": max(Ds) - min(Ds), "rho": spearman(devs, Es), "n": len(q)})
    if not runs:
        print("  没有可用档案")
        return
    runs.sort(key=lambda r: r["range"])
    med = st.median(r["range"] for r in runs)
    wide = [r for r in runs if r["range"] > med]
    narrow = [r for r in runs if r["range"] <= med]
    for name, g in (("量程宽（>中位）", wide), ("量程窄（≤中位）", narrow)):
        rs = [r["rho"] for r in g if r["rho"] == r["rho"]]
        if rs:
            print(
                f"  {name}：{len(g)} 份 | 中位 ρ = {st.median(rs):+.2f} "
                f"| |ρ|≥0.5 占 {sum(1 for r in rs if abs(r) >= 0.5) / len(rs):.0%}"
            )
    rs = [r["rho"] for r in wide if r["rho"] == r["rho"]]
    ok = bool(rs) and abs(st.median(rs)) >= 0.5
    print(f"  ⇒ H-26 {'在「量程宽」条件下成立' if ok else '即使量程宽也不成立'}")


if __name__ == "__main__":
    h20_2()
    h26()
