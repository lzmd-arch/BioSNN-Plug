"""假说判别（批次 H-B）：H-20-1 / H-20-2 / H-26。

- **H-20-1**（底噪是防塌与逃逸的必要条件）：底噪 0 / 0.02 / 0.08 三档。
  判据（先写）：**零底噪时 `D` 或 `D_dev` 低于有底噪的那一档的一半** ⇒ 支持；否则不成立。
- **H-20-2**（量子轴与抗原同源）：同上三档，看"噪声 ↑ ⇒ 涨落 ↑ 且 `D` ↑"。
  判据：两档之间**发放可变性（`rate_std`）与 `D` 同向**，且三档上的 Spearman ≥ 0.8。
- **H-26**（`E` 是"离 `D*` 的距离"）：用现有档案，逐纪元算 `|D − D_center|` 与 `E`。
  判据：**逐 run 的 Spearman 中位 |ρ| ≥ 0.5**（方向照登）。

用法：python hyp_probe_b.py [--arc-root ...]
"""

from __future__ import annotations

import argparse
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


def spec(x: torch.Tensor) -> float:
    s = torch.fft.rfft(x - x.mean()).abs() ** 2
    s = s[1:] if s.numel() > 2 else s
    p = s / s.sum().clamp(min=1e-24)
    return float(-(p * p.clamp(min=1e-24).log()).sum())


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
    dd = z.reshape(-1, z.shape[1])
    dd = dd - dd.mean(0, keepdim=True)
    dd = dd / dd.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G2 = dd @ dd.T / dd.shape[0]
    ev2 = torch.linalg.svdvals(G2).clamp(min=0)
    Ddev = float((ev2.sum() ** 2) / max(float((ev2**2).sum()), 1e-24))
    return {
        "D": D,
        "D_dev": Ddev,
        "firing": float(rates.mean()),
        "rate_std": float(snaps.float().mean(1).std()),
        "spec_ent": spec(snaps.float().mean(1)[0]),
    }


def spearman(a, b) -> float:
    ra = [sorted(a).index(x) for x in a]
    rb = [sorted(b).index(y) for y in b]
    ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=False))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=613)
    ap.add_argument("--arc-root", default=r"C:\Users\离中梦蝶\Desktop\千岁档案馆\SiG7\arc")
    a = ap.parse_args()

    print(f"=== H-20-1 / H-20-2：底噪三档（机体 {a.seed}）===")
    rows = {n: measure(a.seed, n) for n in (0.0, 0.02, 0.08)}
    for n, r in rows.items():
        print(
            f"  底噪 {n:4.2f}  D {r['D']:.3f}  D_dev {r['D_dev']:5.2f}  发放 {r['firing']:.4f}  "
            f"rate_std {r['rate_std']:.4f}  spec_ent {r['spec_ent']:.3f}"
        )
    z, s2 = rows[0.0], rows[0.02]
    ok1 = (z["D"] <= 0.5 * s2["D"]) or (z["D_dev"] <= 0.5 * s2["D_dev"])
    print(
        f"  H-20-1：零底噪 vs 0.02 的 D 比 {z['D'] / max(s2['D'], 1e-9):.2f}、"
        f"D_dev 比 {z['D_dev'] / max(s2['D_dev'], 1e-9):.2f} ⇒ {'支持' if ok1 else '不成立'}"
    )
    ns = [0.0, 0.02, 0.08]
    rho = spearman(ns, [rows[n]["rate_std"] for n in ns])
    rho_D = spearman(ns, [rows[n]["D"] for n in ns])
    print(
        f"  H-20-2：噪声×rate_std 的 ρ={rho:+.2f}、噪声×D 的 ρ={rho_D:+.2f} "
        f"⇒ {'支持' if min(rho, rho_D) >= 0.8 else '不成立'}"
    )

    print("\n=== H-26：E 与 |D − D*| 的相关（现有档案）===")
    rhos = []
    for f in sorted(glob.glob(str(pathlib.Path(a.arc_root) / "*-final.json"))):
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
        Es = [float(x["E"]) for x in q]
        devs = [abs(float(x["D"]) - dc) for x in q]
        if len(set(Es)) < 2 or len(set(devs)) < 2:
            continue
        r = spearman(devs, Es)
        if r == r:
            rhos.append(r)
    if rhos:
        print(
            f"  可用档案 {len(rhos)} 份 | Spearman(|D−D*|, E) 中位 {st.median(rhos):+.2f} "
            f"| 正号比例 {sum(1 for r in rhos if r > 0) / len(rhos):.0%}"
        )
        print(
            f"  H-26 判据（中位 |ρ| ≥ 0.5）⇒ {'支持' if abs(st.median(rhos)) >= 0.5 else '不成立'}"
        )
    else:
        print("  没有可用档案（缺 D_center 或逐纪元 E）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
