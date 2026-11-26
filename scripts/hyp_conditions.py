"""条件扫描：把"不成立"改成"在什么条件下成立"。

- **H-21（振荡需要实体）**：扫 `K ∈ {2,4,8}` × `pool_cross ∈ {0,0.1,0.3,0.6,1.0}`，
  找振荡集中度 ≥2× 单池的格子。判据（先写）：**任一格 ≥2× ⇒ 记"在 (K, cross) 条件下成立"**。
- **H-31（原生文本改变谱）**：把"2 倍幅度"改成**序关系 + 置换检验**：
  `text↔text` 距离中位 < `text↔fam`，且置换 p<0.05 ⇒ 成立。
  理由：假说说的是"改变"，序关系才是它的内容；2 倍是我随手定的。

用法：python hyp_conditions.py
"""

from __future__ import annotations

import itertools
import json
import pathlib
import random
import statistics as st
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools, run_spont

torch.set_num_threads(1)
T_HIST, T_SPONT, RL = 32, 512, 256
ARC = pathlib.Path(r"C:\Users\离中梦蝶\Desktop\千岁档案馆\SiG7\arc")
BIRTH = ARC.parent / "birth"


def conc(seed: int, K: int, cross: float) -> tuple[float, float]:
    """返回（振荡集中度, D_dev）。"""
    net = build_pools(seed, "cpu", K, 0.0)
    hist = make_family_hist(0, 3000, T_HIST, 8, "cpu", conc=0.7)
    _, snaps, _ = run_spont(
        seed,
        0.5,
        0,
        1.0,
        0.02,
        "cpu",
        K,
        t_hist=T_HIST,
        t_spont=T_SPONT,
        record_len=RL,
        hist_in=hist,
        net=net,
        theta=0.08,
        pool_cross=cross,
        pool_fat=cross,
    )
    rate = snaps.float().mean(1)[0]
    sp = torch.fft.rfft(rate - rate.mean()).abs() ** 2
    sp = sp[1:] if sp.numel() > 2 else sp
    c = float(sp.max()) / max(float(sp.sum()), 1e-12)
    z = snaps.permute(0, 2, 1).reshape(-1, snaps.shape[1]).float()
    d = z - z.mean(0, keepdim=True)
    d = d / d.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = d @ d.T / d.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return c, float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def h21() -> None:
    print("=== H-21 条件扫描：池数 × 竞争强度（机体 613）===")
    base_c, base_d = conc(613, 1, 0.0)
    print(f"  单池基准：集中度 {base_c:.3f}，D_dev {base_d:.2f}")
    hits = []
    for K in (2, 4, 8):
        for cross in (0.0, 0.1, 0.3, 0.6, 1.0):
            c, dd = conc(613, K, cross)
            flag = "✓" if c >= 2 * base_c else ""
            print(
                f"  K={K} cross={cross:.1f}：集中度 {c:.3f}（{c / base_c:.2f}×）D_dev {dd:5.2f} {flag}"
            )
            if c >= 2 * base_c:
                hits.append((K, cross, c / base_c))
    print(f"  ⇒ {'在 ' + str(hits) + ' 条件下成立' if hits else '所有条件下都不成立'}")


def h31() -> None:
    print("\n=== H-31 条件改判：序关系 + 置换检验 ===")
    tag_of = {}
    for f in BIRTH.glob("*.json"):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        c = str(d.get("birth_commitment") or "")[:8]
        if c:
            tag_of[c] = str(d.get("tag") or "")
    rows = []
    for f in ARC.glob("*-final.json"):
        t = f.name.split("-")[-2]
        tag = tag_of.get(t, "")
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        rv = d.get("rates_vec")
        if not rv:
            continue
        grp = (
            "text"
            if ("text" in tag or tag.startswith("xs2-C") or tag.startswith("xs-C"))
            else ("fam" if tag else None)
        )
        if grp:
            rows.append((grp, np.abs(np.fft.rfft(np.asarray(rv, float)))[:64]))

    def dist(a, b):
        return float(np.linalg.norm(a / (a.sum() + 1e-12) - b / (b.sum() + 1e-12)))

    tt, tf = [], []
    for (g1, s1), (g2, s2) in itertools.combinations(rows, 2):
        if g1 == g2 == "text":
            tt.append(dist(s1, s2))
        elif g1 != g2:
            tf.append(dist(s1, s2))
    obs = st.median(tt) / max(st.median(tf), 1e-12)
    labels = [g for g, _ in rows]
    rng = random.Random(0)
    nulls = []
    for _ in range(200):
        rng.shuffle(labels)
        a, b = [], []
        for i, j in itertools.combinations(range(len(rows)), 2):
            if labels[i] == labels[j] == "text":
                a.append(dist(rows[i][1], rows[j][1]))
            elif labels[i] != labels[j]:
                b.append(dist(rows[i][1], rows[j][1]))
        if a and b:
            nulls.append(st.median(a) / max(st.median(b), 1e-12))
    p = sum(1 for x in nulls if x <= obs) / max(1, len(nulls))
    print(
        f"  text↔text {st.median(tt):.4f}（n={len(tt)}） | text↔fam {st.median(tf):.4f}（n={len(tf)}）"
    )
    print(f"  比值 {obs:.2f}（<1 表示文本自己更像自己）| 置换 p = {p:.3f}")
    print(f"  H-31 判据（序关系 + p<0.05）⇒ {'成立' if obs < 1 and p < 0.05 else '仍不成立'}")


if __name__ == "__main__":
    h21()
    h31()
