"""H-20-4（同一性 = 谱）与 H-20-9（状态海 = 区域/流域）的判别。

设计：把档案按 **net_seed（= 基因组）** 分组；每条命取一个**谱指纹**：
- `rates_vec`（末态逐神经元发放率）归一化后的**功率谱前 64 个频率 bin**（谱指纹）；
- 以及 `mindsea` 的 digest 集合（流域指纹）。

判据（先写，两条独立）：
- **H-20-4**：同基因组配对的谱距离 **小于** 不同基因组配对（Mann-Whitney 单边，p<0.05）；
- **H-20-9**：同基因组配对的 digest 重合率 **高于** 不同基因组（同样检验）。

用法：python hyp_probe_c.py [--arc-root ...]
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import pathlib
import statistics as st
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


def load(arc_dir: pathlib.Path, birth_dir: pathlib.Path) -> list[dict]:
    seed_of = {}
    for f in birth_dir.glob("*.json"):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        c = str(d.get("birth_commitment") or "")[:8]
        if c:
            seed_of[c] = d.get("net_seed")
    out = []
    for f in arc_dir.glob("*-final.json"):
        tag = f.name.split("-")[-2]
        seed = seed_of.get(tag)
        if seed is None:
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        rv = d.get("rates_vec")
        ms = d.get("mindsea")
        digests = set()
        if isinstance(ms, dict):
            if ms.get("digest"):
                digests.add(ms["digest"])
        elif isinstance(ms, list):
            for x in ms:
                if isinstance(x, dict) and x.get("digest"):
                    digests.add(x["digest"])
        if rv:
            out.append(
                {
                    "seed": seed,
                    "spec": np.abs(np.fft.rfft(np.asarray(rv, float)))[:64],
                    "dig": digests,
                }
            )
    return out


def mann_whitney_less(a: list[float], b: list[float]) -> float:
    """单边：a 是否显著小于 b（返回近似 p）。"""
    if not a or not b:
        return float("nan")
    allv = [(x, 0) for x in a] + [(y, 1) for y in b]
    allv.sort()
    ranks = {}
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        i = j + 1
    r1 = sum(ranks[k] for k, (_, g) in enumerate(allv) if g == 0)
    n1, n2 = len(a), len(b)
    u1 = r1 - n1 * (n1 + 1) / 2
    mu = n1 * n2 / 2
    sd = (n1 * n2 * (n1 + n2 + 1) / 12) ** 0.5
    z = (u1 - mu) / sd if sd else 0.0
    # 单边 p（越大越显著）
    from math import erf, sqrt

    p = 0.5 * (1 - erf(abs(z) / sqrt(2)))
    return p if z < 0 else 1 - p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arc-root", default=r"C:\Users\离中梦蝶\Desktop\千岁档案馆\SiG7\arc")
    ap.add_argument("--birth-root", default=r"C:\Users\离中梦蝶\Desktop\千岁档案馆\SiG7\birth")
    a = ap.parse_args()
    rows = load(pathlib.Path(a.arc_root), pathlib.Path(a.birth_root))
    print(f"可用档案 {len(rows)} 份，覆盖 {len(set(r['seed'] for r in rows))} 个基因组")
    within_d, between_d, within_o, between_o = [], [], [], []
    for x, y in itertools.combinations(rows, 2):
        d = float(
            np.linalg.norm(
                x["spec"] / (x["spec"].sum() + 1e-12) - y["spec"] / (y["spec"].sum() + 1e-12)
            )
        )
        if x["dig"] and y["dig"]:
            ov = len(x["dig"] & y["dig"]) / max(1, len(x["dig"] | y["dig"]))
        else:
            ov = None
        if x["seed"] == y["seed"]:
            within_d.append(d)
            if ov is not None:
                within_o.append(ov)
        else:
            between_d.append(d)
            if ov is not None:
                between_o.append(ov)
    print(
        f"谱距离：同基因组 {st.median(within_d):.4f}（n={len(within_d)}） vs "
        f"不同基因组 {st.median(between_d):.4f}（n={len(between_d)}）"
    )
    p = mann_whitney_less(within_d, between_d)
    print(f"  H-20-4：同 < 异 的单边 p = {p:.3f} ⇒ {'支持' if p < 0.05 else '不成立'}")
    if within_o and between_o:
        print(
            f"digest 重合率：同基因组 {st.median(within_o):.3f} vs 不同 {st.median(between_o):.3f}"
        )
        p2 = mann_whitney_less([-v for v in within_o], [-v for v in between_o])
        print(f"  H-20-9：同 > 异 的单边 p = {p2:.3f} ⇒ {'支持' if p2 < 0.05 else '不成立'}")
    else:
        print("  H-20-9：digest 数据不足，未测")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
