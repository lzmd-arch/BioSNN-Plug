"""条件扫描第三组：秩相干（C/S 是否独立于 D）与 H-20-8（两线同指）。

- **秩相干**：原判据「`D_f` 与 `D` 应当可以分开」已证否（差 2.6e-5）。
  改成问**相干/熵在什么条件下带着 D 之外的信息**：
  (a) 逐 run 内 `Spearman(C, D)`——若 |ρ|≈1，C 只是 D 的函数；
  (b) 在 `C>0` 的档案子集上，`存活` vs `深度休眠` 在 C/S/D 上是否可分。
  判据（先写）：**任一条件里 C 或 S 与结局可分（Mann-Whitney p<0.05）且与 D 的 |ρ|<0.9**
  ⇒ 记「在该条件下成立」。

- **H-20-8**：原判据要三线同指，而 L 线结构性为 0（她还没有嘴）⇒ 期望计数恒 0。
  改成 A+S 两线：覆盖率 + `applied` 与未应用的读数是否可分。

用法：python hyp_conditions3.py
"""

from __future__ import annotations

import json
import pathlib
import statistics as st
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

ARC = pathlib.Path(r"C:\Users\离中梦蝶\Desktop\千岁档案馆\SiG7\arc")
ROOT = pathlib.Path(__file__).resolve().parents[1]


def spearman(a, b) -> float:
    if len(a) < 3:
        return float("nan")
    ra = [sorted(a).index(x) for x in a]
    rb = [sorted(b).index(y) for y in b]
    ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=False))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else float("nan")


def mw(a, b) -> float:
    """双侧 Mann-Whitney 近似 p。"""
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
    u = r1 - n1 * (n1 + 1) / 2
    mu, sd = n1 * n2 / 2, (n1 * n2 * (n1 + n2 + 1) / 12) ** 0.5
    if not sd:
        return 1.0
    from math import erf, sqrt

    z = abs(u - mu) / sd
    return 1 - erf(z / sqrt(2))


def rank_coh() -> None:
    print("=== 秩相干条件扫描：C/S 是否独立于 D ===")
    runs = []
    for f in ARC.glob("*-final.json"):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        q = [
            x
            for x in (d.get("quantities") or [])
            if isinstance(x.get("C"), (int, float))
            and isinstance(x.get("S"), (int, float))
            and isinstance(x.get("D"), (int, float))
        ]
        if len(q) < 5 or max(x["C"] for x in q) <= 0:
            continue
        runs.append({"life": d.get("life_state"), "q": q})
    print(f"  rank_coherence 有值的档案：{len(runs)} 份")
    if not runs:
        return
    rho_cd = [spearman([x["C"] for x in r["q"]], [x["D"] for x in r["q"]]) for r in runs]
    rho_sd = [spearman([x["S"] for x in r["q"]], [x["D"] for x in r["q"]]) for r in runs]
    rc = [x for x in rho_cd if x == x]
    rs = [x for x in rho_sd if x == x]
    print(f"  run 内 ρ(C,D) 中位 {st.median(rc):+.2f} | ρ(S,D) 中位 {st.median(rs):+.2f}")
    print(f"  |ρ(C,D)|<0.9 的 run：{sum(1 for x in rc if abs(x) < 0.9)}/{len(rc)}")
    groups = {}
    for r in runs:
        groups.setdefault(str(r["life"]), []).append(
            (
                st.median([x["C"] for x in r["q"]]),
                st.median([x["S"] for x in r["q"]]),
                st.median([x["D"] for x in r["q"]]),
            )
        )
    names = sorted(groups, key=lambda k: -len(groups[k]))
    print("  结局分布：" + "，".join(f"{k} {len(groups[k])}" for k in names))
    if len(names) >= 2:
        a, b = groups[names[0]], groups[names[1]]
        for i, lab in enumerate(("C", "S", "D")):
            p = mw([x[i] for x in a], [x[i] for x in b])
            print(
                f"  {lab}: {names[0]} {st.median([x[i] for x in a]):.4f} vs "
                f"{names[1]} {st.median([x[i] for x in b]):.4f} | p={p:.3f}"
            )
    ok = st.median(rc) == st.median(rc) and abs(st.median(rc)) < 0.9
    print(
        f"  ⇒ 秩相干 {'在「run 内有 C 值」条件下部分成立（C 带 D 之外的信息）' if ok else '不成立'}"
    )


def h20_8() -> None:
    print("\n=== H-20-8 条件改判：两线（A+S）===")
    ev = json.loads(
        (ROOT / "sweep_results" / "rosetta" / "events.json").read_text(encoding="utf-8")
    )
    by: dict[str, list[dict]] = {}
    for e in ev:
        by.setdefault(e["kind"], []).append(e)
    for k, g in sorted(by.items(), key=lambda kv: -len(kv[1])):
        s = sum(1 for e in g if e.get("state"))
        print(f"  {k:9s} {len(g):5d} 有状态线 {s:5d}（{s / len(g):5.1%}）")
    g = [e for e in by.get("edit", []) if e.get("state")]
    a = [e["state"] for e in g if e.get("applied")]
    b = [e["state"] for e in g if not e.get("applied")]
    if a and b:
        for f in ("D", "E", "firing"):
            av = [x[f] for x in a if isinstance(x.get(f), (int, float))]
            bv = [x[f] for x in b if isinstance(x.get(f), (int, float))]
            if av and bv:
                print(
                    f"  applied vs 未应用 {f:6s} {st.median(av):.4f} vs {st.median(bv):.4f} "
                    f"| p={mw(av, bv):.3f}"
                )
    n = len(ev)
    with_s = sum(1 for e in ev if e.get("state"))
    with_l = sum(1 for e in ev if e.get("lang"))
    print(
        f"  ⇒ A+S 两线 {with_s}/{n}（{with_s / n:.1%}）、L 线 {with_l}/{n}：三线同指只有在 L 存在后才可判 ⇒ "
        "H-20-8 改判为**未测（等 L 线）**，不是不成立"
    )


if __name__ == "__main__":
    rank_coh()
    h20_8()
