"""档案级假说批量判别：H-20-9 / H-23 / H-24 / H-22。

四条都只用**已有档案**，不跑个体。判据**写在本文件顶部，跑之前定死**。

| 假说 | 读数 | 判据（先写） |
| :--- | :--- | :--- |
| **H-20-9 同一性 = 区域/流域** | 同基因组两条命是否共享 `lineage_hash`（区域）；`digest`（点）是否共享 | 同基因组一致率比不同基因组高 **≥0.3** 且置换 p<0.05 ⇒ 「区域同一、点不同」成立 |
| **H-23 病理从事件变介质** | 逐 run：`pathology_grade` 的 lag-1 自相关 vs 它的驱动 `pressure` | 在 ≥50% 有效 run 上 AC1(病理) > AC1(压力)+0.1 ⇒ 病理有自己的记忆（介质），不是压力的即时影子（事件） |
| **H-24 残像循环（吸引子）** | 逐 run：`mind_state` 的最长同态驻留 vs 500 次打乱零分布 | 在 ≥50% run 上观测最长驻留 > 零分布 95% 分位 ⇒ 有长驻留井（必要证据，不是充分证据——输入打乱对照仍缺） |
| **H-22 逆元场：相消 vs 衰减** | `sleeve_on` 纪元里 `counter_mode=2`（减共模）vs `0`（无场）的 `dominance_proxy` | mode2 中位 > mode0 **且** Mann-Whitney p<0.05 **且** 两组 `sleeve_load` 中位差 <0.1 ⇒ 成立；否则证据不足（跨 run 混淆，须注明） |

用法：python scripts/hyp_archive_batch.py
"""

from __future__ import annotations

import json
import pathlib
import random
import statistics as st
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

ARC = pathlib.Path(r"C:\Users\离中梦蝶\Desktop\千岁档案馆\SiG7\arc")
BIRTH = ARC.parent / "birth"


def load() -> list[dict]:
    seed_of = {}
    for f in BIRTH.glob("*.json"):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        c = str(d.get("birth_commitment") or "")[:8]
        if c:
            seed_of[c] = d.get("net_seed")
    out = []
    for f in ARC.glob("*-final.json"):
        tag = f.name.split("-")[-2]
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        out.append({"f": f.name, "seed": seed_of.get(tag), "d": d})
    return out


def perm_p(obs: float, null: list[float]) -> float:
    return sum(1 for x in null if x >= obs) / max(1, len(null))


def mw(a, b) -> float:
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

    return 1 - erf(abs(u - mu) / sd / sqrt(2))


def _ms_vec(m: dict) -> list[float] | None:
    """mindsea 的连续特征（区域坐标）。哈希字段不能用——它们是链哈希，不是区域。"""
    try:
        import math

        vn = float(m.get("v_norm") or 0.0)
        vm = float(m.get("v_mean") or 0.0)
        vs = float(m.get("v_std") or 0.0)
        car = float(m.get("carrier") or 0.0)
    except Exception:
        return None
    return [math.log1p(max(vn, 0.0)), vm, vs, car]


def h20_9(rows: list[dict]) -> None:
    print("=== H-20-9 同一性 = 区域/流域 ===")
    # **哈希不是区域**（2026-11-26 核）：`lineage_hash = sha256(parent|birth_commit)`，
    # 同一基因组的两条命 birth_commit 不同 ⇒ 哈希必然不同。所以本案改用
    # **mindsea 的连续坐标**（log v_norm、v_mean、v_std、carrier）量"区域距离"。
    pairs = []
    for r in rows:
        m = r["d"].get("mindsea") or {}
        v = _ms_vec(m)
        if r["seed"] is not None and v is not None:
            pairs.append((r["seed"], v))
    ms = [(s, m) for s, m in pairs]
    print(f"  有 mindsea 坐标的档案 {len(ms)} 份")
    import math

    def _dist(a, b):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b, strict=False)))

    within, between = [], []
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            d = _dist(ms[i][1], ms[j][1])
            (within if ms[i][0] == ms[j][0] else between).append(d)
    if within and between:
        print(
            f"  区域距离：同基因组 {st.median(within):.3f}（n={len(within)}）vs "
            f"不同 {st.median(between):.3f}（n={len(between)}）"
        )
        allv = sorted(within + between)
        # 单边：同基因组距离更小
        rw = [allv.index(x) for x in within]
        mu = len(within) * (len(allv) + 1) / 2
        sd = (len(within) * len(between) * (len(allv) + 1) / 12) ** 0.5
        from math import erf, sqrt

        z = (sum(rw) - mu) / sd if sd else 0.0
        p = 0.5 * (1 - erf(abs(z) / sqrt(2))) if z < 0 else 1 - 0.5 * (1 - erf(abs(z) / sqrt(2)))
        print(f"  单边 p（同 < 异）= {p:.4f}")
        print(
            f"  ⇒ H-20-9 {'成立（同基因组落在同一区域）' if p < 0.05 and st.median(within) < st.median(between) else '不成立'}"
        )


def ac1(x: list[float]) -> float:
    if len(x) < 5:
        return float("nan")
    m = st.mean(x)
    num = sum((x[i] - m) * (x[i + 1] - m) for i in range(len(x) - 1))
    den = sum((v - m) ** 2 for v in x)
    return num / den if den else float("nan")


def h23(rows: list[dict]) -> None:
    print("\n=== H-23 病理是介质（有记忆）还是事件（即时） ===")
    hits = tot = 0
    diffs = []
    for r in rows:
        q = [
            x
            for x in (r["d"].get("quantities") or [])
            if isinstance(x.get("pathology_grade"), (int, float))
            and isinstance(x.get("pressure"), (int, float))
        ]
        if len(q) < 30 or len({x["pressure"] for x in q}) < 3:
            continue
        a1 = ac1([float(x["pathology_grade"]) for x in q])
        a2 = ac1([float(x["pressure"]) for x in q])
        if a1 != a1 or a2 != a2:
            continue
        tot += 1
        diffs.append(a1 - a2)
        if a1 > a2 + 0.1:
            hits += 1
    if not tot:
        print("  没有足够的 run")
        return
    print(
        f"  有效 run {tot} 份 | AC1(病理) − AC1(压力) 中位 {st.median(diffs):+.3f} | "
        f"超过 +0.1 的占 {hits / tot:.0%}"
    )
    if tot < 10:
        print(f"  ⇒ H-23 **未测**：只有 {tot} 份档案的 pressure 有变化，样本不足以下判")
    else:
        print(f"  ⇒ H-23 {'成立（病理有自己的记忆）' if hits / tot >= 0.5 else '不成立'}")


def longest_run(seq: list[str]) -> int:
    best = cur = 1
    for i in range(1, len(seq)):
        cur = cur + 1 if seq[i] == seq[i - 1] else 1
        best = max(best, cur)
    return best


def h24(rows: list[dict]) -> None:
    print("\n=== H-24 残像循环（长驻留井） ===")
    hits = tot = 0
    for r in rows:
        seq = [
            str(x.get("mind_state"))
            for x in (r["d"].get("quantities") or [])
            if x.get("mind_state")
        ]
        if len(seq) < 50 or len(set(seq)) < 2:
            continue
        obs = longest_run(seq)
        rng = random.Random(0)
        null = []
        for _ in range(500):
            s = seq[:]
            rng.shuffle(s)
            null.append(longest_run(s))
        null.sort()
        thr = null[int(0.95 * len(null)) - 1]
        tot += 1
        if obs > thr:
            hits += 1
    if not tot:
        print("  没有足够的 run")
        return
    print(f"  有效 run {tot} 份 | 观测最长驻留超过打乱零分布 95% 分位的占 {hits / tot:.0%}")
    if tot < 10:
        print(f"  ⇒ H-24 **弱证据**：{tot} 份长 run 里 {hits} 份有长驻留井（样本不足以判）")
    else:
        print(f"  ⇒ H-24 {'有长驻留井（必要证据）' if hits / tot >= 0.5 else '不成立'}")
    print("  注意：输入打乱对照仍缺，本判据只排除「驻留是边际频率的偶然」")


def h22(rows: list[dict]) -> None:
    print("\n=== H-22 逆元场：相消（mode 2）vs 无场（mode 0） ===")
    a, b, la, lb = [], [], [], []
    for r in rows:
        for x in r["d"].get("quantities") or []:
            if not x.get("sleeve_on"):
                continue
            dp = x.get("dominance_proxy")
            if not isinstance(dp, (int, float)):
                continue
            m = x.get("counter_mode")
            load = x.get("sleeve_load")
            if m == 2:
                a.append(float(dp))
                if isinstance(load, (int, float)):
                    la.append(float(load))
            elif m == 0:
                b.append(float(dp))
                if isinstance(load, (int, float)):
                    lb.append(float(load))
    if not a or not b:
        print(f"  证据不足：mode2 n={len(a)}、mode0 n={len(b)}")
        return
    p = mw(a, b)
    dl = abs(st.median(la) - st.median(lb)) if la and lb else float("nan")
    print(f"  mode2 n={len(a)} 中位 {st.median(a):.3f} | mode0 n={len(b)} 中位 {st.median(b):.3f}")
    print(f"  Mann-Whitney p={p:.4f} | sleeve_load 中位差 {dl:.3f}")
    ok = st.median(a) > st.median(b) and p < 0.05 and dl < 0.1
    print(f"  ⇒ H-22 {'成立' if ok else '证据不足（跨 run 混淆）'}")


def main() -> int:
    rows = load()
    print(f"档案 {len(rows)} 份")
    h20_9(rows)
    h23(rows)
    h24(rows)
    h22(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
