"""粗糙集约简：用纯数据回答"哪些器真的区分生死"（2026-11-21）。

**为什么**：解剖表 `anat_dir` 是手写的先验；粗糙集约简用**不可分辨关系**从档案里
直接给出"保持分类能力的最小属性集"，不需要任何模型。

定义（写死）：
- 对象 U = 每份档案；属性 C = 离散化后的读数；决策 d = 是否塌缩（D 中位 < 1.5）；
- 不可分辨：两个对象在所有属性上取值相同；
- 正域 POS(C) = 那些"同块内决策一致"的对象；
- 依赖度 γ(C) = |POS(C)| / |U|；**约简** = 逐步删属性、γ 不下降的最小集合。

用法：
    python scripts/rough.py --limit 200
"""

from __future__ import annotations

import argparse
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

from scripts.archive_paths import archives
from scripts.silicon_genome import (
    ascension_of,
    entities_of,
    freedom_of,
    frequency_of,
    overdrive_of,
    restart_of,
    sig6_of,
    sig7_of,
    temperature,
    termination_of,
)

SIG6_KEYS = (
    "authority_scope",
    "dominance_gain",
    "acceptance",
    "tolerance",
    "forget_rate",
    "containment",
    "access_policy",
    "basin_count",
    "defense_gain",
    "pressure_rate",
    "collapse_share",
    "takeover_resist",
    "prune_rate",
    "D_low",
    "D_high",
    "entity_coupling",
    "sleeve_affinity",
)


def attributes(seg: str) -> dict[str, float] | None:
    s6 = sig6_of(seg)
    if s6 is None:
        return None
    out = {f"o_{k}": float(s6[k]) for k in SIG6_KEYS}
    s7 = sig7_of(seg)
    if s7 is not None:
        for k, v in s7.items():
            out[f"s7_{k}"] = float(v)
    t = termination_of(seg)
    out["thr"] = float(t["seizure_threshold"])
    out["dst"] = float(temperature(seg))
    for name, fn in (
        ("od", overdrive_of),
        ("ent", entities_of),
        ("rst", restart_of),
        ("asc", ascension_of),
        ("fq", frequency_of),
        ("fr", freedom_of),
    ):
        r = fn(seg)
        if r:
            for k, v in r.items():
                if isinstance(v, (int, float)):
                    out[f"{name}_{k}"] = float(v)
    return out


def quantize(rows: list[dict], k: int = 3) -> list[dict]:
    """按三分位离散化（粗糙集只吃离散属性）。"""
    keys = sorted(rows[0].keys())
    q = [dict(r) for r in rows]
    for key in keys:
        vals = sorted(r[key] for r in rows)
        if len(vals) < k or vals[0] == vals[-1]:
            for r in q:
                r[key] = 0
            continue
        cuts = [vals[int(len(vals) * i / k)] for i in range(1, k)]
        for r in q:
            r[key] = sum(1 for c in cuts if r[key] > c)
    return q


def dependency(rows: list[dict], attrs: list[str], decision: str) -> float:
    blocks: dict[tuple, list] = {}
    for r in rows:
        blocks.setdefault(tuple(r[a] for a in attrs), []).append(r[decision])
    pos = sum(len(v) for v in blocks.values() if len(set(v)) == 1)
    return pos / max(1, len(rows))


def reduct(rows: list[dict], attrs: list[str], decision: str) -> list[str]:
    keep = list(attrs)
    full = dependency(rows, keep, decision)
    for a in list(attrs):
        trial = [x for x in keep if x != a]
        if trial and dependency(rows, trial, decision) >= full - 1e-12:
            keep = trial
    return keep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=300)
    a = ap.parse_args()
    rows = []
    for p in archives()[: a.limit]:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        seg = d.get("sig")
        q = [x for x in (d.get("quantities") or []) if x.get("epoch") is not None]
        if not seg or len(q) < 60:
            continue
        ds = sorted(float(x["D"]) for x in q if isinstance(x.get("D"), (int, float)))
        if not ds:
            continue
        attrs = attributes(seg)
        if not attrs:
            continue
        row = dict(attrs)
        row["y"] = int(ds[len(ds) // 2] < 1.5)  # 1 = 塌缩
        rows.append(row)
    if len(rows) < 20:
        print(f"可用档案太少：{len(rows)}")
        return 2
    qrows = quantize(rows)
    attrs = [k for k in qrows[0] if k != "y"]
    base = dependency(qrows, attrs, "y")
    red = reduct(qrows, attrs, "y")
    print(f"档案 {len(rows)} 份；塌缩 {sum(r['y'] for r in qrows)} 份")
    print(f"全属性依赖度 γ = {base:.3f}；约简后剩 {len(red)}/{len(attrs)} 个属性")
    print("约简集：", ", ".join(sorted(red)[:20]), "…" if len(red) > 20 else "")
    print(f"约简后 γ = {dependency(qrows, red, 'y'):.3f}")
    # **稳健性**：对档案做自助重采样，看每个属性出现在约简里的频率。
    # 只出现一两次的属性，不能当成"必要"。
    import random as _r

    rng = _r.Random(0)
    freq = dict.fromkeys(attrs, 0)
    nboot = 40
    for _ in range(nboot):
        samp = [rng.choice(qrows) for _ in range(len(qrows))]
        rr = reduct(samp, attrs, "y")
        for k in rr:
            freq[k] += 1
    print()
    print(f"自助重采样 {nboot} 次，属性进约简的频率（≥80% 才算稳）：")
    for k, n in sorted(freq.items(), key=lambda kv: -kv[1]):
        mark = "✅" if n / nboot >= 0.8 else ("◐" if n / nboot >= 0.5 else "·")
        print(f"  {mark} {k:<24} {n / nboot:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
