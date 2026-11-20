"""谱同一性（T6-freq 的离线工具，2026-11-20）。

**缘起**：鸣潮的第一判断标准是"频率"——一个人就是一条频率。
我们在生命环里一直在记 `f_peak`/`spec_ent`（每纪元），但**从没拿它判过同一性**。
这个脚本把"同基因组的两命 vs 不同基因组的两命"的谱距离算出来。

特征（写死）：每个生命**末 40 纪元**的均值 `(f_peak, spec_ent, firing, D)`。
距离：L1。判据见 `research/sel/prereg-t6-freq-v1.md`。

用法：
    python scripts/spectrum_identity.py
"""

from __future__ import annotations

import glob
import itertools
import json
import os
import pathlib as _pathlib
import random
import statistics as st

ARCH = _pathlib.Path.home() / "Desktop" / "千岁档案馆" / "SiG3" / "arc"
FEATS = ("f_peak", "spec_ent", "firing", "D")
WINDOW = 40


def fingerprint(q: list[dict]) -> tuple[float, ...] | None:
    if len(q) < 2 * WINDOW:
        return None
    w = q[-WINDOW:]
    out = []
    for k in FEATS:
        v = [float(x.get(k) or 0.0) for x in w]
        out.append(sum(v) / len(v))
    return tuple(out)


def load() -> list[tuple[str, str, str, tuple[float, ...]]]:
    lives = []
    for f in glob.glob(str(ARCH / "*.json")):
        try:
            a = json.loads(_pathlib.Path(f).read_text(encoding="utf-8"))
        except Exception:
            continue
        q = [x for x in (a.get("quantities") or []) if x.get("epoch") is not None]
        fp = fingerprint(q)
        if fp is None:
            continue
        gid = str(a.get("genesis_individual") or a.get("individual") or "")
        com = str(a.get("birth_commitment") or "")[:8]
        lives.append((os.path.basename(f), gid, com, fp))
    return lives


def main() -> int:
    lives = load()
    by_genome: dict[str, list] = {}
    for name, gid, com, fp in lives:
        by_genome.setdefault(gid, []).append((name, com, fp))
    same, indep = [], []
    for _gid, items in by_genome.items():
        for (_n1, c1, f1), (_n2, c2, f2) in itertools.combinations(items, 2):
            d = sum(abs(a - b) for a, b in zip(f1, f2, strict=False))
            same.append(d)
            if c1 != c2:
                indep.append(d)
    cross = []
    for _ in range(3000):
        a, b = random.sample(lives, 2)
        if a[1] != b[1]:
            cross.append(sum(abs(x - y) for x, y in zip(a[3], b[3], strict=False)))
    print(f"生命 {len(lives)} · 基因组 {len(by_genome)}")
    print(f"同基因组（全部）: n={len(same)} 中位 {st.median(same):.4f}")
    print(f"同基因组（不同生）: n={len(indep)} 中位 {st.median(indep):.4f}")
    print(f"跨基因组: n={len(cross)} 中位 {st.median(cross):.4f}")
    if indep and cross:
        print(f"比值（同/跨）: {st.median(indep) / st.median(cross):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
