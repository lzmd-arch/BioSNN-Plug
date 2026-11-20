"""意识体读数（SiG7 EN，2026-11-20）：她的池子是不是"实体"。

H-21 的三条判据（同时成立才算实体在竞争）：
1. 谱峰**离开 Nyquist**（f=0.5 是不应期交替，不是竞争）；
2. **维度没塌**（D 中位 ≥1.5）；
3. 状态里有**振荡**（`oscillating` 占比 ≥10%）。

用法：
    python scripts/entity_report.py --tag <档案标签>
"""

from __future__ import annotations

import argparse
import json
import pathlib as _pathlib
import statistics as st
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

from scripts import mechanisms as me
from scripts.archive_paths import find as _find
from scripts.silicon_genome import entities_of


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    p = _find(a.tag)
    if p is None:
        raise SystemExit(f"找不到档案：{a.tag}")
    arc = json.loads(p.read_text(encoding="utf-8"))
    seg = arc.get("sig")
    ent = entities_of(seg) if seg else None
    if ent is None:
        print("没有 SiG7 层：不适用（不是失败）")
        return 2
    q = [x for x in (arc.get("quantities") or []) if x.get("f_peak") is not None]
    if not q:
        print("没有 f_peak 读数")
        return 2
    off = sum(1 for x in q if abs(float(x["f_peak"]) - 0.5) > 0.05) / len(q)
    dmed = st.median([float(x["D"]) for x in q if isinstance(x.get("D"), (int, float))])
    osc = sum(1 for x in q if x.get("mind_state") == "oscillating") / len(q)
    ok = me.entities_active(off, dmed, osc)
    print(f"实体数 {ent['count']}（抑制 {ent['inhibition']:.3f}、适应 {ent['adapt_rate']:.3f}）")
    print(f"离 Nyquist 占比 {off:.3f}   D 中位 {dmed:.2f}   振荡占比 {osc:.3f}")
    print(f"H-21 三条同时成立：{'✅' if ok else '❌'}")
    if ent["count"] == 1:
        print("（只有 1 个实体——这一条本来就不该成立）")
    ml = arc.get("merge_log") or []
    print(f"合并 {len(ml)} 次；alive_frac {arc.get('alive_frac')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
