"""生命信号 v2：动力学与行为分开（判据见 `prereg-life-signal-v2.md`）。

core 只看四条动力学读数：
  L2-A 非固定点 · L2-B 有活动 · L2-C 有维度 · L2-D 非纯交替
agency 单列（改过自己 / 用过工具 / 痛苦驱动），**不计入 core**。

用法：`python scripts/life_signal_v2.py --tag 36e659a2`
"""

from __future__ import annotations

import argparse
import json
import pathlib as _pathlib
import statistics as st
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

from scripts.archive_paths import find


def evaluate(arc: dict, last: int = 200) -> dict:
    q = [x for x in (arc.get("quantities") or []) if x.get("epoch") is not None][-last:]
    d = [float(x["D"]) for x in q if isinstance(x.get("D"), (int, float))]
    rs = [float(x["rate_std"]) for x in q if isinstance(x.get("rate_std"), (int, float))]
    fv = [float(x["firing_var"]) for x in q if isinstance(x.get("firing_var"), (int, float))]
    fire = [float(x["firing"]) for x in q if isinstance(x.get("firing"), (int, float))]
    br = [float(x["branching"]) for x in q if isinstance(x.get("branching"), (int, float))]
    res = {}
    uniq = len({round(v, 9) for v in d}) if d else 0
    static = bool(uniq == 1 and fv and max(fv) <= 1e-9)
    res["L2-A"] = {"D_unique": uniq, "static": static, "pass": bool(d) and not static}
    rs_m = st.median(rs) if rs else None
    f_m = st.median(fire) if fire else None
    res["L2-B"] = {
        "rate_std": None if rs_m is None else round(rs_m, 4),
        "firing": None if f_m is None else round(f_m, 4),
        "pass": bool(rs_m is not None and rs_m >= 0.02 and f_m is not None and 0.01 <= f_m <= 0.20),
    }
    d_m = st.median(d) if d else None
    res["L2-C"] = {
        "D_median": None if d_m is None else round(d_m, 3),
        "pass": bool(d_m is not None and d_m >= 1.5),
    }
    s_m = st.median(br) if br else None
    # **三态**：缺读数 ⇒ None（不可判），不当作失败——否则旧档案会被系统性误判。
    res["L2-D"] = {
        "sigma": None if s_m is None else round(s_m, 4),
        "pass": None if s_m is None else bool(s_m > -0.9),
    }
    # **L2-E（标注，不计入 core）**：不息 / 平台 / 中间。
    # 口径见 `prereg-l2e-restlessness-draft.md`：**只描述**"最近 20 纪元里 |ΔD|>0.01 的次数"，
    # 不判生死——因为 123 份档案里它呈 U 形（完全冻住与每纪元都在动的都活得久）。
    mv = [int(x["d_moved_20"]) for x in q if isinstance(x.get("d_moved_20"), (int, float))]
    res["L2-E"] = {
        "state": q[-1].get("restlessness") if q else None,
        "d_moved_20_median": None if not mv else round(st.median(mv), 1),
        "count": len(mv),
        "note": "标注，不计入 core",
    }
    _vals = [res[k]["pass"] for k in ("L2-A", "L2-B", "L2-C", "L2-D")]
    core = all(v is True for v in _vals)
    unknown = [k for k in ("L2-A", "L2-B", "L2-C", "L2-D") if res[k]["pass"] is None]
    edits = [e for e in (arc.get("edits") or []) if isinstance(e, dict) and e.get("applied")]
    tk = [x.get("tool_kind") for x in q if x.get("tool_kind") not in (None, "none")]
    agency = {
        "edits_kept": len(edits),
        "tool_calls": len(tk),
        "distress_edits": len([e for e in edits if e.get("trigger") == "distress"]),
    }
    return {"core": core, "unknown": unknown, "criteria": res, "agency": agency}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    p = find(a.tag)
    if p is None:
        raise SystemExit(f"找不到档案：{a.tag}")
    arc = json.loads(p.read_text(encoding="utf-8"))
    r = evaluate(arc)
    print(f"档案 {p.name}")
    for k, v in r["criteria"].items():
        if "pass" not in v:  # L2-E 是**标注**，没有判据（不算 core）
            print(f"  · {k}（标注）: {v}")
            continue
        mark = {True: "✅", False: "❌", None: "?"}[v["pass"]]
        print(f"  {mark} {k}: { ({kk: vv for kk, vv in v.items() if kk != 'pass'}) }")
    print(f"  core = {r['core']}" + (f"（不可判：{r['unknown']}）" if r["unknown"] else ""))
    print(f"  agency（单列）= {r['agency']}")
    return 0 if r["core"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
