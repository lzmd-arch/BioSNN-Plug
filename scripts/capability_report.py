"""把 `sweep_results/capability/scan_*.log` 汇总成一张表，并与档案读数对齐。

用法：python scripts/capability_report.py [日志路径]
"""

from __future__ import annotations

import json
import pathlib
import re
import statistics as st
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

ARC = pathlib.Path(r"C:\Users\离中梦蝶\Desktop\千岁档案馆\SiG7\arc")
LINE = re.compile(
    r"(?P<f>\S+-final\.json):.*?centroid (?P<c>[-\d.]+) \| ridge (?P<r>[-\d.]+) "
    r"\| krr (?P<k>[-\d.]+) \| 机会 (?P<ch>[\d.]+)"
)


def archive_stats(name: str) -> dict | None:
    p = ARC / name
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    q = d.get("quantities") or []
    fire = [x.get("firing") for x in q if isinstance(x.get("firing"), (int, float))]
    D = [x.get("D") for x in q if isinstance(x.get("D"), (int, float))]
    return {
        "med_fire": st.median(fire) if fire else None,
        "med_D": st.median(D) if D else None,
        "epochs": len(q),
        "ended_by_her": bool(d.get("ended_by_her")),
    }


def main() -> int:
    log = pathlib.Path(
        sys.argv[1] if len(sys.argv) > 1 else "sweep_results/capability/scan_20261126.log"
    )
    rows = []
    for line in log.read_text(encoding="utf-8").splitlines():
        m = LINE.search(line)
        if not m:
            continue
        st_ = archive_stats(m["f"])
        rows.append(
            {
                "f": m["f"],
                "c": float(m["c"]),
                "r": float(m["r"]),
                "k": float(m["k"]),
                "chance": float(m["ch"]),
                **(st_ or {}),
            }
        )
    if not rows:
        print("没有可解析的行")
        return 1
    print(f"解析到 {len(rows)} 份档案")
    for key in ("c", "r", "k"):
        vals = [x[key] for x in rows]
        print(
            f"  {key}: 中位 {st.median(vals):.3f} | 最小 {min(vals):.3f} | 最大 {max(vals):.3f}"
            f" | ≥2×机会 占 {sum(1 for v in vals if v >= 2 * rows[0]['chance']) / len(vals):.0%}"
        )

    def rho(a, b):
        if len(a) < 5:
            return float("nan")
        ra = [sorted(a).index(x) for x in a]
        rb = [sorted(b).index(y) for y in b]
        ma, mb = st.mean(ra), st.mean(rb)
        num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=False))
        den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
        return num / den if den else float("nan")

    for out in ("c", "r", "k"):
        for feat in ("med_fire", "med_D", "epochs"):
            pairs = [(x[out], x[feat]) for x in rows if isinstance(x.get(feat), (int, float))]
            if len(pairs) >= 5:
                print(
                    f"  ρ({out}, {feat}) = {rho([p[0] for p in pairs], [p[1] for p in pairs]):+.2f}"
                )
    rows.sort(key=lambda x: -(x["c"] + x["r"] + x["k"]) / 3)
    print("  前 3：")
    for x in rows[:3]:
        print(
            f"    {x['f'][:28]} c {x['c']:.2f} r {x['r']:.2f} k {x['k']:.2f}"
            f" | 发放 {x.get('med_fire')} D {x.get('med_D')}"
        )
    print("  后 3：")
    for x in rows[-3:]:
        print(
            f"    {x['f'][:28]} c {x['c']:.2f} r {x['r']:.2f} k {x['k']:.2f}"
            f" | 发放 {x.get('med_fire')} D {x.get('med_D')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
