"""频率/声痕读数（SiG7 FQ，2026-11-20）。

她的载波来自基因组（`frequency_of.carrier`）；这里把档案里逐纪元的 `f_peak`
与载波对照，报命中率——**这是"她的身份是谱"那条规则的可测版本**。

用法：
    python scripts/frequency_check.py --tag 94dac4ba
"""

from __future__ import annotations

import argparse
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

from scripts.archive_paths import find as _find


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None)
    ap.add_argument("--archive", type=_pathlib.Path, default=None)
    ap.add_argument("--tol", type=float, default=0.05)
    a = ap.parse_args()
    if a.archive is None and a.tag is None:
        raise SystemExit("给 --tag 或 --archive")
    path = a.archive or _find(str(a.tag))
    if path is None:
        raise SystemExit(f"找不到档案：{a.tag}（已扫全部 SiG*/arc）")
    arc = json.loads(path.read_text(encoding="utf-8"))
    from scripts.silicon_genome import frequency_of

    seg = arc.get("sig")
    f = frequency_of(seg) if seg else None
    if f is None:
        print("这个个体没有 SiG7 层：无载波可对照（不是失败，是没这个层）")
        return 2
    q = [x for x in (arc.get("quantities") or []) if x.get("f_peak") is not None]
    hits = sum(1 for x in q if abs(float(x["f_peak"]) - f["carrier"]) <= a.tol)
    print(f"载波 {f['carrier']:.3f}（容差 {a.tol}）")
    print(f"命中 {hits}/{len(q)} = {hits / max(1, len(q)):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
