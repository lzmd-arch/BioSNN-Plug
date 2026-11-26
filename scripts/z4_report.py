"""Z-4 判读：最稳（A）vs 抗原底噪（B）两组孪生。

判据（`design-zero-point.md` §Z-4，跑前写死）：
- **B 更"活"**：B 的发放可变性（`rate_std`）、谱熵（`spec_ent`）、`D_dev` 中位数**都**高于 A ⇒ H-20-6 成立；
- 任一指标反向或持平（差 <5%）⇒ 记「该指标无差别」；
- 若 B 塌缩（末段发放 < 0.005）⇒ 抗原剂量过大，本臂作废（不是假说否）。

用法：python scripts/z4_report.py
"""

from __future__ import annotations

import json
import pathlib
import statistics as st
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1] / "sweep_results" / "z4"
KEYS = ("rate_std", "spec_ent", "D_dev", "firing")


def stats(p: pathlib.Path) -> dict | None:
    f = p / "result.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text(encoding="utf-8"))
    q = d.get("quantities") or []
    out = {"n": len(q), "arc": d.get("life_state")}
    for k in KEYS:
        v = [x.get(k) for x in q if isinstance(x.get(k), (int, float))]
        out[k] = st.median(v) if v else float("nan")
    late = [x.get("firing") for x in q[-5:] if isinstance(x.get("firing"), (int, float))]
    out["late_fire"] = st.median(late) if late else float("nan")
    out["edits"] = len(d.get("edits") or [])
    return out


def main() -> int:
    a, b = stats(ROOT / "A"), stats(ROOT / "B")
    if not a or not b:
        print("两臂中至少一臂还没跑完")
        return 1
    print(f"{'量':10s}{'A 最稳':>12s}{'B 抗原':>12s}{'差':>10s}")
    for k in KEYS:
        d = b[k] - a[k]
        rel = d / abs(a[k]) if a[k] else float("nan")
        print(f"{k:10s}{a[k]:12.4f}{b[k]:12.4f}{d:+10.4f}  ({rel:+.0%})")
    print(f"{'自改写':10s}{a['edits']:12d}{b['edits']:12d}")
    if b["late_fire"] < 0.005:
        print("⇒ B 臂塌缩（末段发放 <0.005）⇒ 抗原剂量过大，本臂作废")
        return 2
    up = [k for k in ("rate_std", "spec_ent", "D_dev") if b[k] > a[k] * 1.05]
    print(
        f"⇒ H-20-6：B 在 {up} 上更活"
        + ("（三项全升 ⇒ 成立）" if len(up) == 3 else "（未全升 ⇒ 不成立）")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
