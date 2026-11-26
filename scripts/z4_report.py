"""Z-4 判读：最稳（A）vs 抗原底噪（B）两组孪生。

判据（`design-zero-point.md` §Z-4，跑前改写于 2026-11-26）：
- **主判据**：**B 的发放可变性（`rate_std`）与发放水平都高于 A**，且 A 落在可维持带之外
  （m6ax 下界 0.01）而 B 在带内 ⇒ 「完美稳定 = 迟钝/接近死，留一点抗原有用」成立；
- `spec_ent` / `D_dev` 只在开了 `--self-measure` / `--rank-coherence` 时才有值；
  缺值时**不参与判定**，并在输出里注明（不许拿 0.0 当"没差别"）。
- 若 B 塌缩（末段发放 <0.005）⇒ 抗原剂量过大，本臂作废。

逐纪元数据读**档案**（`result.json` 里没有 quantities——2026-11-26 踩过）。

用法：python scripts/z4_report.py
"""

from __future__ import annotations

import json
import pathlib
import re
import statistics as st
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1] / "sweep_results" / "z4"
KEYS = ("rate_std", "firing", "D", "spec_ent", "D_dev")
BAND_LO, BAND_HI = 0.01, 0.20  # m6ax 可维持带


def load(arm: str) -> dict | None:
    log = ROOT / f"{arm}.log"
    if not log.exists():
        return None
    m = re.search(r"档案馆: (\S+-final\.json)", log.read_text(encoding="utf-8"))
    if not m:
        return None
    d = json.loads(pathlib.Path(m.group(1)).read_text(encoding="utf-8"))
    q = d.get("quantities") or []
    out = {"n": len(q), "life": d.get("life_state")}
    for k in KEYS:
        v = [x.get(k) for x in q if isinstance(x.get(k), (int, float))]
        out[k] = st.median(v) if v else float("nan")
    late = [x.get("firing") for x in q[-5:] if isinstance(x.get("firing"), (int, float))]
    out["late_fire"] = st.median(late) if late else float("nan")
    return out


def main() -> int:
    a, b = load("A"), load("B")
    if not a or not b:
        print("两臂中至少一臂没有档案")
        return 1
    print(f"{'量':10s}{'A 最稳':>12s}{'B 抗原':>12s}{'差':>12s}")
    for k in KEYS:
        if a[k] != a[k] or b[k] != b[k] or (a[k] == 0.0 and b[k] == 0.0):
            print(f"{k:10s}{'—':>12s}{'—':>12s}{'（未接线）':>12s}")
            continue
        print(f"{k:10s}{a[k]:12.5f}{b[k]:12.5f}{b[k] - a[k]:+12.5f}")
    print(f"{'纪元':10s}{a['n']:12d}{b['n']:12d}")
    if b["late_fire"] < 0.005:
        print("⇒ B 臂塌缩（末段发放 <0.005）⇒ 抗原剂量过大，本臂作废")
        return 2
    a_out = not (BAND_LO <= a["late_fire"] <= BAND_HI)
    b_in = BAND_LO <= b["late_fire"] <= BAND_HI
    ok = a_out and b_in and b["rate_std"] > a["rate_std"] and b["firing"] > a["firing"]
    print(
        f"  A 末段发放 {a['late_fire']:.4f}（{'带外' if a_out else '带内'}）| "
        f"B 末段发放 {b['late_fire']:.4f}（{'带内' if b_in else '带外'}）"
    )
    print(
        f"⇒ H-20-6 {'成立：最稳的一组几乎不动，留一点抗原让她的发放回到可维持带' if ok else '不成立'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
