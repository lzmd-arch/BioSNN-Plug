"""胶质叠加在活个体上的判读（`design-glia-v1.md` §十三/§十四）。

用法：python scripts/glia_live_report.py [A.log] [B.log]
默认读 `sweep_results/glia_live/`。判据（跑前写死）：
- B 的发放落在 [0.02, 0.15]；
- B 的 `rate_std` ≤ 0.8 × A；
- B 的 `D` 中位 ≥ A − 0.1；
三条全过 ⇒ 成立；否则不成立，并打印差多少。
"""

from __future__ import annotations

import json
import pathlib
import re
import statistics as st
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1] / "sweep_results" / "glia_live"


def stats(logpath: pathlib.Path) -> dict | None:
    if not logpath.exists():
        return None
    m = re.search(r"档案馆: (\S+-final\.json)", logpath.read_text(encoding="utf-8"))
    if not m:
        return None
    d = json.loads(pathlib.Path(m.group(1)).read_text(encoding="utf-8"))
    q = d.get("quantities") or []
    out = {"n": len(q)}
    for k in ("firing", "rate_std", "D"):
        v = [x.get(k) for x in q if isinstance(x.get(k), (int, float))]
        out[k] = st.median(v) if v else float("nan")
    late = [x.get("firing") for x in q[-5:] if isinstance(x.get("firing"), (int, float))]
    out["late"] = st.median(late) if late else float("nan")
    return out


def main() -> int:
    a_log = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "A.log"
    b_log = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "B.log"
    a, b = stats(a_log), stats(b_log)
    if not a or not b:
        print("两臂中至少一臂还没有档案")
        return 1
    print(f"{'量':8s}{'A 只有恒温器':>14s}{'B 恒温器+胶质':>14s}")
    for k in ("firing", "rate_std", "D", "late"):
        print(f"{k:8s}{a[k]:14.4f}{b[k]:14.4f}")
    ok_f = 0.02 <= b["firing"] <= 0.15
    ok_s = b["rate_std"] <= 0.8 * a["rate_std"]
    ok_d = b["D"] >= a["D"] - 0.1
    print(
        f"判据：发放在带内 {ok_f} | rate_std ≤0.8×A {ok_s} "
        f"({b['rate_std']:.4f} vs {0.8 * a['rate_std']:.4f}) | D ≥A−0.1 {ok_d}"
    )
    print(f"⇒ 胶质叠加在活个体上{'成立' if (ok_f and ok_s and ok_d) else '不成立'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
