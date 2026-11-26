"""G3（胶质·乳酸穿梭）判读：B 臂的 `E` 应当**更依赖她最近的发放**（供给有惯性、会积债）。

判据（`design-glia-v1.md` §G3，跑前写死）：
- 逐 run 算 `corr(E_t, 最近 10 纪元发放均值)`（Pearson，逐纪元）；
- **B ≥ 0.30 且 B − A ≥ 0.20** ⇒ 成立（供给把"她做了多少"写进了能量账）；
- 若两臂都 <0.15 ⇒ 不成立（E 与发放无关，供给没接上）。

逐纪元数据读**档案**（result.json 里没有 quantities）。

用法：python scripts/g3_report.py
"""

from __future__ import annotations

import json
import pathlib
import re
import statistics as st
import sys

ROOT = (
    pathlib.Path(sys.argv[1])
    if len(sys.argv) > 1
    else (pathlib.Path(__file__).resolve().parents[1] / "sweep_results" / "g3")
)


def load(arm: str) -> dict | None:
    log = ROOT / f"{arm}.log"
    if not log.exists():
        return None
    m = re.search(r"档案馆: (\S+-final\.json)", log.read_text(encoding="utf-8"))
    if not m:
        return None
    d = json.loads(pathlib.Path(m.group(1)).read_text(encoding="utf-8"))
    q = [
        x
        for x in (d.get("quantities") or [])
        if isinstance(x.get("E"), (int, float)) and isinstance(x.get("firing"), (int, float))
    ]
    if len(q) < 20:
        return None
    E = [float(x["E"]) for x in q]
    fire = [float(x["firing"]) for x in q]
    recent = [st.mean(fire[max(0, i - 9) : i + 1]) for i in range(len(fire))]
    me, mr = st.mean(E), st.mean(recent)
    num = sum((a - me) * (b - mr) for a, b in zip(E, recent, strict=False))
    den = (sum((a - me) ** 2 for a in E) * sum((b - mr) ** 2 for b in recent)) ** 0.5
    return {
        "n": len(q),
        "corr": num / den if den else float("nan"),
        "E_med": st.median(E),
        "fire_med": st.median(fire),
        "E_last": E[-1],
    }


def main() -> int:
    a, b = load("A"), load("B")
    if not a or not b:
        print("两臂中至少一臂还没跑完")
        return 1
    for name, r in (("A 无供给", a), ("B 有供给", b)):
        print(
            f"  {name}：纪元 {r['n']} | corr(E, 近10发放) {r['corr']:+.3f} | "
            f"E 中位 {r['E_med']:.3f}（末 {r['E_last']:.3f}）| 发放中位 {r['fire_med']:.4f}"
        )
    ok = b["corr"] >= 0.30 and (b["corr"] - a["corr"]) >= 0.20
    print(f"  ⇒ G3 {'成立（供给把她的活动写进了能量账）' if ok else '不成立'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
