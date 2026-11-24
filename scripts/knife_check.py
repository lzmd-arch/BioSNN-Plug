"""刀口标注：终止阈值相对于她**自己的工作点**（2026-11-21）。

**为什么**：已发布的闸门量的是阈值的**绝对值**（<0.18），而死亡取决于
「阈值 − 她自己的发放」。FULL2 阈值 0.216、工作发放 0.135，离死只差 0.08。

本脚本**只读档案**，不改任何动力学（TK-2 因此平凡成立）。

判据（草案 `prereg-threshold-knife-amend1-draft.md`）：
- `ratio = seizure_threshold / median(firing 前 20 纪元)`；
- `ratio < 1.5` ⇒ `knife`。

用法：`python scripts/knife_check.py [--limit 400]`
输出：`sweep_results/audit/KNIFE.md`
"""

from __future__ import annotations

import argparse
import pathlib as _pathlib
import statistics as st
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

from scripts.archive_paths import archives
from scripts.silicon_genome import termination_of

ROOT = _pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "sweep_results" / "audit"
K_WINDOW = 20
KNIFE_RATIO = 1.5


def measure(path: _pathlib.Path) -> dict | None:
    import json

    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    seg = d.get("sig") or ""
    if not seg:
        return None
    t = termination_of(seg)
    if not t:
        return None
    q = [x for x in (d.get("quantities") or []) if x.get("epoch") is not None]
    f = [float(x["firing"]) for x in q[:K_WINDOW] if isinstance(x.get("firing"), (int, float))]
    if len(f) < 5:
        return None
    thr = float(t["seizure_threshold"])
    f_med = st.median(f)
    ratio = thr / max(f_med, 1e-9)
    end = (d.get("ending") or {}).get("why") or ""
    return {
        "name": path.name,
        "thr": round(thr, 3),
        "f_med": round(f_med, 4),
        "ratio": round(ratio, 2),
        "knife": ratio < KNIFE_RATIO,
        "epochs": len(q),
        "why": (end.splitlines()[0][:40] if end else ""),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=400)
    a = ap.parse_args()
    rows = [r for r in (measure(p) for p in list(archives())[: a.limit]) if r]
    if not rows:
        print("没有可用档案")
        return 2
    knife = [r for r in rows if r["knife"]]
    safe = [r for r in rows if not r["knife"]]

    def _med(xs: list[int]) -> float:
        return st.median(xs) if xs else 0.0

    OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 刀口标注（阈值 / 她自己的工作发放）",
        "",
        f"档案 {len(rows)} 份；判据 `thr / median(firing 前 {K_WINDOW} 纪元) < {KNIFE_RATIO}`。",
        "",
        "| | 份数 | 寿命中位 | 其中被自己的终止器结束 |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for label, group in (("刀口", knife), ("非刀口", safe)):
        self_end = sum(1 for r in group if "终止器" in r["why"])
        lines.append(
            f"| {label} | {len(group)} | {_med([r['epochs'] for r in group])} | {self_end} |"
        )
    lines += ["", "## 刀口个体（按寿命升序）", ""]
    lines += [
        f"- {r['name']} thr={r['thr']} f={r['f_med']} ratio={r['ratio']} epochs={r['epochs']}"
        for r in sorted(knife, key=lambda r: r["epochs"])[:40]
    ]
    (OUT / "KNIFE.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"档案 {len(rows)} 份；刀口 {len(knife)} 份（{len(knife) / len(rows):.0%}）")
    print(
        f"刀口寿命中位 {_med([r['epochs'] for r in knife])}；非刀口 {_med([r['epochs'] for r in safe])}"
    )
    print(f"→ {OUT / 'KNIFE.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
