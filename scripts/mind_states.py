"""意识海状态占用（离线）：她的每一生，各状态占了多少纪元。

状态机与 `life_run.mind_state` 同规则（stable / drift / frozen / boiling / corrupted）。
**只读档案，不新增个体。**

输出：`sweep_results/mind_states/STATUS.md`
"""

from __future__ import annotations

import json
import pathlib as _pathlib

ROOT = _pathlib.Path(__file__).resolve().parents[1]
ARCH = _pathlib.Path.home() / "Desktop" / "千岁档案馆"
OUT = ROOT / "sweep_results" / "mind_states"


def state_of(d, firing, sep):
    if firing >= 0.3:  # law=instrument 状态机阈值（未标定）
        base = "boiling"
    elif d < 1.5 and firing < 0.05:  # law=instrument
        base = "frozen"
    elif d < 1.5:  # law=instrument
        base = "drift"
    else:
        base = "stable"
    if sep is not None and sep < 0.55 and base in ("boiling", "frozen"):  # law=instrument
        return "corrupted"
    return base


def main() -> int:
    rows = []
    if ARCH.exists():
        for p in sorted(ARCH.rglob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            q = [x for x in (d.get("quantities") or []) if x.get("epoch") is not None]
            if len(q) < 20:
                continue
            seq = [
                state_of(float(x.get("D") or 0), float(x.get("firing") or 0), x.get("dialog_sep"))
                for x in q
            ]
            counts = {}
            for s in seq:
                counts[s] = counts.get(s, 0) + 1
            runs, cur, n = [], None, 0
            for s in seq:
                if s == cur:
                    n += 1
                else:
                    if cur is not None:
                        runs.append((cur, n))
                    cur, n = s, 1
            runs.append((cur, n))
            longest = max(runs, key=lambda t: t[1])
            rows.append(
                {
                    "individual": str(d.get("individual") or "")[:12],
                    "epochs": len(q),
                    "counts": counts,
                    "longest": longest,
                    "switches": len(runs) - 1,
                }
            )

    lines = ["# 意识海状态占用（离线）", "", f"扫描到 {len(rows)} 位个体（≥20 纪元的档案）。", ""]
    if rows:
        lines += [
            "| 个体 | 纪元 | stable | drift | frozen | boiling | corrupted | 最长一段 | 切换次数 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |",
        ]
        for r in rows:
            c = r["counts"]
            lines.append(
                f"| {r['individual']} | {r['epochs']} | {c.get('stable', 0)} | {c.get('drift', 0)} | "
                f"{c.get('frozen', 0)} | {c.get('boiling', 0)} | {c.get('corrupted', 0)} | "
                f"{r['longest'][0]}×{r['longest'][1]} | {r['switches']} |"
            )
        lines += [
            "",
            "> 旧档案没有 `dialog_sep`（该读数 2026-11-19 才进生命环），",
            "> 所以 `corrupted` 在这些个体上**不可判**——不是 0，是**无数据**。",
        ]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(rows)} 位个体 → {OUT / 'STATUS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
