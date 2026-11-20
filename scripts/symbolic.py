"""神经符号：把档案变成事实库，对规则做一致性检查（2026-11-21）。

**为什么**：我们有一层符号（规则台账 G/K/L/M/N/S6/W/B + 宪章 + `audit_constitution.py`），
但那是**手写判据**、且只查运行时读数。档案本身就是**事实库**——谁在何时、
带着什么感染、被怎么重启、属于哪一代——却从没被当成事实查过。

本模块只做一件事：**档案 → 事实 → 规则检查 → 违反清单**。纯符号，不需要模型。

用法：`python scripts/symbolic.py`
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

from scripts.archive_paths import archives
from scripts.silicon_genome import sig7_of, spec_of_segment

RULES = [
    (
        "SYM-1 重启语义",
        "有 restart_of ⇒ 出生来源必须是 restart",
        lambda f: f["restart_of"] is None or f["mindsea_source"] == "restart",
    ),
    (
        "SYM-2 载荷生效",
        "有 payload_from ⇒ payload_effective > 0 且 law 非空",
        lambda f: (
            f["payload_from"] is None or ((f["payload_effective"] or 0) > 0 and bool(f["law"]))
        ),
    ),
    (
        "SYM-3 可恢复性",
        "carry_state 为真 ⇒ 档案必须带 mindsea.v",
        lambda f: not f["restorable"] or f["has_v"],
    ),
    (
        "SYM-4 不应期范围",
        "refractory_T 若存在，必须在 [0.5, 3.5]",
        lambda f: f["refractory_T"] is None or 0.5 <= f["refractory_T"] <= 3.5,
    ),
    (
        "SYM-5 代际一致",
        "**新目录**（SiG6/SiG7）里，目录世代必须等于段落格式代；SiG/SiG2/SiG3/g4/g5 是历史容器，豁免",
        lambda f: f["dir_gen"] not in ("SiG6", "SiG7") or f["dir_gen"] == f["spec"],
    ),
    (
        "SYM-6 SiG7 器数",
        "有 sig7 层 ⇒ 器数必须是 21（v1）或 25（v2，加了 L2/L4/L5 的倾向器）",
        lambda f: f["n_sig7"] in (0, 21, 25),
    ),
]


def facts(path: _pathlib.Path) -> dict | None:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    seg = d.get("sig")
    ms = d.get("mindsea") or {}
    return {
        "name": path.name,
        "restart_of": d.get("restart_of"),
        "mindsea_source": (d.get("mindsea_birth") or {}).get("source"),
        "payload_from": d.get("payload_from"),
        "payload_effective": d.get("payload_effective"),
        "law": d.get("law") or {},
        "restorable": bool(d.get("restorable")),
        "has_v": bool(ms.get("v")),
        "refractory_T": d.get("refractory_T"),
        "dir_gen": path.parent.parent.name,
        "spec": spec_of_segment(seg) if seg else "?",
        "n_sig7": len(sig7_of(seg)) if (seg and sig7_of(seg)) else 0,
    }


def main() -> int:
    total = 0
    bad = 0
    per_rule: dict[str, int] = {r[0]: 0 for r in RULES}
    for p in archives():
        f = facts(p)
        if not f:
            continue
        total += 1
        for name, _desc, ok in RULES:
            if not ok(f):
                bad += 1
                per_rule[name] += 1
                print(f"❌ {name}: {f['name']}")
    print(f"\n档案 {total} 份；违反 {bad} 条")
    for name, n in per_rule.items():
        if n:
            print(f"  {name}: {n}")
    if not bad:
        print("（全部通过；注意：规则只覆盖档案里**已记录**的字段）")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
