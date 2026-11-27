"""读数覆盖审计：哪些字段在量、哪些是因为"没开开关"、哪些是数据本身退化。

**为什么需要**（2026-11-27 审计）：把"零"一律读成"没接线"会错——
`spec_ent` / `multi` 是**每纪元无条件计算**的，恒零只说明那一生的发放是平的；
`D_dev` / `S` / `C` 才真的要 `--rank-coherence 1`。

用法：python scripts/readout_coverage.py
"""

from __future__ import annotations

import collections
import json
import pathlib
import sys

ARC = pathlib.Path(r"C:\Users\离中梦蝶\Desktop\千岁档案馆\SiG7\arc")
#: 字段 → 需要什么开关（None = 无条件计算）
GATED = {
    "D_dev": "--rank-coherence 1",
    "S": "--rank-coherence 1",
    "C": "--rank-coherence 1",
    "rho_purity": "--rank-coherence 1",
    "self_fraction": "某种自/外部驱动的臂",
    "counter_field": "--counter-field 1 且 g_take∈(0,1)",
    "echo_from": "--echo-from <档案>",
    "dialog_resp": "LLM/对话通路",
}
FREE = ("spec_ent", "multi", "basins", "firing", "D", "E")


def main() -> int:
    files = sorted(ARC.glob("*-final.json"))
    present = collections.Counter()
    nonzero = collections.Counter()
    n = 0
    for f in files:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        n += 1
        q = d.get("quantities") or []
        for k in list(GATED) + list(FREE):
            vals = [x.get(k) for x in q if k in x]
            if vals:
                present[k] += 1
                if any(isinstance(v, (int, float)) and v != 0 for v in vals):
                    nonzero[k] += 1
    print(f"档案 {n} 份")
    print(f"{'字段':16s}{'出现':>6s}{'有非零':>8s}  说明")
    for k in FREE:
        print(
            f"{k:16s}{present[k]:6d}{nonzero[k]:8d}  无条件计算；恒零 = 数据退化（发放平），不是没接线"
        )
    for k, why in GATED.items():
        print(f"{k:16s}{present[k]:6d}{nonzero[k]:8d}  需要：{why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
