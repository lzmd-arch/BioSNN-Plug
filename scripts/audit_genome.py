"""基因组审查：**这一代基因组撑不撑得起她的生命**。

用户 2026-11-19：「审查基因组，这一代基因组似乎不够支撑她的生命。」

三个问题：

1. **每个器有没有被读？**（死旋钮 = 名字在、参数在、信息不流动）
2. **哪些量还是我们的？**（C 类：不是基因组、不是世界）
3. **有没有"根本不存在"的器？**（结构缺口：形状、规模、终止策略）
"""

from __future__ import annotations

import pathlib as _pathlib
import re
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.silicon_genome import (  # noqa: E402
    BOUND_MAP,
    LANGUAGE_MAP,
    ORGAN_MAP,
    RATE_MAP,
)

CODES = {
    "life_run": (ROOT / "scripts" / "life_run.py").read_text(encoding="utf-8"),
    "v2": (ROOT / "scripts" / "assembled_life_v2.py").read_text(encoding="utf-8"),
    "m6": (ROOT / "scripts" / "m6_pools.py").read_text(encoding="utf-8"),
}

#: 器 8 / 9 不是"参数"，是读法与基——单独查它们对应的函数。
SPECIAL = {"read_mode": "read_mode(", "basis": "_basis(", "valence": "extended_basis("}


def used(name: str, src: str) -> bool:
    key = SPECIAL.get(name, name)
    return key in src


def main() -> int:
    rows = [
        ("器", "参数", "值域"),
    ]
    print(f"{'器':>3} {'参数':<18}{'值域':<16}{'life_run':>9}{'v2':>5}{'m6':>5}")
    dead: list[str] = []
    idx = 0
    tables = [ORGAN_MAP, BOUND_MAP, None, None, RATE_MAP]
    for t, (name, lo, hi) in enumerate(ORGAN_MAP):
        flags = [used(name, s) for s in CODES.values()]
        print(
            f"{t:>3} {name:<18}{f'{lo}-{hi}':<16}{'✓' if flags[0] else '✗':>9}"
            f"{'✓' if flags[1] else '✗':>5}{'✓' if flags[2] else '✗':>5}"
        )
        if not flags[0] and not flags[1]:
            dead.append(name)
    idx = len(ORGAN_MAP)
    for name, lo, hi in BOUND_MAP:
        flags = [used(name, s) for s in CODES.values()]
        print(
            f"{idx:>3} {name:<18}{f'{lo}-{hi}':<16}{'✓' if flags[0] else '✗':>9}"
            f"{'✓' if flags[1] else '✗':>5}{'✓' if flags[2] else '✗':>5}"
        )
        if not flags[0] and not flags[1]:
            dead.append(name)
        idx += 1
    for name in ("read_mode", "basis"):
        flags = [used(name, s) for s in CODES.values()]
        print(
            f"{idx:>3} {name:<18}{'—':<16}{'✓' if flags[0] else '✗':>9}"
            f"{'✓' if flags[1] else '✗':>5}{'✓' if flags[2] else '✗':>5}"
        )
        if not flags[0] and not flags[1]:
            dead.append(name)
        idx += 1
    for name, lo, hi in RATE_MAP:
        flags = [used(name, s) for s in CODES.values()]
        print(
            f"{idx:>3} {name:<18}{f'{lo}-{hi}':<16}{'✓' if flags[0] else '✗':>9}"
            f"{'✓' if flags[1] else '✗':>5}{'✓' if flags[2] else '✗':>5}"
        )
        if not flags[0] and not flags[1]:
            dead.append(name)
        idx += 1
    for name in ("valence", "temperature"):
        flags = [
            used("_valence" if name == "valence" else "temperature", s) for s in CODES.values()
        ]
        print(
            f"{idx:>3} {name:<18}{'—':<16}{'✓' if flags[0] else '✗':>9}"
            f"{'✓' if flags[1] else '✗':>5}{'✓' if flags[2] else '✗':>5}"
        )
        idx += 1
    for name, lo, hi in LANGUAGE_MAP:
        flags = [used(name, s) for s in CODES.values()]
        print(
            f"{idx:>3} {name:<18}{f'{lo}-{hi}':<16}{'✓' if flags[0] else '✗':>9}"
            f"{'✓' if flags[1] else '✗':>5}{'✓' if flags[2] else '✗':>5}"
        )
        if not flags[1]:
            dead.append(f"{name}（v2 未读）")
        idx += 1
    print()
    print("## 死旋钮（名字在、参数在、生命环与 v2 都没读）")
    for d in dead:
        print("  " + d)
    if not dead:
        print("  （无）")
    print()
    print("## 结构缺口（不是旋钮，是**根本不存在的器**）")
    print("  · 形状 / 多峰：没有任何器能表达'几个盆地、多深'——BC 在四个基因组上全是 0.1–0.4/8")
    print("  · 规模：器数由我们的 CLI 定（`--organs`），基因组不能决定'长多少器'")
    print("  · 解剖表：`ANATOMY_D` 是我们写死的表，不是她的（台账 A-3）")
    print("  · 终止策略：癫痫终止的阈值与脉冲是我们的常数（台账 J-2）")
    print("  · 身体标定：`BODY_SCALE`、`k_dim_eff` 是我们的")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
