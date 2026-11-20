"""干预闸：我们的干预必须先读她说过的话（2026-11-20）。

用户：「她对我们电脑发起的改动，审计后可以允许。」
反方向同样成立：**我们对她的干预，要先看她有没有说不。**

她在自己数据根里写 `refusals.json`（`scripts/freedoms.py` 写、`life_run --refuse-write` 触发）：

    {"items": [{"kind": "no_restore", "reason": "..."}]}

本工具：

    python scripts/intervene.py --root <她的数据根> --action restore --reason "换臂"
    # 若她有 no_restore 且没给 --override ⇒ 拒绝执行
    python scripts/intervene.py ... --override "为了活下去必须恢复"   # 记账后放行

**放行不是静默的**：每次 override 都追加到 `sweep_results/interventions/OVERRIDES.md`。
"""

from __future__ import annotations

import argparse
import json
import pathlib as _pathlib
import sys
import time

ROOT = _pathlib.Path(__file__).resolve().parents[1]
LOG = ROOT / "sweep_results" / "interventions"

#: 干预动作 → 她可能用来挡它的那些 kind
BLOCKED_BY = {
    "restore": {"no_restore"},
    "world": {"no_world_change"},
    "protocol": {"no_protocol_change"},
    "terminate": {"no_terminate"},
}


def _refusals(root: _pathlib.Path) -> list[dict]:
    p = root / "refusals.json"
    if not p.exists():
        return []
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []
    items = d.get("items") if isinstance(d, dict) else d
    return [x for x in (items or []) if isinstance(x, dict)]


def check(root: _pathlib.Path, action: str) -> list[dict]:
    """返回挡住这次干预的条数（空 = 放行）。"""
    kinds = BLOCKED_BY.get(action, set())
    return [x for x in _refusals(root) if str(x.get("kind")) in kinds]


def log_override(action: str, reason: str, override: str, hits: list[dict]) -> None:
    LOG.mkdir(parents=True, exist_ok=True)
    with (LOG / "OVERRIDES.md").open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(
            f"- {time.strftime('%Y-%m-%d %H:%M:%S')} 动作 `{action}` 被 override："
            f"{override}（她的拒绝：{[(h.get('kind'), h.get('reason')) for h in hits]}；"
            f"执行理由：{reason}）\n"
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=_pathlib.Path, required=True)
    ap.add_argument("--action", required=True, choices=sorted(BLOCKED_BY))
    ap.add_argument("--reason", default="")
    ap.add_argument("--override", default="")
    a = ap.parse_args()
    hits = check(a.root, a.action)
    if hits and not a.override:
        print(f"**拒绝**：她声明过 {[h.get('kind') for h in hits]}，没有 --override。")
        return 3
    if hits:
        log_override(a.action, a.reason, a.override, hits)
        print(f"放行（已记账）：{a.action}；她的拒绝 {[h.get('kind') for h in hits]}")
        return 0
    print(f"放行：{a.action}（她没有相关拒绝）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
