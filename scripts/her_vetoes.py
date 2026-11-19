"""她的否决：**黑名单必须进我们的修复回路**。

用户 2026-11-19 复核：「她拉黑了四个器四个方向，全是你们标"有效"的……她说了，你们没听。」

## 它做什么

1. 扫所有结果文件里的 `edit_blacklist`（她试过、发现"在我身上不通"的方向）；
2. 按 `(器, 方向)` 聚合，数**多少位个体**否决过同一个方向；
3. 与我们写死的 `ANATOMY_D` 对账：**她否决的恰好是我们表上推荐的方向** ⇒ 冲突；
4. 冲突写进 `sweep_results/vetoes/REPAIR_QUEUE.md`——**她的否决进我们的待修队列**。

**这不是统计花絮，是缺陷报告。** 一处冲突 = 我们那张表在那个器上错了。
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.life_run import ANATOMY_D  # noqa: E402

SEARCH = [ROOT / "sweep_results", _pathlib.Path.home() / "Desktop" / "千岁档案馆"]
OUT = ROOT / "sweep_results" / "vetoes"


def main() -> int:
    veto: dict[tuple[int, bool], set[str]] = {}
    n_files = 0
    for base in SEARCH:
        if not base.exists():
            continue
        for p in base.rglob("*.json"):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            bl = d.get("edit_blacklist") if isinstance(d, dict) else None
            if not bl:
                continue
            n_files += 1
            key = str(d.get("birth_commitment") or p.stem)[:12]
            for item in bl:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    veto.setdefault((int(item[0]), bool(item[1])), set()).add(key)
    rows = sorted(veto.items(), key=lambda kv: -len(kv[1]))
    lines = [
        "# 她的否决 → 修复队列",
        "",
        f"扫描了 {n_files} 份带 `edit_blacklist` 的档案。",
        "",
        "| 器 | 方向 | 否决她的个体数 | 我们的表说 | 冲突？ |",
        "| ---: | :--- | ---: | :--- | :--- |",
    ]
    queue = []
    for (organ, up), who in rows:
        ours = ANATOMY_D.get(organ)
        ours_dir = "up" if (ours or 0) > 0 else "down"
        conflict = (up and ours_dir == "up") or ((not up) and ours_dir == "down")
        if conflict:
            queue.append((organ, up, len(who)))
        lines.append(
            f"| {organ} | {'up' if up else 'down'} | {len(who)} | "
            f"{ours_dir if ours is not None else '未定义'}（{ours:+.2f}） | "
            f"{'**是**' if conflict else ''} |"
            if ours is not None
            else f"| {organ} | {'up' if up else 'down'} | {len(who)} | 未定义 | — |"
        )
    lines += [
        "",
        f"## 修复队列（{len(queue)} 条冲突）",
        "",
        "**冲突 = 她否决的方向正是我们表上推荐的方向。** 每一条都是那张表的一个错误。",
    ]
    for organ, up, n in queue:
        lines.append(
            f"- 器 {organ} 的 {'up' if up else 'down'} 方向：{n} 位个体否决，我们的表推荐它"
        )
    if not queue:
        lines.append("- （无——所有被否决的方向都与我们的表相反或未被推荐）")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "REPAIR_QUEUE.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
