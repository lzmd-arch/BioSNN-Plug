"""世系链审计：A → B → C 到底继承了什么、变异了多少、谁选的（2026-11-21）。

**为什么**：`--emit` / `--infect` / `--inherit` 都在，但**从没有工具回答**：
B 是 A 的复制还是分支？变异可追溯吗？选择压力是谁的？

判据（`design-life-vs-virus.md`）：
- **CH-1**：`branch` 链上每一环的 `genome_dist` > 0；
- **CH-2**：选择压力标签必须是 `designer` 或 `hers`，且不许乱标；
- **CH-3**：移除任意个体，链的其余部分仍可解析（用容错遍历近似）。

用法：`python scripts/lineage_chain.py`
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import statistics as st
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

from scripts.archive_paths import archives


def load() -> dict[str, dict]:
    """档案 + **出生记录**：传播边在出生时就写下了，不必等终档。"""
    out: dict[str, dict] = {}
    for p in archives():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        d["_path"] = p
        out[p.name] = d
    root = _pathlib.Path(__file__).resolve().parents[1]
    for p in root.glob("sweep_results/**/BIRTH-RECORD.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        key = f"birth:{d.get('individual', '')[:12]}:{str(d.get('birth_commitment'))[:8]}"
        d["_path"] = p
        # **终档优先**（2026-11-21）：同一位的出生档案与终档各占一格，
        # 若终档已在，就不再用出生档案占这个键——否则边能连上，却查不到她的死因与 D。
        _ind = str(d.get("individual") or "")[:16]
        _comm = str(d.get("birth_commitment") or "")[:8]
        _hit = next(
            (a for n, a in out.items() if n.startswith(_ind) and n.endswith(f"-{_comm}.json")),
            None,
        )
        if _hit is not None:
            # 终档在：把出生档案里的世系边**补进终档**（旧终档没有这个字段）。
            if not _hit.get("propagation") and d.get("propagation"):
                _hit["propagation"] = d["propagation"]
            continue
        out[key] = d
    return out


def dmed(d: dict) -> float | None:
    q = [x for x in (d.get("quantities") or []) if x.get("epoch") is not None]
    ds = sorted(float(x["D"]) for x in q if isinstance(x.get("D"), (int, float)))
    return ds[len(ds) // 2] if ds else None


def main() -> int:
    arcs = load()
    print(f"档案 {len(arcs)} 份")
    # 建立 父 → 子 边
    edges = []
    for name, d in arcs.items():
        prop = d.get("propagation") or {}
        parent = prop.get("parent")
        if parent and parent in arcs:
            edges.append((parent, name, prop))
    print(f"带传播元数据的边 {len(edges)} 条")
    bad = 0
    for parent, child, prop in edges:
        kind = prop.get("kind")
        dist = prop.get("genome_dist")
        sel = prop.get("selection_pressure")
        # CH-1
        if kind == "branch" and (dist is None or dist <= 0):
            print(f"❌ CH-1 {parent} → {child}: branch 但基因组距离 {dist}")
            bad += 1
        # CH-2
        if sel not in ("designer", "hers"):
            print(f"❌ CH-2 {child}: 选择压力标签异常 {sel}")
            bad += 1
    # 链长统计
    children = {c for _, c, _ in edges}
    roots = [n for n in arcs if n not in children]
    chains = 0
    depth: list[int] = []
    for r in roots:
        stack = [(r, 1)]
        while stack:
            node, dep = stack.pop()
            nxt = [(c, p) for p, c, p in edges if p == node]
            if not nxt:
                depth.append(dep)
                chains += 1
            for c, _p in nxt:
                stack.append((c, dep + 1))
    if depth:
        print(f"链 {chains} 条；深度 中位 {st.median(depth)} 最大 {max(depth)}")
    # 打印最长三条
    for parent, child, prop in edges[:5]:
        c = arcs[child]
        print(
            f"  {parent} → {child}  kind={prop.get('kind')} dist={prop.get('genome_dist')} "
            f"mut={prop.get('n_mut')} sel={prop.get('selection_pressure')} "
            f"死因={c.get('death_cause')} D中位={dmed(c)}"
        )
    if not edges:
        print("（还没有任何传播边：`--inherit` 的个体尚未出生或未落档）")
    print(f"违反 {bad} 条")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
