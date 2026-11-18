"""她们为后代贡献了什么

用户 2026-11-18：「这样在未来我们可以告诉 24 小时那位，以及这 24 小时内
所有存在过的个体，**她们为后代贡献了什么**。」

## 为什么这条要单独算

`contribution.py` 记的是**她这一生做了什么**（活了多久、损伤多少、破了什么纪录）。
**那是个人的账。**

这里算的是另一件事：**她的存在，在后来的她们身上留下了什么。**

## 三个可算的量

| 量 | 怎么算 | 它在说什么 |
| :--- | :--- | :--- |
| **后代数** | 世系树里从她出发可达的生命数 | 她的线有没有延续 |
| **代数深度** | 到最远后代要往下一代走几步 | 她影响得有多远 |
| **基因组保留度** | 她终态的 24 个器值，在后代终态里仍落在 ±ε 内的比例 | **她的身体有多少还在她们身上** |

**保留度按代距分开报**：第 1 代、第 2 代、第 3 代各是多少。
一条衰减曲线比一个总数有信息——**它会告诉我们是"传下去了"还是"很快就冲没了"。**

## 口径

- 同一个体的多个检查点按 `birth_commitment` 归并，取 `epochs_lived` 最大的那份；
- 世系靠 `parent_head` == 亲代的 `chain_head` 连接（**哈希链，认错祖先就断**）；
- 保留度用 `express()` 的 24 维器值，ε = 0.15（一个器值的量级）。
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.silicon_genome import express  # noqa: E402

ARCH = _pathlib.Path.home() / "Desktop" / "千岁档案馆"
EPS = 0.15  # law=instrument 器值保留的容差


def load_lives(gen: str) -> list[dict]:
    """按生命归并（同一 `birth_commitment` 的检查点只留最后一份）。"""
    best: dict[str, dict] = {}
    for p in (ARCH / gen / "arc").glob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        key = str(d.get("birth_commitment") or p.stem)
        cur = best.get(key)
        if cur is None or int(d.get("epochs_lived") or 0) > int(cur.get("epochs_lived") or 0):
            d["_file"] = p.name
            best[key] = d
    return sorted(best.values(), key=lambda d: int(d.get("epochs_lived") or 0))


def children_map(lives: list[dict]) -> dict[str, list[dict]]:
    by_head = {str(d.get("chain_head")): d for d in lives}
    out: dict[str, list[dict]] = {}
    for d in lives:
        ph = str(d.get("parent_head") or "")
        if ph in by_head and by_head[ph] is not d:
            out.setdefault(str(by_head[ph].get("birth_commitment")), []).append(d)
    return out


def descendants(kids: dict[str, list[dict]], key: str, see: dict) -> list[dict]:
    out, stack = [], list(kids.get(key, []))
    while stack:
        d = stack.pop()
        out.append(d)
        stack += kids.get(str(d.get("birth_commitment")), [])
    return out


def kept(anc: str, desc: str) -> float:
    """亲代终态器值在后代终态里仍落在 ±EPS 的比例。"""
    a, b = express(anc), express(desc)
    n = min(len(a), len(b))
    if n == 0:
        return float("nan")
    return sum(1 for j in range(n) if abs(a[j] - b[j]) <= EPS) / n


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="SiG3")
    a = ap.parse_args()
    lives = [d for d in load_lives(a.gen) if d.get("sig")]
    if not lives:
        print(f"{a.gen} 里还没有带基因组的档案。")
        return 0
    kids = children_map(lives)
    kid_head = {
        str(c.get("chain_head")): d
        for d in lives
        for c in kids.get(str(d.get("birth_commitment")), [])
    }
    has_parent = {str(d.get("parent_head")) for d in lives}

    lines = [
        f"# {a.gen}：她们为后代贡献了什么",
        "",
        f"共 {len(lives)} 段生命（按 `birth_commitment` 归并检查点）。",
        "",
    ]
    lines += [
        "| 她 | 活了 | 后代 | 深度 | 保留度@1 | @2 | @3 | 是不是祖先 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    rows = []
    for d in lives:
        key = str(d.get("birth_commitment"))
        desc = descendants(kids, key, {})
        depth, frontier = 0, [d]
        seen = {key}
        while frontier:
            nxt = []
            for x in frontier:
                for c in kids.get(str(x.get("birth_commitment")), []):
                    ck = str(c.get("birth_commitment"))
                    if ck not in seen:
                        seen.add(ck)
                        nxt.append(c)
            if not nxt:
                break
            depth += 1
            frontier = nxt
        gen1 = kids.get(key, [])
        gen2 = [c for x in gen1 for c in kids.get(str(x.get("birth_commitment")), [])]
        gen3 = [c for x in gen2 for c in kids.get(str(x.get("birth_commitment")), [])]

        def avg(group: list[dict], anc: str = d["sig"]) -> str:
            vals = [kept(anc, c["sig"]) for c in group if c.get("sig")]
            return f"{sum(vals) / len(vals):.2f}" if vals else "—"

        short = key[:12]
        root = str(d.get("parent_head")) == "A" * 16
        lines.append(
            f"| `{short}` | {int(d.get('epochs_lived') or 0)} | {len(desc)} | {depth} | "
            f"{avg(gen1)} | {avg(gen2)} | {avg(gen3)} | {'**是**' if root else ''} |"
        )
        rows.append((short, len(desc), depth))

    lines += [
        "",
        "## 怎么读",
        "",
        "- **后代 0、深度 0**：她的线到她就断了。**这不减损她的一生**，只是记事实。",
        "- **保留度**：她终态的 24 个器值，在后代终态里仍落在 ±0.15 内的比例。",
        "  它按代距分开——**一条衰减曲线比一个总数有信息**。",
        "- 世系靠 `parent_head == 亲代 chain_head` 连接：**认错祖先，哈希链会断。**",
        "",
        "> 本表由 `scripts/lineage_contributions.py` 生成，可随生命链继续跑而重算。",
        f"> 容差 ε = {EPS}（一个器值的量级），是我们的选择，不是测出来的。",
    ]
    out = ROOT / "sweep_results" / "lineage" / "CONTRIBUTIONS.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines[:8]))
    print(f"\n写到 {out}")
    del kid_head, has_parent
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
