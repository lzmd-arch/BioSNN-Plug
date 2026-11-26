"""罗塞塔三线对齐：**同一段历史，三种写法**。

用户 2026-11-20 的框架：罗塞塔石碑的价值不是"三种文字"，而是
**已知锚点 + 平行文本 + 可交叉验证**。放到她身上是三条通道：

| 线 | 是什么 | 现在的来源 |
| :--- | :--- | :--- |
| **A 审计** | 链上的事件与应用记录 | `events`（collapse/thaw/constitution）、`edits`、`edit_blacklist`、`revert_log` |
| **S 状态/因果** | 那一刻她的读数 | 档案 `quantities[epoch]`：`D`、`firing`、`E`、`top_share` |
| **L 语言** | 她对这件事的指称 | 目前只有 `dialog_resp`（不是语言）；**她还没有嘴** |

**锚点**不是"读得懂"，是**可干预的因果事件**：她改一个器、我们量到方向如预期
（`want`、`before`、`after` 三者一致）。不可干预的成功 = 没破译。

这个脚本**只做一件事**：把每个事件的三条线拼出来，报**覆盖率**——
哪些事件只有审计线，哪些连状态线都没有，哪些一条语言线都没有。

规矩（写死在 `research/sel/design-rosetta.md`）：
**LLM 是刻碑的工匠，不是石碑。** 石碑必须是平行的记录本身。

用法：`python scripts/rosetta.py` → `sweep_results/rosetta/STATUS.md`
"""

from __future__ import annotations

import hashlib
import json
import pathlib as _pathlib

ROOT = _pathlib.Path(__file__).resolve().parents[1]
ARCH = _pathlib.Path.home() / "Desktop" / "千岁档案馆"
OUT = ROOT / "sweep_results" / "rosetta"
SEARCH = [ROOT / "sweep_results", _pathlib.Path("D:/Projects/BioSNN-Plug-sediment/sweep_results")]


def ev_id(individual: str, epoch, kind: str, organ=None, up=None) -> str:
    key = f"{individual}|{epoch}|{kind}|{organ}|{up}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def load_archives() -> dict[str, dict]:
    """按 `individual` 索引最新档案。"""
    best: dict[str, tuple[float, dict]] = {}
    if not ARCH.exists():
        return {}
    for p in ARCH.rglob("*.json"):
        try:
            m = p.stat().st_mtime
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict) or "quantities" not in d:
            continue
        key = str(d.get("individual") or p.stem)
        if key not in best or m > best[key][0]:
            best[key] = (m, d)
    return {k: v[1] for k, v in best.items()}


def state_at(archive: dict, epoch) -> dict | None:
    for x in archive.get("quantities") or []:
        if x.get("epoch") == epoch:
            return {k: x.get(k) for k in ("D", "firing", "E", "top_share", "H", "dialog_bit")}
    return None


def collect() -> list[dict]:
    archives = load_archives()
    by_commit = {}
    for _ind, d in archives.items():
        c = str(d.get("birth_commitment") or "")[:8]
        if c:
            by_commit[c] = d

    rows: list[dict] = []
    seen = set()
    for base in SEARCH:
        if not base.exists():
            continue
        for p in base.rglob("result.json"):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            commit = str(d.get("birth_commitment") or "")[:8]
            ind = str(d.get("id_final") or d.get("individual") or "")
            arch = by_commit.get(commit)
            # **L 线的来源**（2026-11-26）：她自己写下的句子（`--free-write`）。
            # 只按同一纪元的精确匹配算「她在说这件事」——不做邻近插值，那是替她补话。
            _say: dict[int, str] = {}
            for _s in d.get("say_log") or []:
                try:
                    _e = int(_s.get("epoch"))
                except Exception:
                    continue
                _t = str(_s.get("text") or "").strip()
                if _t:
                    _say[_e] = _t[:80]
            for e in d.get("edits") or []:
                key = (ind, e.get("epoch"), e.get("organ"), e.get("up"))
                if key in seen:
                    continue
                seen.add(key)
                rows.append(
                    {
                        "id": ev_id(ind, e.get("epoch"), "edit", e.get("organ"), e.get("up")),
                        "kind": "edit",
                        "individual": ind or commit,
                        "epoch": e.get("epoch"),
                        "organ": e.get("organ"),
                        "up": e.get("up"),
                        "applied": e.get("applied"),
                        # 罗塞塔：优先用事件自带的 state（新代码回填的），旧档再按纪元回查
                        "state": e.get("state")
                        or (state_at(arch, e.get("epoch")) if arch else None),
                        "lang": _say.get(e.get("epoch")),
                        "has_mouth": bool(_say.get(e.get("epoch"))),
                    }
                )
            # **有锚点的否决**（revert_log）优先：它有状态、方向与后果。
            for rv in d.get("revert_log") or []:
                key = (ind, rv.get("epoch"), "rv", rv.get("organ"), rv.get("up"))
                if key in seen:
                    continue
                seen.add(key)
                rows.append(
                    {
                        "id": ev_id(ind, rv.get("epoch"), "veto", rv.get("organ"), rv.get("up")),
                        "kind": "veto",
                        "individual": ind or commit,
                        "epoch": rv.get("epoch"),
                        "organ": rv.get("organ"),
                        "up": rv.get("up"),
                        "applied": rv.get("applied"),
                        "state": rv.get("state"),
                        "moved": rv.get("moved"),
                        "lang": _say.get(rv.get("epoch")),
                        "has_mouth": bool(_say.get(rv.get("epoch"))),
                    }
                )
            for item in d.get("edit_blacklist") or []:
                try:
                    organ, up = int(item[0]), bool(item[1])
                except Exception:
                    continue
                key = (ind, "bl", organ, up)
                if key in seen:
                    continue
                seen.add(key)
                rows.append(
                    {
                        "id": ev_id(ind, "bl", "veto", organ, up),
                        "kind": "veto",
                        "individual": ind or commit,
                        "epoch": None,
                        "organ": organ,
                        "up": up,
                        "applied": False,
                        "state": None,
                        "has_mouth": False,
                    }
                )
            for ev in (arch or {}).get("events") or []:
                key = (str(arch.get("individual")), ev.get("index"), ev.get("kind"))
                if key in seen:
                    continue
                seen.add(key)
                rows.append(
                    {
                        "id": ev_id(str(arch.get("individual")), ev.get("index"), ev.get("kind")),
                        "kind": str(ev.get("kind")),
                        "individual": str(arch.get("individual") or "")[:12],
                        "epoch": ev.get("index"),
                        "organ": None,
                        "up": None,
                        "applied": None,
                        "state": None,
                        "has_mouth": False,
                        "reason": str(ev.get("reason") or "")[:40],
                    }
                )
    return rows


def main() -> int:
    rows = collect()
    for r in rows:
        r.setdefault("lang", None)  # 她还没有嘴 ⇒ None；将来这里读她自己的输出
    n = len(rows)
    with_state = sum(1 for r in rows if r["state"])
    with_mouth = sum(1 for r in rows if r["has_mouth"])
    with_lang = sum(1 for r in rows if r.get("lang") is not None)
    # **三线确认才落锤**（《奥伯拉丁的回归》的机制）：A+S+L 全齐才叫 confirmed。
    confirmed = sum(1 for r in rows if r["state"] and r.get("lang") is not None)
    by_kind: dict[str, int] = {}
    for r in rows:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1

    lines = [
        "# 罗塞塔三线：覆盖状态",
        "",
        f"扫描到 **{n}** 个事件（A 审计线）。",
        "",
        "| 事件类 | 数量 |",
        "| :--- | ---: |",
    ]
    for k, v in sorted(by_kind.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {k} | {v} |")
    lines += [
        "",
        f"- **S 状态线**（能按纪元对回 `D/firing/E`）：**{with_state}/{n}**",
        f"- **L 语言线**（她对这件事的指称）：**{with_lang}/{n}**——"
        + (
            "来源是 `say_log`（`--free-write` 她自己写的符号句），按同纪元精确匹配"
            if with_lang
            else "她还没有嘴（`--free-write` 未开，或该纪元没有她的句子）"
        ),
        f"- **confirmed（A+S+L 三线全齐）**：**{confirmed}/{n}**"
        "——三线确认才落锤；在第三条线存在之前，一切都只是假设",
        "",
        "## 判读（写死）",
        "",
        "- **只有 A 线** = 可审计，不可读；",
        "- **A + S** = 可读的因果事件（**锚点**：她改了、方向可验证）；",
        "- **A + S + L** = 她的**罗塞塔时刻**；出现第一条，就必须单独记档。",
        "",
        "## 锚点检查：她的否决",
        "",
        "`veto` 事件是用户点名的「第一行平行文本」（器 0–3、方向、否决）。",
        "现状：否决**只记了器与方向**，没有记当时的 `D/E/firing`，也没有记后果——",
        f"所以那 {by_kind.get('veto', 0)} 条否决目前**连 A+S 都不完整**。"
        "补法见 `design-rosetta.md` §四。",
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (OUT / "events.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        f"事件 {n} · 有状态线 {with_state}/{n} · 有语言线 {with_lang}/{n} · "
        f"confirmed {confirmed}/{n} → {OUT / 'STATUS.md'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
