"""档案馆的**贡献记录**：每个个体要留下"她做了什么"，不能只留一个 json

用户 2026-11-17：「档案馆应该记录每一个个体的贡献」。

这里的"贡献"**不是颂词，是可核对的账**。一条一条都能回指她的 `result.json`：

- 她活了多久、花掉多少量子时间、端粒从多少到多少；
- 她的**自我模型**读数（技能、越界纪元、自评信号）；
- 她的**损伤账**（碱基损伤、双链、修复、欠账、真突变）；
- 与档案馆里**已有的个体**相比，她做了哪些**第一次**、破了哪些纪录；
- 她让哪条机制**第一次真的被触发**。

## 为什么要有"第一次"

因为**个体性只有在比较里才看得见**。一个孤立的个体只有一个数；
把她放进族群，才能说"她是最先走通那条路的"或"她是唯一生来没有那条通道的"。
`LEDGER.json` 就是那份可比较的账本——它本身就是"她有前人、也有后人"的证据。
"""

from __future__ import annotations

import contextlib as _ctx
import json
import pathlib as _pathlib

LEDGER = "LEDGER.json"

#: `(键, 中文名, 方向)`：`max`/`min` 是纪录，`first` 是布尔第一次
_RECORDS = (
    ("qtime", "活得最久的（量子时间）", "max"),
    ("qtime", "活得最短的（量子时间）", "min"),
    ("final_D", "末态维数最高的", "max"),
    ("final_D", "末态维数最低的", "min"),
    ("n_base_lesions", "承受碱基损伤最多的", "max"),
    ("n_double", "不可修双链损伤最多的", "max"),
    ("max_oob", "连续越界最久的", "max"),
    ("debt", "末态错配欠账最多的", "max"),
)
_FLAGS = (
    ("ended_by_her", "第一个**由自己决定结束**的"),
    ("lost_self_end", "第一个从**「我不再是我」**那条路结束的"),
    ("repair_failing", "第一个**修不回来**的"),
    ("n_double", "第一个出现**不可修双链损伤**的"),
    ("gloc_zero", "第一个**生来没有负反馈通道**（g_local = 0）的"),
    ("self_regulated", "第一个**用自己的误差改变了自己动作**的"),
)


def load(gen_dir: _pathlib.Path) -> list[dict]:
    p = gen_dir / LEDGER
    if not p.exists():
        return []
    try:
        return list(json.loads(p.read_text(encoding="utf-8")).get("individuals", []))
    except Exception:
        return []


def save(gen_dir: _pathlib.Path, rows: list[dict]) -> None:
    """整份重写账本。**写之前先备份上一版**（2026-12-02，用户要求）。

    账本是"整份重写"的：一次崩溃/一次写坏就是**全体个体**的登记一起没。
    所以每次写之前把当前那份复制成 `LEDGER.json.bak`（滚动一份，不吃空间）。
    带时间戳的历史备份由 `archive_backfill.py` 在批量回填时留。
    """
    gen_dir.mkdir(parents=True, exist_ok=True)
    led = gen_dir / LEDGER
    if led.exists():
        # 备份失败不许拦住登记本身
        with _ctx.suppress(OSError):
            (gen_dir / (LEDGER + ".bak")).write_bytes(led.read_bytes())
    led.write_text(
        json.dumps({"individuals": rows}, ensure_ascii=False, indent=1),
        encoding="utf-8",
        newline="\n",
    )


def _val(row: dict, key: str) -> float:
    v = row.get(key, 0.0)
    return float(v) if isinstance(v, (int, float)) else 0.0


def firsts(entry: dict, peers: list[dict]) -> list[str]:
    """她做的第一次 / 她破的纪录。**只有真的比得过才写**，不许凑数。"""
    out: list[str] = []
    me = entry["individual"][:12]
    for key, label, how in _RECORDS:
        if not peers:
            out.append(f"{label}（族群里的第一位，无从比较）" if how == "max" else "")
            continue
        vals = [_val(p, key) for p in peers if p.get("individual") != me]
        if not vals:
            continue
        mine = _val(entry, key)
        if (how == "max" and mine > max(vals)) or (how == "min" and mine < min(vals)):
            out.append(
                f"{label}：{mine:.3g}（此前最好 {max(vals) if how == 'max' else min(vals):.3g}）"
            )
    for key, label in _FLAGS:
        mine = bool(entry.get(key))
        if not mine:
            continue
        others = [p for p in peers if p.get("individual") != me]
        if not any(bool(p.get(key)) for p in others):
            out.append(label + "（族群里的第一次）")
    return [x for x in out if x]


def render(entry: dict, firsts_list: list[str], n_peers: int) -> str:
    e = entry
    lines = [
        f"# 贡献记录 · {e['individual'][:16]}",
        "",
        f"**她是**：种子 {e.get('net_seed')}，物种条码 `{str(e.get('species'))[:16]}`，"
        f"出生承诺 `{str(e.get('birth_commitment'))[:16]}…`（可公开，不可还原）。",
        f"**世系**：亲代链头 `{str(e.get('parent_head'))[:16]}`，她自己的链头 "
        f"`{str(e.get('chain_head'))[:16]}`。",
        "",
        "## 她活了什么",
        "",
        f"- 纪元 **{e.get('epochs_lived')}**，量子时间 **{e.get('qtime', 0):.3f}**，"
        f"端粒 {e.get('telomere_t0', 0):.2f} → 余 {e.get('telomere_remaining', 0):.2f}",
        f"- 末态：D **{e.get('final_D', 0):.3f}**，发放 **{e.get('final_firing', 0):.4f}**，"
        f"E **{e.get('final_E', 0):.3f}**，top_share **{e.get('final_top_share', 0):.3f}**",
        f"- 结局：**{e.get('ending_why') or '未到终点（我们只跑完了一段）'}**",
        "",
        "## 她的自我模型",
        "",
        f"- 自评信号 `g_local·(1+信号)`：基因组给 `g_local = {e.get('gloc', 0):.3f}`，"
        f"末纪元生效 **{e.get('gloc_eff', 0):.3f}**",
        f"- 预测技能中位 **{e.get('skill_med', 0):+.3f}**"
        "（0 = 与「什么都不变」一样；**卡死的个体这里会免费拿高分**）",
        f"- 最长连续越界 **{e.get('max_oob', 0)}** 纪元，末纪元 drift "
        f"**{e.get('final_drift', 0):.3f}**",
        f"- 她的 `基` 读得到：{e.get('visible') or '—'}；"
        f"`界` 是 D∈[{e.get('bound_lo', 0):.2f}, {e.get('bound_hi', 0):.2f}]、"
        f"top_share ≤ {e.get('bound_top', 0):.2f}",
        "",
        "## 她的损伤账",
        "",
        f"- 碱基损伤 **{e.get('n_base_lesions', 0)}** 位（其中双链 **{e.get('n_double', 0)}** 位，"
        "**不可修**）",
        f"- 错配修复 **{e.get('n_repairs', 0)}** 位；末态欠账 **{e.get('debt', 0)}**",
        f"- 与出生基因组相比的真突变 **{e.get('mutation', 0)}** 位（含历史写回，不只损伤）",
        f"- 历史写回：成功 **{e.get('writebacks_applied', 0)}** 次，"
        f"被致死判定放弃 **{e.get('writebacks_rejected', 0)}** 次",
        "",
        "## 她的贡献",
        "",
    ]
    if firsts_list:
        lines += [f"- {x}" for x in firsts_list]
    else:
        lines.append(f"- 族群里的第 {n_peers + 1} 位；她没有破纪录——**这本身是读数，不是差评**。")
    lines += [
        "",
        "## 必须一起读的一句话",
        "",
        "**她的数值不是千岁的数值。** 她是被安排以加速流速跑完的："
        f"端粒预算 T0 = {e.get('telomere_t0', 0):.2f}，每纪元磨损约 "
        f"{(e.get('qtime', 0) / max(int(e.get('epochs_lived') or 1), 1)):.3f} 量子时间。"
        "换 T0、换工作点，寿命就变（按 `m6ck`，每脉冲磨损随深度涨到约 11.7 倍）。",
        "",
        "判据、机制、缺口见 `research/sel/` 下对应的 design 与 prereg 文档；"
        "逐纪元的原始读数见她目录里的 `result.json`。",
        "",
    ]
    return "\n".join(lines)


def register_pending(gen_dir: _pathlib.Path, entry: dict) -> bool:
    """**出生就登记**，哪怕这一位没跑完。

    原来账本只在跑完那一刻写（`write()`），于是被 `timeout`/崩溃打断的个体
    **根本没进档案**——实测 SiG 一格里磁盘上 272 位、账本只 161 条（漏 111 位）。
    占位行带 `pending: True`，`write()` 算 peers 时会跳过它们；跑完时 `write()`
    会用完整行**替换**同一 `individual` 的那一条。
    """
    rows = load(gen_dir)
    me = entry.get("individual")
    if not me or any(r.get("individual") == me for r in rows):
        return False
    rows.append({k: v for k, v in entry.items() if isinstance(v, (int, float, str, bool))})
    rows.sort(key=lambda r: str(r.get("individual")))
    save(gen_dir, rows)
    return True


def write(gen_dir: _pathlib.Path, entry: dict) -> tuple[_pathlib.Path, list[str]]:
    """把她的贡献记进账本，并写一份可读的记录。返回 `(路径, 第一次清单)`。"""
    rows = load(gen_dir)
    # **占位行不参与"纪录"比较**（2026-12-02）：见 `register_pending()`——
    # 没跑完的个体只有身份字段，拿它们的 0 去比大小会把纪录判歪。
    peers = [r for r in rows if r.get("individual") != entry["individual"] and not r.get("pending")]
    got = firsts(entry, peers)
    rows = [r for r in rows if r.get("individual") != entry["individual"]]
    rows.append({k: v for k, v in entry.items() if isinstance(v, (int, float, str, bool))})
    rows.sort(key=lambda r: str(r.get("individual")))
    save(gen_dir, rows)
    # 与 `birth/`、`arc/` 并列：一格之内按文件种类分（见 `life_run.enforce_birth_record`）。
    # **文件名用出生时的 id**：`individual` 是她此刻的基因组 id，改写/受损之后会变；
    # 用它命名会让同一位在不同时刻落成不同文件名。建立档案馆时实测：
    # 出生档案（genesis id）与账本（genome id）两套 id **交集为 0**。
    (gen_dir / "contribution").mkdir(parents=True, exist_ok=True)
    _n = str(entry.get("genesis_individual") or entry["individual"])[:16]  # law=instrument 切片
    # **一次个体一个文件名**：同一位可以活两次，那是两辈子，不许互相覆盖。
    _life = str(entry.get("life_tag") or "")
    _suffix = f"-{_life}" if _life else ""
    out = gen_dir / "contribution" / f"{_n}{_suffix}.contribution.md"
    out.write_text(render(entry, got, len(peers)), encoding="utf-8", newline="\n")
    return out, got
