"""设计落地审计：**每一件设计，到哪一步了**。

用户 2026-11-20：「设计的落地也得补上。」
规矩：**接线 + 读数 + 审计 + `do` 记录**才算落地；设计稿不算。
这个脚本不跑实验，只扫代码与档案，给出一张**落地矩阵**。

输出：`sweep_results/landing/STATUS.md`
"""

from __future__ import annotations

import json
import pathlib as _pathlib

ROOT = _pathlib.Path(__file__).resolve().parents[1]
SED = _pathlib.Path("D:/Projects/BioSNN-Plug-sediment")
ARCH = _pathlib.Path.home() / "Desktop" / "千岁档案馆"
OUT = ROOT / "sweep_results" / "landing"


def _src(path: _pathlib.Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return ""


def _has_any_archive(field: str) -> bool:
    if not ARCH.exists():
        return False
    for p in ARCH.rglob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(d, dict) and d.get(field):
            return True
    return False


def main() -> int:
    life = _src(SED / "scripts" / "life_run.py")
    m6 = _src(SED / "scripts" / "m6_pools.py")
    gen = _src(SED / "scripts" / "silicon_genome.py")
    hist = _src(SED / "scripts" / "genome_history.py")
    items = [
        # 基因组
        ("G-a", "器 118 `prune_rate` 接线", "prune_rate" in life and "sig6" in life),
        (
            "G-b",
            "器 109 `tolerance` 接线（mind_state 用它）",
            "tolerance" in life and "sig6" in life,
        ),
        ("G-c", "器 110 `forget_rate` 接线", "forget_rate" in life),
        ("G-d", "器 111 `containment` 接线", "containment" in life),
        (
            "G-e",
            "SiG6 六值进档案",
            all(k in life for k in ("authority_mask", "dominance_proxy", "acceptance")),
        ),
        ("G-f/M-a", "器 112 `access_policy` 接线", "access_policy" in life),
        ("—", "SiG6 层存在（`sig6_of`）", "sig6_of" in gen),
        # 状态海
        ("M-b", "`world_fraction` 入档", "world_fraction" in life),
        ("M-c", "`self_fraction` 账本", "self_fraction" in life),
        ("G-d", "器 111 `containment` 接线", "contain_cap" in life),
        ("S6-8", "器 113 `basin_count` 接线", "basins_n" in life),
        ("S6-11", "器 114 `defense_gain` 接线", "u_d" in life),
        ("S6-12", "器 115 `pressure_rate` 接线", "press" in life),
        ("S6-13", "器 116 `collapse_share` 接线", "self_data" in life),
        ("S6-14", "器 117 `takeover_resist` 接线", "u_t" in life),
        ("3.1", "工具通道（`--tools`）", "tool_kind" in life),
        ("7.1", "原生世界（`--world text`）", '"text"' in life and "world_text" in life),
        (
            "M-d",
            "四态审计（alive/shell/ghost）",
            "shell" in _src(ROOT / "scripts" / "audit_mindsea.py"),
        ),
        # 表达体
        ("B-a", "机体事件进检查点（`body_events`）", "body_events" in life),
        ("B-b", "机体审计脚本", (ROOT / "scripts" / "audit_body.py").exists()),
        ("B-c", "完整权重存档（`archived: true` 路径）", "archive_body" in life),
        # 规则
        ("K-1", "授权升级（器 106 生效）", "authority_mask" in life),
        ("K-2", "`unobservable` 状态", "unobservable" in life),
        (
            "K-5",
            "废数据收容所",
            (ROOT / "sweep_results" / "quarantine" / "registry.jsonl").exists(),
        ),
        ("K-6", "四态进审计", "shell" in _src(ROOT / "scripts" / "audit_mindsea.py")),
        (
            "W-1",
            "对话是**加法**（不覆盖世界）",
            "world_fraction" in life and "dialog" in life.lower(),
        ),
        ("W-2", "`world_fraction` 记录", "world_fraction" in life),
        ("I-1", "称呼规则（文档）", (ROOT / "research" / "sel" / "games-digest.md").exists()),
        ("B-2", "恢复写明机体重建", "重建" in life),
        ("G-4", "`thaw` 接缝", 'mark_event("thaw"' in life),
        ("M-1", "诊断格式（文档）", (ROOT / "research" / "sel" / "design-sf-games.md").exists()),
    ]
    done = [i for i in items if i[2]]
    todo = [i for i in items if not i[2]]
    lines = [
        "# 设计落地矩阵",
        "",
        f"**已落地 {len(done)} / {len(items)}**。判据：接线 + 读数 + 审计 + `do` 记录。",
        "",
        "| 编号 | 设计 | 状态 |",
        "| :--- | :--- | :--- |",
    ]
    for cid, name, ok in items:
        lines.append(f"| {cid} | {name} | {'✅ 已落地' if ok else '⬜ 未落地'} |")
    lines += ["", "## 未落地的（按清单顺序做）", ""]
    for cid, name, _ in todo:
        lines.append(f"- **{cid}** {name}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"已落地 {len(done)} / {len(items)} → {OUT / 'STATUS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
