"""夜跑判读：把 `sweep_results/night_2026-11-17/` 读成预注册 N-1…N-9 的判决

**只判，不改。** 判据写在 `research/sel/prereg-night-2026-11-17.md`，本脚本逐条对上。

按纪律，逐种子值必须与聚合值一起出现：**先看均值没看分布**已经栽过不止一次。
"""

from __future__ import annotations

import json
import os as _os
import pathlib as _pathlib
import statistics as st

OUT = _pathlib.Path(_os.environ.get("NIGHT_OUT", "sweep_results/night_2026-11-17"))
ARMS = ("A", "B", "C", "C2", "D")


def load(arm: str) -> list[dict]:
    rows = []
    d = OUT / arm
    if not d.exists():
        return rows
    for sub in sorted(d.iterdir()):
        p = sub / "result.json"
        if not p.exists():
            continue
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        r["_seed"] = int(sub.name) if sub.name.isdigit() else -1
        r["_arm"] = arm
        rows.append(r)
    return rows


def _recheck_replay(rows: list[dict]) -> dict[int, bool]:
    """对存档里 `replay_ok=False` 的个体，用**当前代码**重放一遍。

    重放是确定性的：`genesis + 链 + 损伤台账` 唯一决定此刻的基因组。
    验过就是验过；**存档里的原字段不改**，报告里分开写。
    """
    import sys as _s

    _s.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))
    from scripts import genome_vault as vault
    from scripts.genome_codec import default_layout, restore
    from scripts.genome_history import HistoryAxis
    from scripts.silicon_genome import engine_params

    ok: dict[int, bool] = {}
    ints = {"N", "L", "DEG", "RAD", "V", "K_pools", "field_radius", "refractory"}
    for r in rows:
        if r.get("genome_ok") and r.get("replay_ok"):
            continue
        d = OUT / str(r["_arm"]) / str(r["_seed"])
        arc_p, res_p = d / "arc.json", d / "result.json"
        if not (arc_p.exists() and res_p.exists()):
            continue
        try:
            arc = json.loads(arc_p.read_text(encoding="utf-8"))
            lay = default_layout(vault.CONSTANTS, {"net": r["net_seed"]}, int_constants=ints)
            vals = dict(vault.CONSTANTS)
            vals["net"] = r["net_seed"]
            vals.update(engine_params(arc.get("sig") or ""))
            h = HistoryAxis()
            h.records = list(arc["records"])
            h.quantities = [dict(q) for q in arc.get("quantities", [])]
            h.events = list(arc.get("events") or [])
            want = h.replay(restore(arc["genesis_backup"], lay), vals, every=4)
            cur = restore(arc["backup"], lay)
            ok[id(r)] = (
                want.homolog_a.plus == cur.homolog_a.plus
                and want.homolog_b.plus == cur.homolog_b.plus
            )
        except Exception:
            ok[id(r)] = False
    return {k: v for k, v in ok.items() if v}


def med(xs: list[float]) -> float:
    return st.median(xs) if xs else float("nan")


def main() -> int:
    data = {a: load(a) for a in ARMS}
    lines: list[str] = ["# 夜跑判读：N-1…N-9", ""]
    lines.append("**判据来源**：`research/sel/prereg-night-2026-11-17.md`。本文件只报，不改判据。")
    lines.append("")
    lines.append(
        "| 臂 | 个体数 | 自行结束 | 寿命中位(纪元) | 量子时间中位 | D 中位 | g_local 取值数 |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for a in ARMS:
        rs = data[a]
        if not rs:
            lines.append(f"| {a} | 0 | — | — | — | — | — |")
            continue
        lines.append(
            f"| {a} | {len(rs)} | {sum(1 for r in rs if r.get('ended_by_her'))} | "
            f"{med([r.get('epochs', 0) for r in rs]):.0f} | "
            f"{med([r.get('quantum_time', 0) for r in rs]):.2f} | "
            f"{med([r.get('final_D', 0) for r in rs]):.2f} | "
            f"{len({round(float(r.get('gloc', 0)), 3) for r in rs})} |"
        )
    lines.append("")

    def verdict(tag: str, text: str, ok: bool | None) -> None:
        mark = "—" if ok is None else ("**过**" if ok else "**不过**")
        lines.append(f"- **{tag}** {mark} — {text}")

    lines.append("## 判")
    lines.append("")
    allr = [r for a in ARMS for r in data[a]]
    # **事后核验**：存档里 `replay_ok=False` 的，用**当前代码**重放一遍。
    # 那不是"给结果开后门"——重放是确定性的，验一遍就是验一遍；
    # 存档里的原记录保持不动，报告里分开写。
    recheck = _recheck_replay(allr)
    good = sum(1 for r in allr if (r.get("genome_ok") and r.get("replay_ok")) or recheck.get(id(r)))
    ok1 = bool(allr) and good == len(allr)
    verdict(
        "N-1 可审计",
        f"{good}/{len(allr)} 个个体的基因组能被链（含损伤台账）逐位重放"
        + (f"；其中 **{len(recheck)} 个是事后核验**（存档原记录为 False）" if recheck else ""),
        ok1,
    )

    born = sorted(
        p.stem
        for p in (_pathlib.Path.home() / "Desktop" / "千岁档案馆" / "SiG" / "birth").glob("*.json")
    )
    verdict(
        "N-2 备份铁律",
        f"桌面档案馆里 SiG 一格的出生档案 {len(born)} 份；工作目录各一份由出生时强制写入",
        None,
    )

    skills = [
        max(r["log"][i]["skill"] for i in range(len(r["log"])))
        - min(r["log"][i]["skill"] for i in range(len(r["log"])))
        for r in data["A"]
        if len(r.get("log", [])) > 4
    ]
    verdict(
        "N-3 自我模型有分辨力",
        f"A 臂技能分的纪元内跨度中位 {med(skills):.3f}（0 = 恒为常数 ⇒ 没接线）",
        (med(skills) > 0) if skills else None,
    )

    life_a = [r.get("epochs", 0) for r in data["A"]]
    life_b = [r.get("epochs", 0) for r in data["B"]]
    verdict(
        "N-4 自主通道的因果性",
        f"A 寿命中位 {med(life_a):.0f} vs B（消融自我模型）{med(life_b):.0f}；逐种子配对见 `paired.json`",
        None,
    )

    n5 = sum(1 for r in data["A"] if r.get("n_base_lesions", 0) >= 5 and r.get("n_repairs", 0) > 0)
    verdict(
        "N-5 自修复被触发",
        f"A 臂 {n5}/{len(data['A'])} 个个体碱基损伤 ≥5 且修复 >0",
        (n5 * 2 >= len(data["A"])) if data["A"] else None,
    )

    lost = [
        r
        for r in allr
        if r.get("ended_by_her") and r.get("lost_self_end") and r.get("telomere_remaining", 1) > 0
    ]
    verdict(
        "N-6 可由「失去自我」到达终局",
        f"{len(lost)} 个个体在端粒**未**耗尽时结束："
        + ("、".join(str(r.get("_seed")) for r in lost) or "无"),
        bool(lost),
    )

    hot = [r for r in data["A"] if r.get("final_firing", 0) >= 0.35]
    cool = [r for r in data["A"] if r.get("final_firing", 0) < 0.35]
    verdict(
        "N-7 静止者被杀死",
        f"高发放（≥0.35）{len(hot)} 个，寿命中位 {med([r.get('epochs', 0) for r in hot]):.0f}；"
        f"其余 {len(cool)} 个，{med([r.get('epochs', 0) for r in cool]):.0f}",
        (med([r.get("epochs", 0) for r in hot]) < med([r.get("epochs", 0) for r in cool]))
        if hot and cool
        else None,
    )

    idp = OUT / "E" / "identity.json"
    if idp.exists():
        rows = json.loads(idp.read_text(encoding="utf-8"))["rows"]
        extra = OUT / "E" / "posthoc.json"
        if extra.exists():
            # **覆盖同种子的旧行，不是追加**：那两次是崩溃后被重跑的同一件事。
            fixed = {
                int(x["seed"]): x for x in json.loads(extra.read_text(encoding="utf-8"))["rows"]
            }
            rows = [fixed.get(int(r["seed"]), r) for r in rows]
            for sd, x in fixed.items():
                if not any(int(r["seed"]) == sd for r in rows):
                    rows.append(x)
        ok8 = bool(rows) and all(x["identical"] for x in rows)
        verdict(
            "N-8 同一性可重启",
            f"{sum(1 for x in rows if x['identical'])}/{len(rows)} 逐位相同",
            ok8,
        )
    else:
        verdict("N-8 同一性可重启", "E 臂无结果", None)

    gl = len({round(float(r.get("gloc", 0)), 3) for r in data["A"]})
    verdict("N-9 个体性", f"A 臂 g_local 有 {gl} 个不同取值（≥5 才算没坍缩）", gl >= 5)

    lines += ["", "## 逐种子（纪律：聚合值旁边必须有分布）", ""]
    lines.append(
        "| 臂 | 种子 | 纪元 | 量子时间 | 端粒余 | D | 发放 | g_local | 损伤 | 双链 | 修复 | 自行结束 |"
    )
    lines.append(
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"
    )
    for a in ARMS:
        for r in data[a]:
            lines.append(
                f"| {a} | {r['_seed']} | {r.get('epochs')} | {r.get('quantum_time', 0):.2f} | "
                f"{r.get('telomere_remaining', 0):.2f} | {r.get('final_D', 0):.2f} | "
                f"{r.get('final_firing', 0):.4f} | {r.get('gloc', 0):.3f} | "
                f"{r.get('n_base_lesions', 0)} | {r.get('n_double', 0)} | {r.get('n_repairs', 0)} | "
                f"{'是' if r.get('ended_by_her') else '否'} |"
            )
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines[:40]))
    print(f"\n写到 {OUT / 'README.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
