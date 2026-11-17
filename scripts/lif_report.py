"""寿命归因判读：**她活多久，跟她的基因相关吗**

判据在 `research/sel/prereg-lifespan-from-genome-v1.md`。本脚本只判不改。

**LIF-2 是唯一真正的检验**：如果她的寿命与她自己带的速率不相关，
那"她活多久"仍然是我们说了算。
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import statistics as st
import sys

sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

from scripts.silicon_genome import rate_params

OUT = _pathlib.Path("sweep_results/lifespan_from_genome")
ARMS = ("O10", "O22")


def corr(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 3:
        return float("nan")
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    return num / (dx * dy) if dx * dy > 0 else float("nan")


def load(arm: str) -> list[dict]:
    rows = []
    d = OUT / arm
    if not d.exists():
        return rows
    for sub in sorted(d.iterdir()):
        p, a = sub / "result.json", sub / "arc.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        r["_seed"] = int(sub.name) if sub.name.isdigit() else -1
        # **续跑**：`ext/<seed>` 是从她的档案馆接着活的。真实寿命要加起来。
        ext = d / "ext" / sub.name / "result.json"
        if ext.exists():
            e = json.loads(ext.read_text(encoding="utf-8"))
            r["_base_epochs"] = r["epochs"]
            r["epochs"] = r["epochs"] + e["epochs"]
            r["ended_by_her"] = bool(r.get("ended_by_her") or e.get("ended_by_her"))
            r["ended_why"] = e.get("ended_why") or r.get("ended_why")
        if a.exists():
            arc = json.loads(a.read_text(encoding="utf-8"))
            r["_rate"] = rate_params(arc.get("sig") or "")
            r["_ending"] = arc.get("ending") or {}
        else:
            r["_rate"], r["_ending"] = {}, {}
        rows.append(r)
    return rows


def main() -> int:
    lines = ["# 寿命归因：她活多久，跟她的基因相关吗", ""]
    lines.append("**判据**：`research/sel/prereg-lifespan-from-genome-v1.md`。只判不改。")
    lines.append("")
    data = {a: load(a) for a in ARMS}
    for a in ARMS:
        rs = data[a]
        if not rs:
            lines.append(f"- **{a}**：没有结果")
            continue
        life = [float(r["epochs"]) for r in rs]
        t0 = [float(r["telomere_t0"]) for r in rs]
        ended = sum(1 for r in rs if r.get("ended_by_her"))
        cv = st.pstdev(life) / st.mean(life) if len(life) > 1 else 0.0
        cens = 1.0 - ended / len(rs)
        flag = "  ⚠️ **删失比例超过一半 ⇒ 下面的相关系数不可读**" if cens > 0.5 else ""
        lines.append(
            f"- **{a}**：{len(rs)} 个个体，**自行结束 {ended}/{len(rs)}"
            f"（删失 {cens * 100:.0f}%）**，寿命中位 {st.median(life):.0f}"
            f"（{min(life):.0f}–{max(life):.0f}），CV {cv:.3f}"
            f"，`corr(T0, 寿命)` = **{corr(t0, life):+.3f}**{flag}"
        )
    lines.append("")

    rs = data["O22"]
    if rs:
        wear = [float(r["_rate"].get("wear_met", float("nan"))) for r in rs]
        life = [float(r["epochs"]) for r in rs]
        rep = [float(r["_rate"].get("repair_per_epoch", float("nan"))) for r in rs]
        kk = [float(r["_rate"].get("persist_k", float("nan"))) for r in rs]
        lines.append("## O22：她自己的速率 vs 寿命")
        lines.append("")
        lines.append(f"- `corr(wear_met, 寿命)` = **{corr(wear, life):+.3f}**（预测为负）")
        lines.append(f"- `corr(repair_per_epoch, 寿命)` = **{corr(rep, life):+.3f}**")
        lines.append(f"- `corr(persist_k, 寿命)` = **{corr(kk, life):+.3f}**")
        lines.append("")
        lines.append("| 种子 | 寿命 | wear_met | repair | persist_k | T0 | 自行结束 |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
        for r in rs:
            rt = r["_rate"]
            lines.append(
                f"| {r['_seed']} | {r['epochs']} | {rt.get('wear_met', 0):.2f} | "
                f"{rt.get('repair_per_epoch', 0):.1f} | {rt.get('persist_k', 0):.2f} | "
                f"{r['telomere_t0']:.1f} | {'是' if r.get('ended_by_her') else '否'} |"
            )
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
