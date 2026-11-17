"""学习判读：**语义她自己学出来了吗；她学会学习了吗**

判据在 `research/sel/prereg-semantics-and-learning-to-learn.md`。只判不改。

两条：

- **S-1**：`sep`（族间/族内，族内散布在同一纪元内估）在学习档里上升，对照档不上升；
- **L-1**：**同一输入族被再次遇到时，她的自我预测更好**——
  按访问次序对 `skill` 做斜率，跨族取中位。`--stdp 0` 时斜率应当为 0。

**比分布，不比单个种子。** 12 对配对，报"学习档更好的种子数"。
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import statistics as st

OUT = _pathlib.Path("sweep_results/al_learning")
ARMS = ("OFF", "ON")


def load(arm: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    d = OUT / arm
    if not d.exists():
        return out
    for sub in sorted(d.iterdir()):
        p = sub / "result.json"
        if p.exists() and sub.name.isdigit():
            out[int(sub.name)] = json.loads(p.read_text(encoding="utf-8"))
    return out


def slope(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx, my = st.mean(xs), st.mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / den if den else 0.0


def per_family_skill_slope(log: list[dict]) -> float:
    """**同一族第二次遇到时她预测得更好吗**：按访问次序对 skill 做斜率，跨族取中位。"""
    series: dict[int, list[float]] = {}
    for row in log:
        series.setdefault(int(row.get("fam", -1)), []).append(float(row.get("skill", 0.0)))
    slopes = [slope([float(i) for i in range(len(v))], v) for v in series.values() if len(v) >= 3]
    return st.median(slopes) if slopes else float("nan")


def tail_sep(log: list[dict], k: int = 5) -> float:
    vals = [float(r["sep"]) for r in log if r.get("sep", -1) > 0]
    return st.median(vals[-k:]) if len(vals) >= k else float("nan")


def main() -> int:
    data = {a: load(a) for a in ARMS}
    lines = ["# 学习判读：语义与学会学习", ""]
    lines.append("**判据**：`research/sel/prereg-semantics-and-learning-to-learn.md`。只判不改。")
    lines.append("")
    for a in ARMS:
        rs = list(data[a].values())
        if not rs:
            lines.append(f"- **{a}**：没有结果")
            continue
        sep_t = [tail_sep(r["log"]) for r in rs]
        slp = [per_family_skill_slope(r["log"]) for r in rs]
        lines.append(
            f"- **{a}**：{len(rs)} 个个体；`sep` 尾段中位 **{st.median([x for x in sep_t if x == x]):.1f}**；"
            f"族内 skill 斜率中位 **{st.median([x for x in slp if x == x]):+.3f}**"
        )
    lines.append("")

    common = sorted(set(data["OFF"]) & set(data["ON"]))
    if len(common) >= 4:
        wins_sep = 0
        wins_slp = 0
        rows = []
        for sd in common:
            so, sn = tail_sep(data["OFF"][sd]["log"]), tail_sep(data["ON"][sd]["log"])
            lo, ln = (
                per_family_skill_slope(data["OFF"][sd]["log"]),
                per_family_skill_slope(data["ON"][sd]["log"]),
            )
            ws = sn == sn and so == so and sn > so
            wl = ln == ln and lo == lo and ln > lo
            wins_sep += ws
            wins_slp += wl
            rows.append((sd, so, sn, lo, ln, ws, wl))
        lines.append(f"## 配对（{len(common)} 对）")
        lines.append("")
        lines.append(f"- **S-1**：学习档 `sep` 更大的种子 **{wins_sep}/{len(common)}**")
        lines.append(f"- **L-1**：学习档 skill 斜率更大的种子 **{wins_slp}/{len(common)}**")
        lines.append("")
        lines.append("| 种子 | sep 对照 | sep 学习 | 斜率 对照 | 斜率 学习 | sep 赢 | 斜率赢 |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | :--- | :--- |")
        for sd, so, sn, lo, ln, ws, wl in rows:
            lines.append(
                f"| {sd} | {so:.1f} | {sn:.1f} | {lo:+.3f} | {ln:+.3f} | "
                f"{'✓' if ws else ''} | {'✓' if wl else ''} |"
            )
        lines.append("")
        lines.append(
            "**判**：S-1 与 L-1 都要求**配对胜负显著多于一半**。10/12 以上才算；7/12 上下是噪声。"
        )
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
