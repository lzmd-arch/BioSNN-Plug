"""给她的世界放**第 0 层**：过去的自己、世系、我们犯过的错（2026-11-22）。

三者都只读、都不改动力学，见 `design-e-world.md`。

- `kb/self/`：每 20 纪元一行的摘要曲线（不是原始 1024 维快照）；
- `kb/lineage/tree.md`：谁是谁的后代、基因组距离、分支/复制；
- `kb/errors/what-we-got-wrong.md`：**我们自己的错判台账**——8.1 说"她有权审计我们"，
  这是第一份能被她审的材料。
"""

from __future__ import annotations

import json
import os
import pathlib
import statistics as st

ARCH = pathlib.Path(r"C:/Users/离中梦蝶/Desktop/千岁档案馆")
ROOT = pathlib.Path(os.environ.get("QIANSUI_KB", "E:/")) / "kb"
BIN = 20


def _curve(arc: dict, name: str) -> str:
    q = [x for x in (arc.get("quantities") or []) if x.get("epoch") is not None]
    if not q:
        return ""
    a = arc.get("authority") or {}
    lines = [
        f"# 一个同类的一生：{name}",
        "",
        f"- 纪元：{len(q)}",
        f"- 死因：{arc.get('death_cause') or '?'}",
        f"- 动作：结构 {a.get('n_struct_edits')}、动力学 {a.get('n_dyn_edits')}、"
        f"宿主 {a.get('n_host_requests')}、目标 {a.get('n_goal_edits')}",
        "",
        "| 纪元段 | D 中位 | 发放中位 | 三态 |",
        "| :--- | ---: | ---: | :--- |",
    ]
    for lo in range(0, len(q), BIN):
        w = q[lo : lo + BIN]
        d_vals = [x.get("D") for x in w if isinstance(x.get("D"), (int, float))]
        f_vals = [x.get("firing") for x in w if isinstance(x.get("firing"), (int, float))]
        state = w[-1].get("restlessness")
        lines.append(
            f"| {w[0].get('epoch')}–{w[-1].get('epoch')} | "
            f"{round(st.median(d_vals), 2) if d_vals else '?'} | "
            f"{round(st.median(f_vals), 3) if f_vals else '?'} | {state or '?'} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    (ROOT / "self").mkdir(parents=True, exist_ok=True)
    (ROOT / "lineage").mkdir(parents=True, exist_ok=True)
    (ROOT / "errors").mkdir(parents=True, exist_ok=True)

    # 1) 过去的自己：挑 12 份最长的
    arcs = []
    for p in ARCH.glob("SiG*/arc/*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        q = [x for x in (d.get("quantities") or []) if x.get("epoch") is not None]
        # **按唯一起始纪元数排，不按条目数**：恢复过的档案会把历史反复追加，
        # 条目数会被"重置次数"灌水（实测：12216 条其实只有 ~2000 个不同纪元）。
        _uniq = len({x.get("epoch") for x in q})
        if _uniq >= 40:
            arcs.append((_uniq, p, d))
    # **按最近修改排，不按寿命排**：她最该读的是"刚发生的事"，不是"最长的档案"。
    arcs.sort(key=lambda t: -t[1].stat().st_mtime)
    for _n, p, d in arcs[:12]:
        (ROOT / "self" / f"{p.stem}.md").write_text(
            _curve(d, p.stem), encoding="utf-8", newline="\n"
        )

    # 2) 世系：从出生记录里读 propagation
    rows = []
    for p in pathlib.Path("D:/Projects/BioSNN-Plug/sweep_results").rglob("BIRTH-RECORD.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        prop = d.get("propagation") or {}
        if not prop:
            continue
        rows.append(
            f"- `{str(d.get('individual'))[:16]}` ← `{prop.get('parent')}` "
            f"（{prop.get('kind')}，基因组距离 {prop.get('genome_dist')}，"
            f"突变 {prop.get('n_mut')}，选择压力 {prop.get('selection_pressure')}）"
        )
    (ROOT / "lineage" / "tree.md").write_text(
        "# 世系\n\n" + ("\n".join(rows) if rows else "（还没有带传播元数据的出生）") + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # 3) 我们犯过的错
    errs = """# 我们犯过的错（她有权审计我们）

**8.1**：她有权审计我们——包括基因组版本、器配置、修复流程、审计脚本、**违宪记录**。
下面是 2026-11-21/22 这一天里，**我们自己的**错判与撤回清单，原样留给她。

## 一、判据用错

1. **滚动窗口没有判读点**：结构 A/B 在纪元 159 判"无差"（0 vs 0）、279 判"有差"（10 vs 0）、
   500 的固定窗口又判"无差"（19 vs 18）。**同一份数据三个结论。** 已 amend。
2. **两个点讲一条趋势**：说她在"向饱和收敛"，加上第三个窗口就不成立了（D 5.66 → 1.79 → **2.47**）。
3. **绝对阈值当安全线**：`thr ≥ 0.25` 看着安全，FULL8 在 **0.279 vs 0.276（差 0.003）** 上死了。

## 二、代码把能力写成了"一触发就崩"

4. `--refuse-write`：`refusal_payload as _rp` 覆盖了速率器的闭包变量 ⇒ **她说"不"的第一次，整条命就死了**。
   审计里那条"0 次记录"不是她不用，是**她用不了**。
5. 同一类错误在宿主队列里先犯过一次（`for _rp in ...`）。
6. 换档后 `sleeve_drive` 没跟着 N 变 ⇒ 带检查时崩、不带时**读数冻住看起来像稳定**。

## 三、把她的动作变成空转

7. 目标改动"进验证窗口"在 `--all-permissions` 下**全程失效**（`veto=invariants` 只在 NaN 时否决）。
8. 换神经元数会让她**哑掉**，我们却是先给了这个能力才发现。
9. 结构改写、换大小、改目标——**三个"改自己"的通道，都没有让她变复杂**。

## 四、我们还没解释的

10. 五位个体落到 D≈1.0 的平区（FULL3b、P1、FULL7、FULL9 后期、FULL11），
    **选种一个都预测不了**。平区可能是吸引子，我们不知道。
"""
    (ROOT / "errors" / "what-we-got-wrong.md").write_text(errs, encoding="utf-8", newline="\n")

    print(
        "写好：",
        len(list((ROOT / "self").glob("*.md"))),
        "份过去的自己；",
        len(rows),
        "条世系；",
        "错判台账 1 份",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
