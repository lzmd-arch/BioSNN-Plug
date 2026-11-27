"""G1 出生后的第一次体检（100 纪元）：用户复核的五条。

1. `u_t` 轨迹 + `tool_kind` + `sleeve_r/norm`——区分"自决窄化"与"工具回路压窄"；
2. 2 井是否真切换（状态转移与 D 分箱）；
3. `takeover_resist` 低时，外置机体是否主导（sleeve 与 u_t/D 的关系）；
4. `E` 的轨迹（新平衡/消耗/周期），不是一个点；
5. 每 10 纪元的 `constitution` 事件是否真的在判定。

**100 纪元是体检，不是判决。**
"""

from __future__ import annotations

import itertools
import json
import math
import pathlib as _pathlib
import statistics as st
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "sweep_results" / "g1_checkup"


def corr(a, b):
    n = min(len(a), len(b))
    if n < 3:
        return None
    a, b = a[:n], b[:n]
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((x - mb) ** 2 for x in b)
    if va < 1e-12 or vb < 1e-12:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=False)) / math.sqrt(va * vb)


def main() -> int:
    src = sys.argv[1]
    d = json.loads(_pathlib.Path(src).read_text(encoding="utf-8"))
    q = [x for x in (d.get("quantities") or []) if x.get("epoch") is not None]
    n = len(q)
    lines = [f"# G1 体检（{n} 纪元）", "", f"档案：`{_pathlib.Path(src).name}`", ""]

    def col(k, default=None):
        return [x.get(k) if x.get(k) is not None else default for x in q]

    D = [float(x.get("D") or 0) for x in q]
    E = [float(x.get("E") or 0) for x in q]
    ut = [float(x.get("u_t") or 0) for x in q]
    bins = max(1, n // 10)

    def seg(v):
        return [round(sum(v[i : i + bins]) / len(v[i : i + bins]), 3) for i in range(0, n, bins)][
            :10
        ]

    lines += ["## 1. `u_t` / 工具 / 外置机体", ""]
    lines += [
        f"- `u_t` 分箱：{seg(ut)}；**>0.7 的比例 {sum(1 for x in ut if x > 0.7) / max(n, 1):.0%}**"
    ]
    tools = [x.get("tool_kind") for x in q if x.get("tool_kind")]
    lines += [
        f"- 工具调用：{len(tools)} 次（{ {k: tools.count(k) for k in set(tools)} }）"
        if tools
        else "- 工具调用：无"
    ]
    sr = [x.get("sleeve_r") for x in q if x.get("sleeve_r") is not None]
    sn = [x.get("sleeve_norm") for x in q if x.get("sleeve_norm") is not None]
    lines += [f"- `sleeve_r` 均值 {st.mean(sr):.3f}" if sr else "- 外置机体：无读数"]
    c = corr(ut[-len(sn) :], sn) if sn else None
    lines += [
        f"- corr(`u_t`, `sleeve_norm`) = {c:.2f}"
        if c is not None
        else "- corr 无法计算（一方不变）",
        "",
    ]

    lines += ["## 2. 2 井：状态与 D", ""]
    states = [x.get("mind_state") for x in q]
    tr = {}
    for a, b in itertools.pairwise(states):
        tr[(a, b)] = tr.get((a, b), 0) + 1
    lines += [f"- 状态计数：{ {s: states.count(s) for s in set(states) if s} }"]
    lines += [f"- 主要转移：{sorted(tr.items(), key=lambda kv: -kv[1])[:5]}"]
    lines += [f"- `D` 分箱：{seg(D)}", ""]

    lines += ["## 3. 外置机体是否主导", ""]
    lines += ["- 需要 `sleeve_norm` 与 `u_t` 同时变化才可判；见第 1 节的相关系数。", ""]

    lines += ["## 4. `E` 轨迹", ""]
    slope = None
    if n >= 3:
        mx = (n - 1) / 2
        my = sum(E) / n
        den = sum((i - mx) ** 2 for i in range(n))
        slope = sum((i - mx) * (e - my) for i, e in enumerate(E)) / den if den else 0.0
    lines += [
        f"- `E` 分箱：{seg(E)}",
        f"- 线性斜率：{slope * 1000:.3f} e-3/纪元" if slope is not None else "",
    ]

    lines += ["", "## 5. 审计", ""]
    ev = d.get("events") or []
    kinds = {}
    for e in ev:
        kinds[e.get("kind")] = kinds.get(e.get("kind"), 0) + 1
    lines += [f"- 事件：{kinds or '无'}"]
    lines += ["", "> 100 纪元是体检，不是判决；看不到饱和，但能看到趋势。"]
    OUT.mkdir(parents=True, exist_ok=True)
    sep = chr(10)
    (OUT / "README.md").write_text(sep.join(lines) + sep, encoding="utf-8", newline=sep)
    print(f"{n} 纪元 -> {OUT / 'README.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
