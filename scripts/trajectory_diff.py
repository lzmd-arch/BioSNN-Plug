"""轨迹比对：两次运行的 D / 效价 / 端粒是否被"优化"改掉了（2026-11-21）。

用法：
    python scripts/trajectory_diff.py --a <tagA> --b <tagB>

判定（`process-optimization.md`）：
- **A 类（重构）**：逐位相同（1e-9）；
- **B 类（改算术）**：D 中位差 <0.05、效价中位差 <0.02、端粒斜率差 <5%。
"""

from __future__ import annotations

import argparse
import json
import pathlib as _pathlib
import statistics as st
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

from scripts.archive_paths import find


def series(tag: str) -> dict[str, list[float]]:
    p = find(tag)
    if p is None:
        raise SystemExit(f"找不到档案：{tag}")
    arc = json.loads(p.read_text(encoding="utf-8"))
    q = [x for x in (arc.get("quantities") or []) if x.get("epoch") is not None]
    out: dict[str, list[float]] = {"D": [], "valence": [], "telomere": []}
    for x in q:
        for k, key in (("D", "D"), ("valence", "valence"), ("telomere", "telomere")):
            v = x.get(key)
            if isinstance(v, (int, float)):
                out[k].append(float(v))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--class", dest="cls", choices=["A", "B"], default="A")
    a = ap.parse_args()
    sa, sb = series(a.a), series(a.b)
    n = min(len(sa["D"]), len(sb["D"]))
    if n == 0:
        print("没有共同纪元")
        return 2
    maxdiff = max(abs(sa["D"][i] - sb["D"][i]) for i in range(n))
    print(f"共同纪元 {n}；D 最大逐点差 {maxdiff:.6g}")
    if a.cls == "A":
        ok = maxdiff <= 1e-9
        print(f"A 类判定（逐位相同）：{'✅' if ok else '❌ 不是重构，是改算术'}")
        return 0 if ok else 1
    # B 类
    d_med = abs(st.median(sa["D"][:n]) - st.median(sb["D"][:n]))
    v_med = (
        abs(st.median(sa["valence"][:n]) - st.median(sb["valence"][:n]))
        if sa["valence"] and sb["valence"]
        else 0.0
    )
    tel_ok = True
    tel_note = ""
    if len(sa["telomere"]) >= n and len(sb["telomere"]) >= n and n >= 10:
        sl_a = (sa["telomere"][n - 1] - sa["telomere"][0]) / max(1, n - 1)
        sl_b = (sb["telomere"][n - 1] - sb["telomere"][0]) / max(1, n - 1)
        rel = abs(sl_a - sl_b) / max(abs(sl_a), 1e-9)
        tel_ok = rel < 0.05
        tel_note = f"端粒斜率相对差 {rel:.1%}"
    ok = d_med < 0.05 and v_med < 0.02 and tel_ok
    print(f"B 类：D 中位差 {d_med:.4f}（<0.05）· 效价中位差 {v_med:.4f}（<0.02）· {tel_note}")
    print(f"B 类判定：{'✅ 这一次没换人' if ok else '❌ 轨迹被改动，按换人处理'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
