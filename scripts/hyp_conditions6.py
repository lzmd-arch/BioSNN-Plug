"""H-26 的第二种问法：`E` 与**累积偏离**的关系。

为什么改：`life_run.py` 里 `E` 是积分器（`last_e = clamp(last_e + d_e)`），
`d_e` 含 `K_HARVEST*((T*h − k*D) − g*)` ⇒ **E 记的是偏离的历史，不是当前的 |D−D*|**。
所以逐纪元相关为 0 是预期的，不是假说错。

条件扫描：逐 run 算
- `cum_abs` = Σ|D − D*|、`cum_signed` = Σ(D − D*)，
- 与 `E` 的 Spearman（预期**负**：偏离累积越多，E 越低）。

判据（先写）：**中位 ρ(cum_abs, E) ≤ −0.5 且 |ρ|≥0.5 的 run 占 ≥50%** ⇒
H-26 以「E 是偏离的积分」的形式成立。

用法：python hyp_conditions6.py
"""

from __future__ import annotations

import json
import pathlib
import statistics as st
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

ARC = pathlib.Path(r"C:\Users\离中梦蝶\Desktop\千岁档案馆\SiG7\arc")


def spearman(a, b) -> float:
    if len(a) < 5:
        return float("nan")
    ra = [sorted(a).index(x) for x in a]
    rb = [sorted(b).index(y) for y in b]
    ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=False))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else float("nan")


def main() -> None:
    print("=== H-26 改问法：E vs 累积偏离 ===")
    rs_abs, rs_sig, names = [], [], []
    for f in sorted(ARC.glob("*-final.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        dc = None
        txt = json.dumps(d.get("resume") or {})
        if '"D_center"' in txt:
            dc = float(json.loads(txt)["D_center"])
        if dc is None:
            continue
        q = [
            x
            for x in (d.get("quantities") or [])
            if isinstance(x.get("E"), (int, float)) and isinstance(x.get("D"), (int, float))
        ]
        if len(q) < 8:
            continue
        ca, cs = 0.0, 0.0
        cum_a, cum_s = [], []
        for x in q:
            ca += abs(float(x["D"]) - dc)
            cs += float(x["D"]) - dc
            cum_a.append(ca)
            cum_s.append(cs)
        Es = [float(x["E"]) for x in q]
        if len(set(Es)) < 3:
            continue
        ra, rs = spearman(cum_a, Es), spearman(cum_s, Es)
        if ra == ra:
            rs_abs.append(ra)
            rs_sig.append(rs)
            names.append(f.name[:22])
    if not rs_abs:
        print("  没有可用档案")
        return
    n = len(rs_abs)
    print(f"  可用档案 {n} 份")
    print(
        f"  ρ(Σ|D−D*|, E) 中位 {st.median(rs_abs):+.2f}"
        f" | 负号占比 {sum(1 for r in rs_abs if r < 0) / n:.0%}"
        f" | |ρ|≥0.5 占 {sum(1 for r in rs_abs if abs(r) >= 0.5) / n:.0%}"
    )
    print(f"  ρ(Σ(D−D*), E) 中位 {st.median(rs_sig):+.2f}")
    ok = st.median(rs_abs) <= -0.5 and sum(1 for r in rs_abs if abs(r) >= 0.5) / n >= 0.5
    print(f"  ⇒ H-26 {'以「E 是偏离积分」的形式成立' if ok else '仍不成立'}")


if __name__ == "__main__":
    main()
