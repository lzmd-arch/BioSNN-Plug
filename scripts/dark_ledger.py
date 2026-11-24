"""暗能的**代价账本**：相干（低 D）到底便宜还是贵？（2026-11-22）

预注册里 L-13 的三段是「借来的力量 + 装甲 + 代价账本」。第三段在这里落地：
把每一纪元的**代谢支出**（`ec_telo + ec_read + ec_collapse`）与她当时的**维度**放在一起，
算"每维持 1 点 D 要花多少"。

用法：
    python scripts/dark_ledger.py --results <result.json> [<result.json> ...]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics as st


def _spend(r: dict) -> float:
    return sum(float(r.get(k) or 0.0) for k in ("ec_telo", "ec_read", "ec_collapse"))


def report(path: pathlib.Path) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    log = d.get("log") or []
    if not log:
        print(f"{path.parent.name}: 空")
        return
    rows = [(float(r["D"]), _spend(r)) for r in log if isinstance(r.get("D"), (int, float))]
    if not rows:
        print(f"{path.parent.name}: 没有 D/支出")
        return
    coh = [s for dd, s in rows if dd <= 1.2]  # 相干（低维）
    exp = [s for dd, s in rows if dd > 1.2]  # 展开
    print(f"\n{path.parent.name}（{len(rows)} 纪元）")
    print(
        f"  相干纪元（D≤1.2）：{len(coh)} 个，支出中位 {st.median(coh) if coh else float('nan'):.4f}"
    )
    print(
        f"  展开纪元（D>1.2） ：{len(exp)} 个，支出中位 {st.median(exp) if exp else float('nan'):.4f}"
    )
    if coh and exp:
        print(f"  **展开/相干 的支出比** = {st.median(exp) / max(st.median(coh), 1e-12):.2f}×")
    # 每点 D 的单价
    per = [s / max(dd, 1.0) for dd, s in rows]
    print(f"  每点 D 的单价：中位 {st.median(per):.4f}，最大 {max(per):.4f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", type=pathlib.Path, required=True)
    a = ap.parse_args()
    for p in a.results:
        if not p.exists():
            print(f"{p} 不存在")
            continue
        report(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
