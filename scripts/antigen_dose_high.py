"""Z-6H：抗原剂量–反应的**高剂量段**（预注册 `prereg-antigen-high-dose-v1.md`）。

判据与 Z-6 **同一套**（Z-6a 倒 U / Z-6b 单调 / Z-6c 全不如 0），
只把剂量表换成 {0, 0.30, 1.0, 3.0, 10.0} × v_std。
0 与 0.30 是**锚点**：重复不出来就整份作废。

用法：python scripts/antigen_dose_high.py
"""

from __future__ import annotations

import sys

import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from scripts.antigen_dose import measure
from scripts.m6_pools import build_pools

FRACS = (0.0, 0.30, 1.0, 3.0, 10.0)  # 预注册写死
ANCHOR = {0.0: (2.42, 1.0), 0.30: (2.85, 1.0)}  # Z-6 原表：σ=0 → D 2.42、多峰 1.0；0.30 → 2.85、1.0
TOL = 0.35


def main() -> int:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = build_pools(7, dev, 1, 0.0, p_long=0.0)
    base = [measure(net, s, dev, 0.0) for s in (1, 2)]
    vstd = sum(b["v_std"] for b in base) / len(base)
    print(f"基线 v_std = {vstd:.5f}")
    print(
        f"{'σ/v_std':>8} {'σ':>9} {'D':>7} {'multi':>6} {'f_peak':>7} {'spec_ent':>9} {'v_std':>8}"
    )
    table = []
    for f in FRACS:
        rows = [measure(net, s, dev, f * vstd) for s in (1, 2)]
        avg = {
            k: sum(r[k] for r in rows) / 2 for k in ("D", "multi", "f_peak", "spec_ent", "v_std")
        }
        table.append((f, avg))
        print(
            f"{f:>8.2f} {f * vstd:>9.5f} {avg['D']:>7.2f} {avg['multi']:>6.1f} "
            f"{avg['f_peak']:>7.3f} {avg['spec_ent']:>9.3f} {avg['v_std']:>8.4f}"
        )
    # 锚点检查（预注册第 1 条）
    bad = []
    for f, (d_ref, m_ref) in ANCHOR.items():
        got = next((x[1] for x in table if abs(x[0] - f) < 1e-9), None)
        if got is None:
            bad.append(f"{f}: 缺档")
            continue
        if abs(got["D"] - d_ref) > TOL or abs(got["multi"] - m_ref) > TOL:
            bad.append(
                f"{f}: D {got['D']:.2f}（原 {d_ref}）、多峰 {got['multi']:.1f}（原 {m_ref}）"
            )
    if bad:
        print("锚点重复不出来 ⇒ 按预注册整份作废：" + "；".join(bad))
        return 3

    d0, m0 = table[0][1]["D"], table[0][1]["multi"]
    dm, mm = table[-1][1]["D"], table[-1][1]["multi"]
    inner = [
        r
        for r in table[1:-1]
        if r[1]["D"] > d0 and r[1]["multi"] > m0 and r[1]["D"] > dm and r[1]["multi"] > mm
    ]
    if inner:
        best = max(inner, key=lambda r: r[1]["D"])
        print(
            f"Z-6a 成立：σ*/v_std = {best[0]:.2f}，D {best[1]['D']:.2f} > 两端（{d0:.2f}/{dm:.2f}）"
        )
        return 0
    ds = [r[1]["D"] for r in table]
    if ds == sorted(ds) or ds == sorted(ds, reverse=True):
        print(f"Z-6b：D 单调（{[f'{x:.2f}' for x in ds]}）⇒ 温度旋钮，不是抗原")
        return 2
    print(f"Z-6c 或无峰：D = {[f'{x:.2f}' for x in ds]}，不满足倒 U")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
