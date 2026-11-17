"""条件化：**同一个符号反复伴随同一种后果，她会不会提前反应**

用户 2026-11-18：「同一个符号反复伴随同一种后果，看她会不会逐渐对它'提前反应'
——那才是'她读懂了'。」

## 设计

一次试验 = 两段：

1. **符号段**：固定 128 个 token，`g_local = 2.0`；
2. **后果段**：128 步，**换成 `g_local = 0.5`**——这是她**自己的身体**变了，不是输入变了。

两段之间用 `v0` 接上（`v0` 在自发期前覆盖状态，正好是"接着跑"）。
**同一个 `net` 贯穿 40 次试验**，所以 `wrec` 上的 STDP 会累积。

## 读数

`gap(t) = ‖符号末态 − 后果末态‖ / ‖后果末态‖`

- **会学** ⇒ `gap` 随 t **下降**（符号把她提前带到后果那个状态附近）；
- **不学** ⇒ `gap` 平。

## 三档（缺一不可）

| 档 | 配对 | `stdp` | 排除的伪影 |
| :--- | :--- | :--- | :--- |
| **P** | 有 | 0.05 | — |
| **P0** | 有 | **0** | "不是可塑性给的" |
| **U** | **无**（后果段也用 2.0） | 0.05 | "不是重复本身给的" |
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts.m6_pools import build_pools, run_spont  # noqa: E402

OUT = ROOT / "sweep_results" / "conditioning"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
BLOCK, TSP, TRIALS = 128, 128, 40
SYMBOL = [3, 3, 0, 3, 3, 0] * 22
NEUTRAL = [1, 2, 1, 2, 1, 2] * 22


@torch.no_grad()
def trial(net, hist, g, stdp, v0=None):
    _r, _s, _e, v = run_spont(
        7,
        0.5,
        0,
        0.7,
        0.02,
        DEV,
        4,
        0.0,
        0.0,
        -1.0,
        hist_in=torch.tensor(hist, dtype=torch.long).unsqueeze(0).to(DEV),
        t_spont=TSP,
        record_len=TSP // 2,
        net=net,
        v0=v0,
        field_radius=12,
        g_field=0.25,
        g_local=g,
        f_target=0.08,
        stdp=stdp,
        return_state=True,
    )
    return v


def probe(net, hist) -> torch.Tensor:
    """**只读探针**：只给符号、不给后果，`stdp=0` ⇒ 不修改她的权重。"""
    return trial(net, hist, 2.0, 0.0)


def run_arm(paired: bool, stdp: float) -> dict:
    """**探针漂移**：每 5 次试验，用只有符号的探针读一次她的状态。

    读数 = 符号探针的漂移 − 中性探针的漂移。
    **探针里没有后果** ⇒ 工作点差异这个混淆被去掉。
    """
    net = build_pools(7, DEV, 4, 0.0, p_long=0.0)
    ps, pn = [probe(net, SYMBOL)], [probe(net, NEUTRAL)]
    for t in range(TRIALS):
        v = trial(net, SYMBOL, 2.0, stdp)
        trial(net, NEUTRAL, 0.5 if paired else 2.0, stdp, v0=v)
        if (t + 1) % 5 == 0:
            ps.append(probe(net, SYMBOL))
            pn.append(probe(net, NEUTRAL))
    d_sym = [float((x - ps[0]).norm() / ps[0].norm().clamp(min=1e-9)) for x in ps[1:]]
    d_neu = [float((x - pn[0]).norm() / pn[0].norm().clamp(min=1e-9)) for x in pn[1:]]
    return {"sym": d_sym, "neu": d_neu}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {
        "P 配对+可塑": run_arm(True, 0.05),
        "P0 配对+无可塑": run_arm(True, 0.0),
        "U 无配对+可塑": run_arm(False, 0.05),
    }
    lines = ["# 条件化：同一个符号反复伴随同一种后果", ""]
    lines.append(
        f"{TRIALS} 次试验，符号段 {BLOCK} token（`g_local=2.0`），后果段 `g_local=0.5`；"
        "每 5 次用**只读探针**（只有符号、`stdp=0`）读一次她的状态"
    )
    lines.append("")
    lines.append("| 档 | 符号探针漂移（末值） | 中性探针漂移（末值） | **差** |")
    lines.append("| :--- | ---: | ---: | ---: |")
    diff = {}
    for k, v in res.items():
        ds, dn = v["sym"][-1], v["neu"][-1]
        diff[k] = ds - dn
        lines.append(f"| {k} | {ds:.4f} | {dn:.4f} | **{ds - dn:+.4f}** |")
    p_, p0_, u_ = diff["P 配对+可塑"], diff["P0 配对+无可塑"], diff["U 无配对+可塑"]
    lines.append("")
    if p_ > 0.05 and p0_ < 0.02 and u_ < 0.02:
        verdict = "**她提前反应了**：只有'配对 + 可塑'这一档，符号探针出现正漂移差。"
    elif p_ > 0.05:
        verdict = (
            f"**不是学习**：P 有漂移差 {p_:+.4f}，但对照也在动（P0 {p0_:+.4f}，U {u_:+.4f}）。"
        )
    else:
        verdict = f"**没学会**：配对+可塑的漂移差只有 {p_:+.4f}。"
    lines += [f"**判**：{verdict}", ""]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (OUT / "result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
