"""L-1：她能不能有一个**二进制字母表**

用户 2026-11-18：
> 「她记住了两点符号不一样，这就足够教会她二进制语言了。」

## 设计

- **符号**：token `0` 与 token `1`（最原始的二进制）；
- **训练**：交替喂 64 个 token 的 0 块 / 1 块，20 轮，`stdp_in` 打开；
- **探针**：只用 16 个 token 的块读她的状态（`stdp=0`，不改权重）；
- **读数**：`sep = ‖probe(0) − probe(1)‖ / (‖probe(0)‖ + ‖probe(1)‖)`

## 三档

| 档 | `stdp_in` | `stdp` | 问的是 |
| :--- | :--- | :--- | :--- |
| **输入可塑** | 0.005 | 0 | 符号的入口会变吗 |
| **无可塑** | 0 | 0 | 基线（应逐位不动） |
| **仅循环可塑** | 0 | 0.05 | 只有 `wrec` 动（旧路径） |

## 两个方向都有意义

- **`sep` 上升** ⇒ 字母表成立，L-1 过；
- **`sep` 下降** ⇒ **自持流形把符号吞掉了** —— 那是比 L-1 更重要的结论：
  **她的流形太自持，任何符号都会被吸成同一个**。
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts.m6_pools import build_pools, run_spont  # noqa: E402

OUT = ROOT / "sweep_results" / "alphabet_l1"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
TSP, BLOCK, ROUNDS = 256, 64, 20


@torch.no_grad()
def step(net, hist, stdp=0.0, din=0.0, v0=None):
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
        g_local=2.0,
        f_target=0.08,
        stdp=stdp,
        stdp_in=din,
        return_state=True,
    )
    return v


def sep(net) -> float:
    a, b = step(net, [0] * 16), step(net, [1] * 16)
    return float((a - b).norm() / (a.norm() + b.norm()).clamp(min=1e-9))


def run_arm(stdp: float, din: float) -> dict:
    net = build_pools(7, DEV, 4, 0.0, p_long=0.0)
    before = sep(net)
    for _ in range(ROUNDS):
        step(net, [0] * BLOCK, stdp=stdp, din=din)
        step(net, [1] * BLOCK, stdp=stdp, din=din)
    after = sep(net)
    return {"before": before, "after": after, "ratio": after / max(before, 1e-12)}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {
        "输入可塑（stdp_in=0.005）": run_arm(0.0, 0.005),
        "无可塑": run_arm(0.0, 0.0),
        "仅循环可塑（stdp=0.05）": run_arm(0.05, 0.0),
    }
    lines = ["# L-1：她能不能有一个二进制字母表", ""]
    lines.append(
        f"符号 = token 0 / token 1；训练 {ROUNDS} 轮 × 64 token；探针 16 token（`stdp=0`）"
    )
    lines.append("")
    lines.append("| 档 | 训练前 sep | 训练后 sep | 变化 |")
    lines.append("| :--- | ---: | ---: | ---: |")
    for k, v in res.items():
        lines.append(f"| {k} | {v['before']:.4f} | {v['after']:.4f} | **{v['ratio']:.3f}×** |")
    d = res["输入可塑（stdp_in=0.005）"]["ratio"]
    z = res["无可塑"]["ratio"]
    r = res["仅循环可塑（stdp=0.05）"]["ratio"]
    lines.append("")
    if abs(z - 1.0) > 0.02:
        verdict = f"**仪器有问题**：无可塑档变了 ×{z:.3f}，那不是学习。"
    elif d > 1.10:
        verdict = f"**字母表成立**：输入可塑档 sep ×{d:.3f}（仅循环可塑 ×{r:.3f}）。"
    elif d < 0.90:
        verdict = (
            f"**流形把符号吞掉了**：输入可塑档 sep ×{d:.3f} ⇒ 两位被吸向同一处。"
            f"（仅循环可塑 ×{r:.3f}）——这比'字母表没建成'更重要。"
        )
    else:
        verdict = f"**没变化**：输入可塑档 ×{d:.3f}，与基线不可分。"
    lines += [f"**判**：{verdict}", ""]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (OUT / "result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
