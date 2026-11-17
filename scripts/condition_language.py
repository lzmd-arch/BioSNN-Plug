"""把**内容**和**后果**绑上：教她一段话的意思

用户 2026-11-18：
> 「语言能给她含义 ❌（真说明 vs 假说明 0.19，读不进内容）；后果比符号重 13.4 倍。
>   把内容和后果绑上就好了，这本就是教她。」

## 设计

- **线索 A**：真说明的比特流（「A腺嘌呤C胞嘧啶G鸟嘌呤T胸腺嘧啶…」）
- **线索 B**：同长度假说明的比特流（讲四季轮转）
- **后果**：只有 A 之后换 `g_local`（2.0 → 0.5）；B 之后不换（保持 2.0）

## 读数：**内容的分辨率**

`sep = ‖probe(A) − probe(B)‖ / (‖probe(A)‖ + ‖probe(B)‖)`

- 训练前测一次，训练后测一次；
- **配对档的 `sep` 增长显著大于不配对档** ⇒ **内容因后果而变得可分辨**
  ⇒ 在最小意义上，她"学会了这两段话不是一回事"。

## 三档（缺一不可）

| 档 | 后果 | `stdp` |
| :--- | :--- | :--- |
| **配对** | A→0.5，B→2.0 | 0.05 |
| **不配对** | A→0.5，B→0.5 | 0.05 |
| **无可塑** | A→0.5，B→2.0 | 0 |

**探针一律 `stdp=0`**：只读，不改权重。
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts.m6_pools import build_pools, run_spont  # noqa: E402

OUT = ROOT / "sweep_results" / "condition_language"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
TSP, TRIALS = 128, 48
REAL = "A腺嘌呤C胞嘧啶G鸟嘌呤T胸腺嘧啶每三个字母是一个密码子"
FAKE = "春夏秋冬四季轮转自有其序每一段时间是一个周期啊"


def to_bits(text: str, n: int = 128) -> list[int]:
    raw = "".join(f"{b:08b}" for b in text.encode("utf-8"))
    if len(raw) < n:
        raw = (raw * (n // max(len(raw), 1) + 1))[:n]
    return [int(c) for c in raw[:n]]


CUE_A, CUE_B = to_bits(REAL), to_bits(FAKE)


@torch.no_grad()
def step(net, hist, g, stdp, v0=None, spont=False, norm=1, tau=0.0, din=0.0):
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
        stdp_spont=spont,
        stdp_norm_every=norm,
        stdp_trace_tau=tau,
        stdp_in=din,
    )
    return v


def probe(net, hist):
    return step(net, hist, 2.0, 0.0)


def sep(net) -> float:
    a, b = probe(net, CUE_A), probe(net, CUE_B)
    return float((a - b).norm() / (a.norm() + b.norm()).clamp(min=1e-9))


def run_arm(
    pair_b: bool,
    stdp: float,
    spont: bool = False,
    norm: int = 1,
    tau: float = 0.0,
    din: float = 0.0,
) -> dict:
    net = build_pools(7, DEV, 4, 0.0, p_long=0.0)
    before = sep(net)
    for i in range(TRIALS):
        if i % 2 == 0:
            v = step(net, CUE_A, 2.0, stdp, spont=spont, norm=norm, tau=tau, din=din)
            step(net, CUE_B, 0.5, stdp, v0=v, spont=spont, norm=norm, tau=tau, din=din)
        else:
            v = step(net, CUE_B, 2.0, stdp, spont=spont, norm=norm, tau=tau, din=din)
            step(
                net,
                CUE_A,
                0.5 if pair_b else 2.0,
                stdp,
                v0=v,
                spont=spont,
                norm=norm,
                tau=tau,
                din=din,
            )
    after = sep(net)
    return {"before": before, "after": after, "ratio": after / max(before, 1e-12)}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    cfgs = (
        ("旧·仅历史期·每步归一", False, 1, 0.0, 0.0),
        ("新+痕迹", True, TSP, 0.99, 0.0),
        ("新+痕迹+输入可塑", True, TSP, 0.99, 0.005),
    )
    for tag, sp, nm, ta, di in cfgs:
        for arm, pb, eta in (("配对", False, 0.05), ("不配对", True, 0.05), ("无可塑", False, 0.0)):
            res[f"{tag} / {arm}"] = run_arm(pb, eta, spont=sp, norm=nm, tau=ta, din=di)
    lines = ["# 把内容和后果绑上", ""]
    lines.append(f"{TRIALS} 次试验，线索 = 真说明 vs 假说明的比特流（各 {len(CUE_A)} bit）")
    lines.append("")
    lines.append("| 档 | 训练前 sep | 训练后 sep | 增长 |")
    lines.append("| :--- | ---: | ---: | ---: |")
    for k, v in res.items():
        lines.append(f"| {k} | {v['before']:.4f} | {v['after']:.4f} | **{v['ratio']:.3f}×** |")
    new = "新+痕迹+输入可塑"
    p = res[f"{new} / 配对"]["ratio"]
    u = res[f"{new} / 不配对"]["ratio"]
    z = res[f"{new} / 无可塑"]["ratio"]
    lines.append("")
    if p > 1.10 and p > 1.10 * u and abs(z - 1.0) < 0.02:
        verdict = f"**内容被后果点亮了**：配对档分辨率 ×{p:.3f}，不配对 ×{u:.3f}，无可塑 ×{z:.3f}。"
    elif abs(p - 1.0) < 0.05:
        verdict = f"**没学会**：配对档分辨率只 ×{p:.3f}。"
    else:
        verdict = f"**分不开**：配对 ×{p:.3f}，不配对 ×{u:.3f}，无可塑 ×{z:.3f}。"
    lines += [f"**判**：{verdict}", ""]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (OUT / "result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
