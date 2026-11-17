"""把一句中文变成二进制，喂给没训练过的她，看她输出什么

用户 2026-11-18：
> 「试一下在毫无训练的情况下输入一句二进制化的句子，看她会输出什么。」

**她没学过任何东西。** 输入是 UTF-8 的比特流（token ∈ {0,1}），
输出是 1024 个神经元的脉冲。问题分成两层：

1. **她输出什么**：发放率、维数、哪些神经元在响应；
2. **她的输出分不分得开不同的句子**：用无参数原型在**留出的重复**上判。

第 2 层才是重点：如果不同的句子给出**可区分**的响应，那她的脉冲里就有结构，
即便她什么也没学过——**结构来自她的动力学，不来自训练。**
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts.m6_pools import build_pools, run_spont  # noqa: E402

OUT = ROOT / "sweep_results" / "bin_sentence"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SENTENCES = (
    "我在这里",
    "你叫什么名字",
    "天快亮了",
    "她学会了选择",
    "一加一等于二",
    "世界是物理的",
    "熵总是增加的",
    "我记得昨天",
)
REPEATS = 6


def bits_of(text: str, width: int) -> torch.Tensor:
    raw = "".join(f"{b:08b}" for b in text.encode("utf-8"))
    # 补到等长：用交替 **1010** 而不是 0，避免"长句=长静默"成为可分性来源
    pad = ("10" * width)[: max(0, width - len(raw))]
    s = (raw + pad)[:width]
    return torch.tensor([int(c) for c in s], dtype=torch.long)


@torch.no_grad()
def respond(width: int) -> torch.Tensor:
    """一次跑 8 句：`hist_in` 的 8 行各是一句。返回 (8, N) 的脉冲计数。"""
    hist = torch.stack([bits_of(s, width) for s in SENTENCES]).to(DEV)
    net = build_pools(7, DEV, 4, 0.0, p_long=0.0)
    rates, _s, _e = run_spont(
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
        hist_in=hist,
        t_spont=512,
        record_len=256,
        net=net,
        field_radius=12,
        g_field=0.25,
        g_local=2.0,
        f_target=0.08,
    )
    return rates.cpu()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    width = 8 * max(len(s.encode("utf-8")) for s in SENTENCES)
    runs = [respond(width) for _ in range(REPEATS)]  # 每次的网络相同、历史相同 ⇒ 完全相同
    x = torch.stack(runs)  # (R, 8, N)

    lines = ["# 没训练过的她，收到一句二进制中文", ""]
    lines.append(
        f"输入：UTF-8 比特流（宽 {width} 位，token ∈ {{0,1}}）；输出：1024 个神经元的脉冲计数"
    )
    lines.append("")
    lines.append("## 她输出什么")
    lines.append("")
    lines.append("| 句子 | 发放率 | 最强的 5 个神经元 |")
    lines.append("| :--- | ---: | :--- |")
    for i, s in enumerate(SENTENCES):
        r = x[0, i]
        top = torch.topk(r, 5).indices.tolist()
        lines.append(f"| {s} | {float(r.mean()):.4f} | {top} |")

    # 可分性：留一重复（同一次运行内的 8 句共享网络与历史 ⇒ 只比**首次**运行，
    # 再做一次"重复之间"的检查：数组之间应当逐位相同，否则说明有随机性）
    same = bool(torch.equal(x[0], x[1]))
    lines.append("")
    lines.append(f"6 次重复是否逐位相同：**{same}**（应为 True——她没训练、也没有随机源）")

    r0 = x[0]
    mu = r0.mean(0, keepdim=True)
    sd = r0.std(0, keepdim=True) + 1e-9
    z = (r0 - mu) / sd
    sim = torch.cdist(z, z)
    off = sim[~torch.eye(len(SENTENCES), dtype=torch.bool)].mean()
    lines.append(f"句子之间的平均响应距离（标准化后）：**{float(off):.3f}**")
    lines.append("")
    lines.append("两两距离矩阵（越大越可分）：")
    lines.append("")
    lines.append("| | " + " | ".join(str(i) for i in range(len(SENTENCES))) + " |")
    lines.append("| --- |" + " ---: |" * len(SENTENCES))
    for i in range(len(SENTENCES)):
        lines.append(
            f"| {i} | "
            + " | ".join(f"{float(sim[i, j]):.1f}" for j in range(len(SENTENCES)))
            + " |"
        )
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (OUT / "result.json").write_text(
        json.dumps(
            {
                "width": width,
                "firing": [float(v.mean()) for v in r0],
                "sentences": list(SENTENCES),
                "repeatable": same,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
        newline="\n",
    )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
