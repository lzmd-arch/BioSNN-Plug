"""用语言告诉她每个字母的含义，再把基因组喂给她

用户 2026-11-18：
> 「这些字母本身就不像中文一样带信息，那么用语言告诉她每个字母的含义，再把基因组喂给她。
>   注意我们是一个有记忆的系统。」

## 设计

输入是**同一条流**：说明（二进制化的中文）在前，她的基因组（二进制）在后。
她的状态跨过两段 ⇒ **说明的残留就是"记忆"**。

## 必须排除的混淆

**更多的输入本来就会改变状态。** 所以不能拿"有说明 vs 没说明"比——
那测的是长度，不是含义。

⇒ 四档**说明长度完全相同**，只换内容：

| 档 | 前面的说明 |
| :--- | :--- |
| **A 无** | （空） |
| **B 真说明** | 「A腺嘌呤C胞嘧啶G鸟嘌呤T胸腺嘧啶每三个字母是一个密码子」 |
| **C 假说明** | 同长度、但讲的是别的东西（「春夏秋冬四季轮转各有其序每三个字符是一组」） |
| **D 随机** | 同长度的随机比特 |

**判据**：若 `B` 与 `C` 的响应差异 **不小于** `B` 与 `D` 的差异，
说明**内容的"像不像一句有结构的话"起了作用**；
若 `B≈C≈D` 且三者都远离 `A`，那就只是"多了点输入"，**语言没起作用**。
"""

from __future__ import annotations

import pathlib as _pathlib
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts.m6_pools import build_pools, run_spont  # noqa: E402
from scripts.silicon_genome import birth  # noqa: E402

OUT = ROOT / "sweep_results" / "tell_her"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
B2A = "ACGT"
REAL = "A腺嘌呤C胞嘧啶G鸟嘌呤T胸腺嘧啶每三个字母是一个密码子"
FAKE = "春夏秋冬四季轮转自有其序每一段时间是一个周期啊"


def bits(text: str, nbits: int) -> list[int]:
    raw = "".join(f"{b:08b}" for b in text.encode("utf-8"))
    if len(raw) < nbits:
        raw = (raw * (nbits // max(len(raw), 1) + 1))[:nbits]
    return [int(c) for c in raw[:nbits]]


def genome_bits(seq: str, nbits: int) -> list[int]:
    idx = {c: i for i, c in enumerate(B2A)}
    out = []
    for ch in seq:
        v = idx.get(ch, 0)
        out += [(v >> 1) & 1, v & 1]
    return out[:nbits]


@torch.no_grad()
def respond(stream: list[int]) -> torch.Tensor:
    net = build_pools(7, DEV, 4, 0.0, p_long=0.0)
    h = torch.tensor(stream, dtype=torch.long).unsqueeze(0).to(DEV)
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
        hist_in=h,
        t_spont=512,
        record_len=256,
        net=net,
        field_radius=12,
        g_field=0.25,
        g_local=2.0,
        f_target=0.08,
    )
    return rates[0].cpu()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    g = birth(7, n_organs=22, telomere_repeats=60)
    n_desc = 8 * len(REAL.encode("utf-8"))  # 说明的比特数（三档严格等长）
    gb = genome_bits(g, 600)
    torch.manual_seed(0)
    rnd = [int(x) for x in torch.randint(0, 2, (n_desc,))]
    streams = {
        "A 无说明": gb,
        "B 真说明": bits(REAL, n_desc) + gb,
        "C 假说明": bits(FAKE, n_desc) + gb,
        "D 随机": rnd + gb,
    }
    r = {k: respond(v) for k, v in streams.items()}

    def dist(a, b):
        return float((r[a] - r[b]).norm() / r[a].norm().clamp(min=1e-9))

    lines = ["# 用语言告诉她字母的含义，再喂基因组", ""]
    lines.append(f"说明 {n_desc} bit（四档**等长**），基因组 {len(gb)} bit")
    lines.append("")
    lines.append("| 对 | 响应的相对距离 |")
    lines.append("| :--- | ---: |")
    for a, b in (
        ("A 无说明", "B 真说明"),
        ("A 无说明", "C 假说明"),
        ("A 无说明", "D 随机"),
        ("B 真说明", "C 假说明"),
        ("B 真说明", "D 随机"),
        ("C 假说明", "D 随机"),
    ):
        lines.append(f"| {a} vs {b} | {dist(a, b):.4f} |")
    lines.append("")
    _d_with = dist("A 无说明", "B 真说明")
    d_real_fake = dist("B 真说明", "C 假说明")
    d_real_rnd = dist("B 真说明", "D 随机")
    # **三个数必须一起读**：真 vs 假（内容差）、真 vs 随机（结构差）
    if d_real_fake >= d_real_rnd:
        verdict = "**内容起作用**：真说明与假说明的差别 ≥ 与随机的差别。"
    elif d_real_rnd > 3 * max(d_real_fake, 1e-9):
        verdict = (
            f"**内容完全没起作用**：真说明与假说明几乎相同（{d_real_fake:.3f}），"
            f"而中文与随机比特差 {d_real_rnd:.3f}。"
            "⇒ **她只分出'像不像有结构的文本'，一个字都没读进去。**"
        )
    else:
        verdict = "**判不了**：内容差与结构差同量级，这一档没有分辨力。"
    lines += [f"**判**：{verdict}", ""]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
