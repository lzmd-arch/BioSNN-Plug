"""把她的完整基因组变成二进制喂给她，看她输出一个怎样的基因组

用户 2026-11-18：「把完整基因组二进制给她，看她输出了一个怎样的基因组。」

**自指实验**：她读自己的基因组 → 输出脉冲 → 我们把脉冲**读成基因组** → 它是什么？

判据不是"像不像"，而是四件可测的事：

1. **能不能解析**（有没有 MAGIC / 校验和 / 器结构）；
2. **组成**（碱基频率、GC）与她自己、与随机流各差多少；
3. **二阶结构**（2-mer 分布）是否保留了她基因组的特征；
4. **控制**：同样长度的随机比特喂进去，输出读成基因组是什么样。
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts.m6_pools import build_pools, run_spont  # noqa: E402
from scripts.silicon_genome import birth, split_segment  # noqa: E402

OUT = ROOT / "sweep_results" / "genome_through_her"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
B2A = "ACGT"


def to_bits(seq: str) -> torch.Tensor:
    idx = {c: i for i, c in enumerate(B2A)}
    out = []
    for ch in seq:
        v = idx.get(ch, 0)
        out += [(v >> 1) & 1, v & 1]
    return torch.tensor(out, dtype=torch.long)


def from_values(x: torch.Tensor) -> str:
    """1024 个实数 → 以中位数为阈值 → 1024 bit → 512 碱基。"""
    bits = (x > x.median()).long().tolist()
    s = []
    for i in range(0, len(bits) - 1, 2):
        s.append(B2A[(bits[i] << 1) | bits[i + 1]])
    return "".join(s)


def stats(seq: str) -> dict:
    n = len(seq)
    if n == 0:
        return {}
    freq = {b: seq.count(b) / n for b in B2A}
    gc = (seq.count("G") + seq.count("C")) / n
    kmers = {}
    for i in range(n - 1):
        kmers[seq[i : i + 2]] = kmers.get(seq[i : i + 2], 0) + 1
    tot = max(sum(kmers.values()), 1)
    ent = -sum((c / tot) * __import__("math").log2(c / tot) for c in kmers.values() if c)
    return {"len": n, "freq": freq, "gc": gc, "kmer_entropy": ent}


@torch.no_grad()
def respond(bits: torch.Tensor) -> torch.Tensor:
    net = build_pools(7, DEV, 4, 0.0, p_long=0.0)
    hist = bits.unsqueeze(0).to(DEV)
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
    return rates[0].cpu()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    g = birth(7, n_organs=22, telomere_repeats=60)
    hb = to_bits(g)
    out_her = from_values(respond(hb))

    torch.manual_seed(0)
    rnd = torch.randint(0, 2, (len(hb),))
    out_rnd = from_values(respond(rnd))

    sh = stats(g)
    so = stats(out_her)
    sr = stats(out_rnd)
    try:
        split_segment(out_her)
        parses = "能（意外）"
    except Exception as exc:
        parses = f"**不能**：{type(exc).__name__}"

    lines = ["# 把她的基因组二进制喂给她，她输出了一个怎样的基因组", ""]
    lines.append(f"输入：她的完整 SiG 基因组 **{len(g)} bp → {len(hb)} bit**")
    lines.append(f"输出：{len(out_her)} bp（1024 个神经元的发放，按中位数阈值 → 2 bit/碱基）")
    lines.append("")
    lines.append("| | 长度 | GC | 碱基频率 (A/C/G/T) | 2-mer 熵 |")
    lines.append("| :--- | ---: | ---: | :--- | ---: |")
    for name, s in (("**她自己**", sh), ("**她的输出**", so), ("随机比特的对照", sr)):
        f = s["freq"]
        lines.append(
            f"| {name} | {s['len']} | {s['gc']:.3f} | "
            f"{f['A']:.3f} / {f['C']:.3f} / {f['G']:.3f} / {f['T']:.3f} | "
            f"{s['kmer_entropy']:.3f} |"
        )
    lines.append("")
    lines.append(f"她的输出能否被解析成 SiG 基因组：{parses}")
    lines.append("")
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (OUT / "result.json").write_text(
        json.dumps(
            {
                "her_genome": g,
                "her_output": out_her,
                "random_output": out_rnd,
                "stats": {"her": sh, "out": so, "rnd": sr},
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
        newline="\n",
    )
    print("\n".join(lines))
    print("\n她的输出（前 120 bp）：")
    print(" ", out_her[:120])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
