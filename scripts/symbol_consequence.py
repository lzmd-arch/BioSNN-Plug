"""符号 vs 后果：**含义到底住在符号里，还是住在后果里**

用户 2026-11-18 那条线的直接检验：

> 「含义不该被讲，该被付代价。」

## 设计：2×2

- **符号**：整段输入的**最后一个 token**（`3` 或 `0`，两个不同的比特图案）；
- **后果**：读完这段之后，她**以哪个 `g_local` 进入自发期**（2.0 或 0.5）。

| | 后果 2.0（阻尼强） | 后果 0.5（阻尼弱） |
| :--- | :--- | :--- |
| 符号 `3` | A | C |
| 符号 `0` | B | D |

## 判据

- **后果主效应 ≫ 符号主效应** ⇒ **符号本身不重要，后果重要** ⇒
  "符号只在有后果时才有分量"这条**成立**，grounding 有机制可建；
- **符号主效应 ≫ 后果主效应** ⇒ 她的响应由比特图案决定，
  后果只是背景 ⇒ **"付代价"这条路也要重想**；
- 两者同量级 ⇒ 分不开。
"""

from __future__ import annotations

import itertools
import pathlib as _pathlib
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts.m6_pools import build_pools, run_spont  # noqa: E402
from scripts.silicon_genome import birth  # noqa: E402

OUT = ROOT / "sweep_results" / "symbol_consequence"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
B2A = "ACGT"
#: 符号占多少个 token——**必须和有分量**，
#: 1 个 token 对 600 个输入的影响是 1/600，那测出来的是位置不是含义
SYMBOL_SPAN = 200  # law=instrument 符号长度


def genome_bits(seq: str, nbits: int) -> list[int]:
    idx = {c: i for i, c in enumerate(B2A)}
    out: list[int] = []
    for ch in seq:
        v = idx.get(ch, 0)
        out += [(v >> 1) & 1, v & 1]
    return out[:nbits]


@torch.no_grad()
def respond(stream: list[int], consequence: float) -> torch.Tensor:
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
        g_local=consequence,
        f_target=0.08,
    )
    return rates[0].cpu()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    g = birth(7, n_organs=22, telomere_repeats=60)
    base = genome_bits(g, 600)
    cells: dict[tuple[int, float], torch.Tensor] = {}
    for sym, cons in itertools.product((3, 0), (2.0, 0.5)):
        cells[(sym, cons)] = respond([*base[:-SYMBOL_SPAN], *([sym] * SYMBOL_SPAN)], cons)
    names = {(3, 2.0): "A", (0, 2.0): "B", (3, 0.5): "C", (0, 0.5): "D"}

    def d(k1, k2):
        return float((cells[k1] - cells[k2]).norm() / cells[k1].norm().clamp(min=1e-9))

    sym_eff = (d((3, 2.0), (0, 2.0)) + d((3, 0.5), (0, 0.5))) / 2  # 同后果、不同符号
    con_eff = (d((3, 2.0), (3, 0.5)) + d((0, 2.0), (0, 0.5))) / 2  # 同符号、不同后果

    lines = ["# 符号 vs 后果", ""]
    lines.append("| | 后果 2.0 | 后果 0.5 |")
    lines.append("| :--- | ---: | ---: |")
    lines.append("| 符号 3 | A | C |")
    lines.append("| 符号 0 | B | D |")
    lines.append("")
    lines.append("| 对 | 距离 |")
    lines.append("| :--- | ---: |")
    for k1, k2 in itertools.combinations(sorted(cells, key=lambda k: names[k]), 2):
        lines.append(f"| {names[k1]}–{names[k2]} | {d(k1, k2):.4f} |")
    lines.append("")
    lines.append(f"- **符号主效应**（同后果、换符号）：**{sym_eff:.4f}**")
    lines.append(f"- **后果主效应**（同符号、换后果）：**{con_eff:.4f}**")
    lines.append("")
    if con_eff > 3 * max(sym_eff, 1e-9):
        verdict = "**后果主导** ⇒ 符号只在与后果绑定时才有分量，grounding 有机制可建。"
    elif sym_eff > 3 * max(con_eff, 1e-9):
        verdict = "**符号主导** ⇒ 她的响应由比特图案决定，'付代价'这条路要重想。"
    else:
        verdict = "**两者同量级** ⇒ 这一档分不开。"
    lines += [f"**判**：{verdict}", ""]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
