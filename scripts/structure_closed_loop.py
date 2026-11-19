"""闭环 token 流的**结构检验**：她说的是"丰富"还是"掷骰子"？

仪器复用 `scripts/m6ay2_structure.py`（LZ76 / 一阶自相关 / 压缩长度 / 熵匹配 shuffle）。
判据沿用 `prereg-behavior-structure-v1.md`：

- **S-1**：真实串的 LZ **显著低于**熵匹配 shuffle（结构 ⇒ 可压缩）；
- **S-2**：若 S-1 不过，至少一个其它结构测度显著；
- **S-3**：对照串（周期 4）必须显示出结构（仪器有效）。

熵在极大值处分不清"丰富"与"噪声"——**所以必须比结构，不比熵**。
"""

from __future__ import annotations

import json
import math
import pathlib as _pathlib
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.m6ay2_structure import (  # noqa: E402
    autocorr1,
    comp_len,
    lz_norm,
    self_check,
    shuffled,
)

N_SH = 200  # law=instrument shuffle 次数


def entropy(syms) -> float:
    n = len(syms)
    from collections import Counter

    c = Counter(syms)
    return -sum(v / n * math.log2(v / n) for v in c.values())


def test_stream(syms, tag: str, base: int) -> dict:
    lz = lz_norm(syms)
    ac = abs(autocorr1(syms))
    cl = comp_len([s % 256 for s in syms]) if max(syms) > 255 else comp_len(syms)
    lzs, acs, cls = [], [], []
    for k in range(N_SH):
        sh = shuffled(syms, base + k)
        lzs.append(lz_norm(sh))
        acs.append(abs(autocorr1(sh)))
        cl_syms = [s % 256 for s in sh] if max(sh) > 255 else sh
        cls.append(comp_len(cl_syms))
    lzs.sort()
    acs.sort()
    cls.sort()
    p_lz = sum(1 for v in lzs if v <= lz) / N_SH
    p_ac = sum(1 for v in acs if v <= ac) / N_SH
    p_cl = sum(1 for v in cls if v >= cl) / N_SH
    row = {
        "tag": tag,
        "n": len(syms),
        "entropy": round(entropy(syms), 4),
        "lz": round(lz, 4),
        "lz_sh_med": round(lzs[N_SH // 2], 4),
        "p_lz": round(p_lz, 3),
        "ac": round(ac, 4),
        "ac_sh_med": round(acs[N_SH // 2], 4),
        "p_ac": round(p_ac, 3),
        "cl": round(cl, 4),
        "cl_sh_med": round(cls[N_SH // 2], 4),
        "p_cl": round(p_cl, 3),
        "S-1": p_lz < 0.05,
        "S-2": (p_ac > 0.95) or (p_cl < 0.05),
    }
    print(
        f"  {tag:<10} n={len(syms):<4} 熵 {row['entropy']:.2f}  LZ {lz:.4f} vs {row['lz_sh_med']:.4f} "
        f"(p={p_lz:.3f})  自相关 {ac:.3f} vs {row['ac_sh_med']:.3f}  压缩 {cl:.3f} vs {row['cl_sh_med']:.3f}"
    )
    return row


def main() -> int:
    print("S-0 仪器自检：", self_check())
    data = json.loads(
        (ROOT / "sweep_results" / "closed_loop" / "result.json").read_text(encoding="utf-8")
    )
    rows = []
    for i, r in enumerate(data["rows"]):
        rows.append(test_stream(r["emitted"], f"seed{i}", 5000 + i * 1000))
    # 对照：周期 4（必须有结构）与均匀随机（应当没有）
    ctrl_per = [i % 4 for i in range(100)]
    import torch as _t

    _g = _t.Generator().manual_seed(4242)
    ctrl_rand = [int(x) for x in _t.randint(0, 64, (100,), generator=_g)]
    rows.append(test_stream(ctrl_per, "对照-周期4", 9000))
    rows.append(test_stream(ctrl_rand, "对照-伪随机", 9500))
    s1 = [r for r in rows[:3] if r["S-1"]]
    s2 = [r for r in rows[:3] if r["S-2"]]
    print()
    print(f"S-1（真实 LZ 显著低于 shuffle）：{len(s1)}/3")
    print(f"S-2（其它结构测度显著）：{len(s2)}/3")
    ctrl_ok = rows[-2]["S-1"]
    print(f"S-3 对照（周期 4 应有结构）：{'过' if ctrl_ok else '**不过——仪器或任务有问题**'}")
    verdict = (
        "真丰富"
        if len(s1) >= 2
        else ("弱结构" if s2 else ("**伪丰富**" if ctrl_ok else "不可判（仪器）"))
    )
    print("判定：", verdict)
    out = ROOT / "sweep_results" / "closed_loop" / "structure.json"
    out.write_text(
        json.dumps({"rows": rows, "verdict": verdict}, ensure_ascii=False, indent=1),
        encoding="utf-8",
        newline="\n",
    )
    print("写到", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
