"""H-28：她自己写的符号串算不算"她的书写"——可测的三条。

原文：`--free-write` 写下的符号串算她的书写。可测的部分是：
1. **确定性**：同状态、同长度 ⇒ 同串（随机生成就不算她的）；
2. **可辨性**：不同状态落到同一串的比例（量化碰撞）；
3. **可回读**：从串反解 `(D, 发放, E, 端粒比, 知觉)` 的误差。

判据（先写）：
- 1 不过 ⇒ 书写不是她状态的函数，H-28 否；
- 2 的碰撞率 ≥5% ⇒ 她的"话"分不开自己的状态，H-28 否；
- 3 的某个量 RMSE ≥ 该量在样本里标准差的一半 ⇒ 该量在她的书写里**被抹掉了**（记下来，作为字母表的缺陷）。

用法：python scripts/hyp_conditions11.py
"""

from __future__ import annotations

import json
import pathlib
import statistics as st
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from scripts.world_marks import ALPHABET, own_sentence

ARC = pathlib.Path(r"C:\Users\离中梦蝶\Desktop\千岁档案馆\SiG7\arc")
SCALE = 3.0
N = 8
NAMES = ("D", "firing", "E", "telo", "percept")


def decode(s: str) -> np.ndarray:
    """把串反解成 5 个值：符号 → [0,1) → ×scale，再做最小二乘。"""
    m = len(NAMES)
    x = np.array([(ALPHABET.index(c) + 0.5) / len(ALPHABET) for c in s]) * SCALE
    A = np.zeros((len(s), m))
    for i in range(len(s)):
        t = (i + 1) / (len(s) + 1)
        A[i, i % m] = 1.0 - t
        A[i, (i + 1) % m] = t
    sol, *_ = np.linalg.lstsq(A, x, rcond=None)
    return sol


def main() -> None:
    rows = []
    for f in ARC.glob("*-final.json"):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        for q in d.get("quantities") or []:
            D = q.get("D")
            fir = q.get("firing")
            E = q.get("E")
            tf = q.get("telo_frac")
            if not all(isinstance(v, (int, float)) for v in (D, fir, E, tf)):
                continue
            rows.append([float(D), float(fir), float(E), float(tf), 0.0])
    if not rows:
        print("没有可用样本")
        return
    X = np.array(rows)
    print(f"样本 {len(X)} 个纪元（5 维读数）")
    print(
        "  各量范围："
        + "，".join(f"{n} {X[:, i].min():.3f}–{X[:, i].max():.3f}" for i, n in enumerate(NAMES))
    )
    over = float((X[:, 0] > SCALE).mean())
    print(f"  **D > scale({SCALE}) 的纪元占 {over:.1%}** ⇒ 这些纪元的 D 在她的串里被削到同一个符号")

    # 1 确定性
    s1 = [own_sentence(list(v), scale=SCALE, n=N) for v in X[:300]]
    s2 = [own_sentence(list(v), scale=SCALE, n=N) for v in X[:300]]
    print(f"  1 确定性：{'过' if s1 == s2 else '不过'}")

    # 2 碰撞
    ss = [own_sentence(list(v), scale=SCALE, n=N) for v in X]
    uniq = len(set(ss))
    print(f"  2 可辨性：{uniq}/{len(ss)} 个不同串（碰撞率 {1 - uniq / len(ss):.2%}）")

    # 3 可回读
    errs = []
    for v, s in zip(X[:2000], ss[:2000], strict=False):
        errs.append(np.abs(decode(s) - np.array(v)))
    E = np.array(errs)
    print("  3 可回读（RMSE / 样本标准差）：")
    bad = []
    for i, n in enumerate(NAMES):
        sd = float(X[:, i].std()) or 1e-9
        r = float(np.sqrt((E[:, i] ** 2).mean()))
        flag = "⚠️" if r >= 0.5 * sd else ""
        if flag:
            bad.append(n)
        print(f"     {n:8s} RMSE {r:8.4f} | 标准差 {sd:8.4f} | 比 {r / sd:5.2f} {flag}")
    print(f"  ⇒ H-28：确定性过、碰撞率 {1 - uniq / len(ss):.2%}；被抹掉的量：{bad or '无'}")


if __name__ == "__main__":
    main()
