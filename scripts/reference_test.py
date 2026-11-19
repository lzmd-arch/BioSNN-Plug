"""指称测试：**她说的东西，指不指得到她自己身上**。

用户 2026-11-19 复核：「做成活读数前，必须先做指称测试：
每个 token 能否绑定审计事件？否则"可分辨"可能只是分类器在分辨噪声。」

## 测什么

在对话纪元上，用她的**四池响应指纹**预测她**下一纪元的状态**（发放是否在带内 / D 是否高于中位）。
留一验证 + **打乱标签的零假设**（200 次）。

- 显著高于零假设 ⇒ 她的响应**携带她自己的状态**（有指称）；
- 与零假设无差别 ⇒ 她的"话"不指任何东西——**伪丰富之外的第二种伪**。
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import statistics
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]


def _acc(feats: list[list[float]], labels: list[int]) -> float:
    n = len(feats)
    ok = 0
    for i in range(n):
        cent = {}
        for b in (0, 1):
            pts = [feats[j] for j in range(n) if j != i and labels[j] == b]
            if not pts:
                return float("nan")
            cent[b] = [sum(p[k] for p in pts) / len(pts) for k in range(len(pts[0]))]
        d = {b: sum((feats[i][k] - cent[b][k]) ** 2 for k in range(len(cent[b]))) for b in (0, 1)}
        ok += int(d[0] < d[1]) == int(labels[i] == 0)
    return ok / n


def main() -> int:
    import argparse
    import random

    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--target", choices=("firing", "D"), default="firing")
    a = ap.parse_args()
    d = json.loads(_pathlib.Path(a.result).read_text(encoding="utf-8"))
    log = d.get("log") or []
    rows = []
    for i, r in enumerate(log[:-1]):
        if r.get("dialog_bit") is None or not r.get("dialog_resp"):
            continue
        nxt = log[i + 1]
        rows.append((list(r["dialog_resp"]), float(nxt.get(a.target) or 0.0)))
    if len(rows) < 16:
        print(f"{a.result}: 样本不足（{len(rows)}）")
        return 1
    vals = [v for _, v in rows]
    med = statistics.median(vals)
    feats = [f for f, _ in rows]
    labels = [0 if v <= med else 1 for _, v in rows]
    real = _acc(feats, labels)
    rng = random.Random(0)
    nulls = []
    for _ in range(200):
        sh = labels[:]
        rng.shuffle(sh)
        nulls.append(_acc(feats, sh))
    mu = sum(nulls) / len(nulls)
    sd = (sum((x - mu) ** 2 for x in nulls) / len(nulls)) ** 0.5
    z = (real - mu) / sd if sd > 0 else 0.0
    print(
        f"{_pathlib.Path(a.result).parent.name}（目标 {a.target}）：n={len(rows)}  "
        f"准确率 {real:.3f}  零假设 {mu:.3f}±{sd:.3f}  z={z:+.1f}  "
        f"{'**有指称**' if z > 2 else '**指称不成立**'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
