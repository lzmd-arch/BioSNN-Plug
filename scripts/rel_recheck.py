"""重测 S3：**同一个 `rel(2048)`，换成播种 + K 方向取均值**

背景见 `research/sel/prereg-integration-v2-genome-arm-amend1.md`。

整合 v2 主轮用的是**旧仪器**（单次抽签、不播种）：
同一参数连抽四次给出 0.2886 / 0.2725 / 0.2266 / 0.1529，极差 0.136（相对 58%）。
⇒ 主轮里的 S3 只能当"单次抽签的结果"报，不能当判据。

本脚本把 `result.json` 里**同样那些工作点**用新仪器重测一遍，两张表并列。
**判据结论以本表为准**（amend1 §5 写死）。

用法：
    python scripts/rel_recheck.py            # 全量
    python scripts/rel_recheck.py --arm 基因组
"""

from __future__ import annotations

import argparse
import json
import pathlib as _pathlib
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.integration_sweep import OUT, REL_K, rel_at  # noqa: E402

SRC = OUT / "result.json"
DST = OUT / "result_rel_ensemble.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default=None, help="只重测这一臂（手挑/基因组）")
    ap.add_argument("--limit", type=int, default=0, help="只做前 N 个点（调试用）")
    args = ap.parse_args()

    rows = json.loads(SRC.read_text(encoding="utf-8"))
    if args.arm:
        rows = [r for r in rows if r["arm"] == args.arm]
    if args.limit:
        rows = rows[: args.limit]

    out = []
    print(f"重测 {len(rows)} 个点，K={REL_K} 个播种方向", flush=True)
    for r in rows:
        m, sp = rel_at(r["fr"], r["gl"], r["gf"], r["p_long"])
        old = r["rel"]
        s3_old = 0.05 <= old <= 0.5
        s3_new = 0.05 <= m <= 0.5
        out.append(
            {**r, "rel_old": old, "rel": m, "rel_spread": sp, "S3_old": s3_old, "S3_new": s3_new}
        )
        flag = "" if s3_old == s3_new else "  ⚠ S3 判定翻转"
        print(
            f"  [{r['arm']}] {r['name']:16s} rel 旧 {old:.3f} → 新 {m:.3f} ± {sp / 2:.3f}"
            f"（极差 {sp:.3f}）⇒ S3 {'过' if s3_new else '不过'}{flag}",
            flush=True,
        )

    flipped = [x for x in out if x["S3_old"] != x["S3_new"]]
    lines = ["# S3 重测：`rel(2048)` 换成 K=8 播种方向取均值", ""]
    lines.append(
        "| 臂 | 工作点 | 旧 `rel`（单次抽签） | 新 `rel`（K=8 均值） | 极差 | S3 旧 | S3 新 |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | :--- | :--- |")
    for x in out:
        lines.append(
            f"| {x['arm']} | {x['name']} | {x['rel_old']:.3f} | **{x['rel']:.3f}** | "
            f"{x['rel_spread']:.3f} | {'过' if x['S3_old'] else '不过'} | "
            f"**{'过' if x['S3_new'] else '不过'}** |"
        )
    lines += [
        "",
        "## 判读",
        "",
        f"- **判定翻转的点：{len(flipped)} 个**"
        + ("（" + "、".join(x["name"] for x in flipped) + "）" if flipped else ""),
        f"- 旧仪器的极差（同一参数连抽四次）是 **0.136**；新仪器的极差（K={REL_K}）见表。",
        "",
        "> 旧 `rel` 那个数**逐位不可复现**：它记录的是某个没被记下来的随机方向。",
    ]
    (OUT / "README-rel-ensemble.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )
    DST.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print("\n" + "\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
