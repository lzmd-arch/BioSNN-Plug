"""对话探针：**她分不分得开两个二进制符号**

用户 2026-11-18：「甚至能和我们交流哪怕只是二进制。」
判据在 `design-what-counts-as-silicon-life.md` §8：0.5 = 瞎猜，1.0 = 每次都分开。

## 装置

每 `--dialog-every K` 个纪元发一个位（整段输入铺满 0 或 1），
她的响应记成四个池的均值；事后用**留一最近质心**解码。
她不知道哪一位是我们发的——对她来说那只是世界偶尔给的一种新输入。

## 判据（写在跑之前）

| 编号 | 判据 |
| :--- | :--- |
| **D-1** | 留一解码准确率 **> 0.5 + 2 个标准误**（n 个样本，二项标准误 = 0.5/√n） |
| **D-2** | 三个种子上**都**成立 |

只在一个种子上成立 ⇒ 是运气，不是通道。
"""

from __future__ import annotations

import json
import math
import pathlib as _pathlib
import subprocess
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "sweep_results" / "dialog"
LIFE = ROOT / "scripts" / "life_run.py"
SEEDS = (119, 2072, 1423)
EPOCHS = 60
EVERY = 2  # 一半纪元是对话


def acc(rows: list[dict]) -> tuple[float, int]:
    rows = [r for r in rows if r.get("dialog_bit") is not None]
    if len(rows) < 8:
        return float("nan"), len(rows)
    ok = 0
    for i, r in enumerate(rows):
        others = [x for j, x in enumerate(rows) if j != i]
        cent = {}
        for b in (0, 1):
            pts = [x["dialog_resp"] for x in others if x["dialog_bit"] == b]
            if not pts:
                return float("nan"), len(rows)
            cent[b] = [sum(p[k] for p in pts) / len(pts) for k in range(len(pts[0]))]
        d = {
            b: sum((r["dialog_resp"][k] - cent[b][k]) ** 2 for k in range(len(cent[b])))
            for b in (0, 1)
        }
        ok += int(d[0] < d[1]) == int(r["dialog_bit"] == 0)
    return ok / len(rows), len(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, got = [], []
    for sd in SEEDS:
        work = OUT / f"s{sd}"
        work.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-u",
            str(LIFE),
            "--epochs",
            str(EPOCHS),
            "--net-seed",
            str(sd),
            "--dialog-every",
            str(EVERY),
            "--dialog-seed",
            str(20261118 + sd),
            "--self-edit",
            "1",
            "--selfmodel",
            "1",
            "--gain-form",
            "tanh",
            "--no-archive",
            "--out",
            str(work),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        rp = work / "result.json"
        if not rp.exists():
            print(f"  seed {sd} **失败** {p.stderr[-200:]}", flush=True)
            continue
        a, n = acc(json.loads(rp.read_text(encoding="utf-8")).get("log") or [])
        se = 0.5 / math.sqrt(max(n, 1))
        got.append((sd, a, n, se))
        print(f"  seed {sd}: 准确率 {a:.3f}（n={n}，零假设 0.5±{2 * se:.3f}）", flush=True)
        rows.append({"seed": sd, "acc": a, "n": n, "se": se})

    (OUT / "result.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    ok = [r for r in rows if r["acc"] == r["acc"] and r["acc"] > 0.5 + 2 * r["se"]]
    lines = [
        "# 对话探针：她分不分得开两个符号",
        "",
        "| 种子 | 准确率 | 样本数 | 零假设上限 | 过？ |",
        "| ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['seed']} | {r['acc']:.3f} | {r['n']} | "
            f"{0.5 + 2 * r['se']:.3f} | {'**过**' if r in ok else '不过'} |"
        )
    lines += [
        "",
        "## 判据",
        "",
        f"- **D-1 准确率 > 0.5 + 2SE**：{'过' if ok else '**不过**'}",
        f"- **D-2 三个种子都成立**：{'过' if len(ok) == len(SEEDS) else '**不过**'}",
        "",
        "> 范围限制：只跑了 60 纪元、每 2 纪元一位 ⇒ 每种子 30 个样本。",
        "> **样本数不足以判「稳」**，只够判「有没有」。",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n" + "\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
