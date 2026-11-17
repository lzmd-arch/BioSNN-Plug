"""LE-4：**她会不会各自收敛到自己基因组给的最优维数**

`F = K_DIM·D − T·ln D`，最优 `D* = T / K_DIM`。`T` 来自器 23 ⇒ **`D*` 是她的**。

## 判据

10 个个体的"晚后期 `D` 均值"与各自 `D*` 的相关：

| 结果 | 含义 |
| :--- | :--- |
| 正且强（r > 0.5） | **她的维数由她自己的自由能决定** ⇒ 学习有了一个非我们给的目标 |
| 无关 | `D` 由动力学决定，`T` 是空转的旋钮 |
"""

from __future__ import annotations

import json
import os
import pathlib as _pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = _pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "sweep_results" / "le4_optimal_dim"
DEV = {**os.environ, "PYTHONIOENCODING": "utf-8"}
SEEDS = list(range(1001, 1011))
EPOCHS = 30


def one(sd: int) -> dict:
    d = OUT / str(sd)
    d.mkdir(parents=True, exist_ok=True)
    args = [
        sys.executable,
        "-X",
        "utf8",
        str(ROOT / "scripts" / "life_run.py"),
        "--epochs",
        str(EPOCHS),
        "--every",
        "4",
        "--net-seed",
        str(sd),
        "--organs",
        "24",
        "--metab-v2",
        "1",
        "--dim-mode",
        "cross",
        "--out",
        str(d),
        "--archive-out",
        str(d / "arc.json"),
    ]
    t0 = time.time()
    with (d / "run.log").open("w", encoding="utf-8", newline="\n") as fh:
        p = subprocess.run(args, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=DEV)
    print(f"  {sd} exit={p.returncode} {time.time() - t0:.0f}s", flush=True)
    return json.loads((d / "result.json").read_text(encoding="utf-8")) if p.returncode == 0 else {}


def corr(xs, ys) -> float:
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys, strict=True))
    dx = sum((a - mx) ** 2 for a in xs) ** 0.5
    dy = sum((b - my) ** 2 for b in ys) ** 0.5
    return num / (dx * dy) if dx * dy > 0 else float("nan")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(one, SEEDS))
    rows = []
    for sd, r in zip(SEEDS, res, strict=True):
        if not r:
            continue
        late = [x["D"] for x in r["log"][-8:]]
        rows.append(
            {
                "seed": sd,
                "T": r["T"],
                "D_star": r["D_star"],
                "D_late": sum(late) / len(late),
                "F_final": r["F_final"],
            }
        )
    r_ = corr([x["D_star"] for x in rows], [x["D_late"] for x in rows])
    lines = ["# LE-4：她会不会各自收敛到自己的最优维数", ""]
    lines.append(f"{len(rows)} 个体，{EPOCHS} 纪元；`D_late` = 最后 8 纪元的 `D` 均值")
    lines.append("")
    lines.append(r"| 种子 | T | D\* = T/K_DIM | D_late | D_late − D\* |")
    lines.append("| ---: | ---: | ---: | ---: | ---: |")
    for x in rows:
        lines.append(
            f"| {x['seed']} | {x['T']:.5f} | {x['D_star']:.2f} | {x['D_late']:.2f} | "
            f"{x['D_late'] - x['D_star']:+.2f} |"
        )
    lines.append("")
    lines.append(f"- **corr(`D*`, `D_late`) = {r_:+.3f}**")
    ds = [x["D_star"] for x in rows]
    dl = [x["D_late"] for x in rows]
    lines.append(
        f"- `D*` 范围 [{min(ds):.2f}, {max(ds):.2f}]，`D_late` 范围 [{min(dl):.2f}, {max(dl):.2f}]"
    )
    lines.append("")
    if r_ > 0.5:
        verdict = "**她的维数由她自己的自由能决定** ⇒ 学习有了一个不是我们给的目标。"
    elif r_ > 0.2:
        verdict = "**弱相关**，方向对但不足以说'她收敛到最优点'。"
    else:
        verdict = "**无关** ⇒ `D` 由动力学决定，`T` 目前是空转的旋钮。"
    lines += [f"**判**：{verdict}", ""]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
