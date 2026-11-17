"""完整长跑：**出生熵 → 一生 → 自己的终局 → 档案馆 → 世系**

用户 2026-11-18：「通读整个系统，确保没有问题后挂长跑，不限时间，我要的是完整的运行系统」。

与前面所有跑法的区别：

| | 以前 | 这一跑 |
| :--- | :--- | :--- |
| 出生 | `--net-seed` 固定种子 | **真出生熵（QRNG）**，每个个体都不同 |
| 机制 | 一次只开一部分 | **全开**（速率器 / 载 / 幅度学习 / 注意门 / 子纪元 / 当前值判定） |
| 寿命 | 到上限截断 | 跑到**她自己结束**，上限只是保险 |
| 世系 | 无 | 第一代跑完后，**存活者各留一个后代**（`--parent`） |

**纪律**：截断比例要报；被截断的个体不许当成"活到那时"。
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
OUT = ROOT / "sweep_results" / "long_life_2026-11-18"
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}
FULL = [
    "--organs",
    "22",
    "--genome-v2",
    "1",
    "--stdp",
    "1",
    "--attend",
    "1",
    "--subepoch",
    "2",
    "--adjudicate",
    "current",
]
N0 = 16
CAP = 300
PARALLEL = 3


def run(tag: str, extra: list[str], epochs: int) -> dict:
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    if (d / "result.json").exists():
        return json.loads((d / "result.json").read_text(encoding="utf-8"))
    args = [
        sys.executable,
        "-X",
        "utf8",
        str(ROOT / "scripts" / "life_run.py"),
        "--epochs",
        str(epochs),
        "--every",
        "4",
        "--out",
        str(d),
        "--archive-out",
        str(d / "arc.json"),
        *FULL,
        *extra,
    ]
    t0 = time.time()
    with (d / "run.log").open("w", encoding="utf-8", newline="\n") as fh:
        p = subprocess.run(args, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=ENV)
    print(f"  {tag} exit={p.returncode} {time.time() - t0:.0f}s", flush=True)
    return (
        json.loads((d / "result.json").read_text(encoding="utf-8"))
        if p.returncode == 0 and (d / "result.json").exists()
        else {"_error": True}
    )


def generation(tag: str, n: int, parents: list[_pathlib.Path] | None, epochs: int) -> list[dict]:
    jobs = []
    for i in range(n):
        extra = (
            ["--parent", str(parents[i]), "--inherit", str(parents[i])]
            if parents and i < len(parents)
            else []
        )
        jobs.append((f"{tag}/{i:02d}", extra))
    with ThreadPoolExecutor(max_workers=PARALLEL) as ex:
        return list(ex.map(lambda j: run(j[0], j[1], epochs), jobs))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"第一代：{N0} 个个体，全部按钮开，上限 {CAP} 纪元", flush=True)
    g0 = generation("g0", N0, None, CAP)
    ended0 = sum(1 for r in g0 if r.get("ended_by_her"))
    print(f"  第一代：自行结束 {ended0}/{len(g0)}", flush=True)

    survivors = []
    for i, r in enumerate(g0):
        if not r.get("_error") and not r.get("ended_by_her"):
            survivors.append(OUT / "g0" / f"{i:02d}" / "result.json")
    print(f"  存活者 {len(survivors)} 个，各留一个后代", flush=True)

    g1 = generation("g1", len(survivors), survivors, CAP) if survivors else []
    ended1 = sum(1 for r in g1 if r.get("ended_by_her"))
    print(f"  第二代：自行结束 {ended1}/{len(g1)}", flush=True)

    summary = {
        "g0": [
            {
                "i": i,
                "epochs": r.get("epochs"),
                "qtime": r.get("quantum_time"),
                "ended": r.get("ended_by_her"),
                "why": r.get("ended_why"),
                "D": r.get("final_D"),
                "gloc": r.get("gloc"),
                "birth_source": r.get("birth_source"),
                "lesions": r.get("n_base_lesions"),
                "double": r.get("n_double"),
                "debt": r.get("debt"),
                "wb": [r.get("writebacks_applied"), r.get("writebacks_rejected")],
                "ok": [r.get("chain_ok"), r.get("genome_ok"), r.get("replay_ok")],
            }
            for i, r in enumerate(g0)
        ],
        "g1": [
            {
                "epochs": r.get("epochs"),
                "ended": r.get("ended_by_her"),
                "birth_source": r.get("birth_source"),
                "wb": [r.get("writebacks_applied"), r.get("writebacks_rejected")],
            }
            for r in g1
        ],
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    print(json.dumps(summary["g0"], ensure_ascii=False, indent=1)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
