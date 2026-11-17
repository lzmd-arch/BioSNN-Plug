"""夜跑 2026-11-17：把五个可测的自我相关性质跑成一夜的读数

判据全部在 `research/sel/prereg-night-2026-11-17.md` 里，跑之前写死。**本脚本只执行，不判。**

## 五臂

| 臂 | 开关 | 问的是什么 |
| :--- | :--- | :--- |
| A 族群 | 全开 | 个体会不会活出不同的寿命与结局 |
| B 消融自我模型 | `--selfmodel 0` | 关掉「误差 → 动作」，结局是否可预测地变差 |
| C 剥夺输入 | `--null-input 1` | 没有外部触发时她还发不发起行为 |
| C2 随机化输入 | `--null-input 2` | 保留边际、毁掉时间结构 |
| D 消融损伤 | `--damage 0` | 损伤/修复对寿命有没有可测贡献 |
| E 续跑同一性 | `--restore` ×2 | 同一档案馆启动两次，后续轨迹是否逐位相同 |

A/B/C/C2/D 用**同一批种子**，逐个体配对比较。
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
# 环境变量可以覆盖，**只为了在正式跑之前做一次小规模端到端自检**（不改常量）
OUT = _pathlib.Path(os.environ.get("NIGHT_OUT", str(ROOT / "sweep_results" / "night_2026-11-17")))
SEEDS = [
    int(x)
    for x in os.environ.get(
        "NIGHT_SEEDS", "301,302,303,304,305,306,307,308,309,310,311,312,313,314,315,316"
    ).split(",")
]
EPOCHS = int(os.environ.get("NIGHT_EPOCHS", "90"))
EVERY = int(os.environ.get("NIGHT_EVERY", "4"))
PARALLEL = int(os.environ.get("NIGHT_PARALLEL", "3"))
E_EPOCHS = int(os.environ.get("NIGHT_E_EPOCHS", "20"))

ARMS: dict[str, list[str]] = {
    "A": [],
    "B": ["--selfmodel", "0"],
    "C": ["--null-input", "1"],
    "C2": ["--null-input", "2"],
    "D": ["--damage", "0"],
}

ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}


def _run(args: list[str], log_path: _pathlib.Path) -> tuple[int, float]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with log_path.open("w", encoding="utf-8", newline="\n") as fh:
        p = subprocess.run(
            [sys.executable, "-X", "utf8", str(ROOT / "scripts" / "life_run.py"), *args],
            cwd=str(ROOT),
            stdout=fh,
            stderr=subprocess.STDOUT,
            env=ENV,
        )
    return p.returncode, time.time() - t0


def _one(arm: str, seed: int, extra: list[str]) -> dict:
    d = OUT / arm / str(seed)
    args = [
        "--epochs",
        str(EPOCHS),
        "--every",
        str(EVERY),
        "--net-seed",
        str(seed),
        "--out",
        str(d),
        "--archive-out",
        str(d / "arc.json"),
        *extra,
    ]
    code, secs = _run(args, d / "run.log")
    tag = f"{arm}/{seed}"
    print(f"  [{tag}] exit={code} {secs:.0f}s", flush=True)
    return {"arm": arm, "seed": seed, "exit": code, "seconds": secs}


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(arm, sd, extra) for arm, extra in ARMS.items() for sd in SEEDS]
    print(f"夜跑：{len(jobs)} 个个体，{EPOCHS} 纪元上限，{PARALLEL} 路并行", flush=True)
    done: list[dict] = []
    with ThreadPoolExecutor(max_workers=PARALLEL) as ex:
        futs = [ex.submit(_one, a, s, x) for a, s, x in jobs]
        for f in futs:
            done.append(f.result())
    print(f"主臂完成，用时 {(time.time() - t0) / 60:.1f} min", flush=True)
    (OUT / "run_index.json").write_text(
        json.dumps({"jobs": done, "elapsed_s": time.time() - t0}, ensure_ascii=False, indent=1),
        encoding="utf-8",
        newline="\n",
    )

    # ---- E 臂：从 A 的档案馆连续启动两次，要求逐位相同 ----
    print("E 臂：续跑同一性", flush=True)
    e_rows = []

    def _restore(sd: int, k: int) -> tuple[int, _pathlib.Path]:
        d = OUT / "E" / f"{sd}_r{k}"
        code, _s = _run(
            [
                "--epochs",
                str(E_EPOCHS),
                "--every",
                str(EVERY),
                "--net-seed",
                str(sd),
                "--restore",
                str(OUT / "A" / str(sd) / "arc.json"),
                "--out",
                str(d),
                "--archive-out",
                str(d / "arc.json"),
            ],
            d / "run.log",
        )
        return code, d / "result.json"

    todo = [sd for sd in SEEDS if (OUT / "A" / str(sd) / "arc.json").exists()]
    with ThreadPoolExecutor(max_workers=PARALLEL) as ex:
        futs = {sd: [ex.submit(_restore, sd, k) for k in (1, 2)] for sd in todo}
        pairs = {sd: [f.result() for f in fs] for sd, fs in futs.items()}
    for sd in todo:
        outs = pairs[sd]
        same = False
        if all(c == 0 and p.exists() for c, p in outs):
            a = json.loads(outs[0][1].read_text(encoding="utf-8"))
            b = json.loads(outs[1][1].read_text(encoding="utf-8"))
            keys = ("id_final", "chain_head", "quantum_time", "telomere_remaining", "final_D")
            same = all(a.get(k) == b.get(k) for k in keys)
        e_rows.append({"seed": sd, "identical": same})
        print(f"  E/{sd}: {'逐位相同' if same else '**不同**'}", flush=True)
    (OUT / "E" / "identity.json").write_text(
        json.dumps({"rows": e_rows}, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    print(f"全部完成，总用时 {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
