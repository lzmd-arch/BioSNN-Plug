"""通用配对实验跑手：**同种子、多档、可断点续**

前面几轮每次开实验都要临时写一个跑手，每次都出同类问题（重复进程写同一个目录、
输出缓冲看不到进度、崩了不知道是哪一档）。这一个固定下来。

```
python scripts/exp_runner.py --name al1 \
    --arms "OFF=;ON=--attend 1" --seeds 401-412 --epochs 60
```

- 每档一个目录：`sweep_results/<name>/<arm>/<seed>/`；
- **已存在 `result.json` 的自动跳过**（断点续）；
- 每档一个 `run.log`，进程退出码写进 `index.json`。
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib as _pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = _pathlib.Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}


def parse_seeds(text: str) -> list[int]:
    if "-" in text:
        a, b = text.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in text.split(",") if x.strip()]


def parse_arms(text: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        name, _, flags = chunk.partition("=")
        out[name.strip()] = flags.split()
    return out


def one(job: tuple[str, int, list[str]], out: _pathlib.Path, epochs: int, every: int):
    arm, sd, flags = job
    d = out / arm / str(sd)
    d.mkdir(parents=True, exist_ok=True)
    if (d / "result.json").exists():
        return {"arm": arm, "seed": sd, "exit": 0, "skipped": True, "seconds": 0.0}
    t0 = time.time()
    args = [
        sys.executable,
        "-X",
        "utf8",
        str(ROOT / "scripts" / "life_run.py"),
        "--epochs",
        str(epochs),
        "--every",
        str(every),
        "--net-seed",
        str(sd),
        "--out",
        str(d),
        "--archive-out",
        str(d / "arc.json"),
        *flags,
    ]
    with (d / "run.log").open("w", encoding="utf-8", newline="\n") as fh:
        p = subprocess.run(args, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=ENV)
    secs = time.time() - t0
    print(f"  {arm}/{sd} exit={p.returncode} {secs:.0f}s", flush=True)
    return {"arm": arm, "seed": sd, "exit": p.returncode, "skipped": False, "seconds": secs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--arms", required=True, help='形如 "OFF=;ON=--attend 1"')
    ap.add_argument("--seeds", default="401-412")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--parallel", type=int, default=3)
    args = ap.parse_args()

    out = ROOT / "sweep_results" / args.name
    arms = parse_arms(args.arms)
    seeds = parse_seeds(args.seeds)
    jobs = [(a, s, f) for a, f in arms.items() for s in seeds]
    print(f"{args.name}: {len(arms)} 档 × {len(seeds)} 种子 = {len(jobs)} 个", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        rows = list(ex.map(lambda j: one(j, out, args.epochs, args.every), jobs))
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.json").write_text(
        json.dumps(
            {"arms": list(arms), "seeds": seeds, "rows": rows, "elapsed_s": time.time() - t0},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
        newline="\n",
    )
    bad = [r for r in rows if r["exit"] != 0]
    print(f"完成 {(time.time() - t0) / 60:.1f} min，失败 {len(bad)}")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
