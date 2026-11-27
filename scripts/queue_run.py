"""Q 系列长跑执行器（2026-11-24）：把**不需要再改代码**的条目串起来跑。

每个 job：固定 base argv（FULL16 的出生参数）+ 覆盖项；跑完把
`result.json` 里的关键读数压成一行追加到 `sweep_results/queue/<job>.json`。

现在能自动跑的是：
- Q10-#15：秩/稳态与持续性的关系（`--homeostat 0|1`，60 纪元）；
- Q4-retro：秩相干读数（`--rank-coherence 1`）的轨迹，作为"提前量"素材。

Q2/Q3（逐池仪器、裂脑全量）、Q5/Q6（PPC、涡旋）、Q12（Rust 内核）需要改代码，不在这里。
"""

from __future__ import annotations

import json
import os
import pathlib
import statistics as st
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
BIRTH = ROOT / "sweep_results/full/FULL16/BIRTH-RECORD.json"
OUT = ROOT / "sweep_results/queue"
OUT.mkdir(parents=True, exist_ok=True)


def base_argv(drop):
    argv = list(json.loads(BIRTH.read_text(encoding="utf-8"))["argv"])[1:]
    out, i = [], 0
    while i < len(argv):
        if argv[i] in drop:
            i += 2
            continue
        out.append(argv[i])
        i += 1
    return out


def run(tag, extra, epochs=60, seed=None, timeout=2400):
    out = OUT / tag
    argv = base_argv({"--out", "--tag", "--latest", "--llm", "--epochs", "--sleep-authority"})
    cmd = [
        sys.executable,
        "-u",
        str(ROOT / "scripts/life_run.py"),
        *argv,
        "--latest",
        "0",
        "--llm",
        "0",
        "--sleep-authority",
        "0",
        "--epochs",
        str(epochs),
        "--out",
        str(out),
        "--tag",
        tag,
        *extra,
    ]
    env = dict(os.environ, QS_ARCHIVE_DIR=r"D:/Projects/_scratch/life_archive")
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"tag": tag, "error": "timeout"}
    rp = out / "result.json"
    if not rp.exists():
        return {"tag": tag, "error": f"rc={p.returncode}", "stderr": (p.stderr or "")[-200:]}
    log = json.loads(rp.read_text(encoding="utf-8"))["log"]
    aw = [r for r in log if not r.get("sleep")]

    def med(k):
        return (
            round(st.median([r[k] for r in aw if isinstance(r.get(k), (int, float))]), 4)
            if aw
            else None
        )

    rec = {
        "tag": tag,
        "epochs": len(log),
        "wall_s": round(time.time() - t0, 1),
        "D": med("D"),
        "fire": med("firing"),
        "spec": med("spec_ent"),
        "top": med("top_share"),
        "purity": med("rho_purity"),
        "S": med("S"),
        "C": med("C"),
        "death": next((r["epoch"] for r in aw if r["firing"] <= 0), None),
    }
    return rec


JOBS = [
    ("Q10_ho0", ["--homeostat", "0"], 60),
    ("Q10_ho1", ["--homeostat", "1.0"], 60),
    ("Q4_rank", ["--rank-coherence", "1"], 60),
]


def main():
    res = []
    for tag, extra, ep in JOBS:
        print(f"[queue] {tag} …", flush=True)
        r = run(tag, extra, ep)
        res.append(r)
        (OUT / f"{tag}.json").write_text(
            json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print("[queue]", r, flush=True)
    (OUT / "summary.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("[queue] done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
