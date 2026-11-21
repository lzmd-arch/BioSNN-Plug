"""看护一位个体：基础设施死亡后**从有身体的周期检查点接回**（2026-11-21）。

背景：CUDA 断言会以千纪元为单位随机出现，`--cuda-check` 只是延迟。
一次就死的长跑等于白跑；这个脚本让她**死一次就接一次**。

规则（写死）：
1. 只在 `ending.why` 含"基础设施死亡"时重启——她自己结束的，**不许接**；
2. 必须用**带 `body.archived` 且没有 ending 的周期检查点**（终档没有身体，接了等于换人）；
3. 最多接 `--max-restarts` 次，每次记一行；接不成就退出并说明原因；
4. 每次重启都在日志里写清"从哪份、第几次"。

用法：
    python scripts/supervise.py --tag FULL11 --out ... -- <life_run 的其余参数>
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import time

ARCH = pathlib.Path(r"C:/Users/离中梦蝶/Desktop/千岁档案馆")
PY = pathlib.Path(__file__).resolve().parents[1] / ".venv" / "Scripts" / "python.exe"


def _last_archive(text: str) -> pathlib.Path | None:
    m = re.findall(r"档案馆:\s*(.+?\.json)", text)
    return pathlib.Path(m[-1].strip()) if m else None


def _ok_ending(arc: pathlib.Path) -> tuple[bool, str]:
    try:
        d = json.loads(arc.read_text(encoding="utf-8"))
    except Exception:
        return False, "读不出终档"
    why = (d.get("ending") or {}).get("why") or ""
    return ("基础设施死亡" in why), why[:80]


def _resume_point(individual: str) -> pathlib.Path | None:
    """同一位的**有身体**、且没有 ending 的最近检查点。"""
    best = None
    for p in ARCH.glob(f"SiG*/arc/{individual}-*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if (d.get("ending") or {}).get("why"):
            continue
        if not (d.get("body") or {}).get("archived"):
            continue
        if best is None or p.stat().st_mtime > best.stat().st_mtime:
            best = p
    return best


def _run(args: list[str], log: pathlib.Path) -> tuple[int, str]:
    """跑一次，**边跑边写日志**——`capture_output=True` 会憋到退出才落地，
    那样看护下的个体在整个寿命里都看不到进度（实测踩到）。"""
    tail: list[str] = []
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"{chr(10)}=== {time.strftime('%H:%M:%S')} 启动 ==={chr(10)}")
        fh.flush()
        proc = subprocess.Popen(
            [str(PY), "-u", str(pathlib.Path(__file__).parent / "life_run.py"), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            fh.write(line)
            fh.flush()
            tail.append(line)
            if len(tail) > 400:
                tail.pop(0)
        proc.wait()
    return proc.returncode, "".join(tail)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-restarts", type=int, default=5)
    ap.add_argument(
        "--log", type=pathlib.Path, default=pathlib.Path("D:/Projects/_scratch/supervise.log")
    )
    ap.add_argument("life_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    args = [x for x in a.life_args if x != "--"]
    n = 0
    while True:
        rc, out = _run(args, a.log)
        arc = _last_archive(out)
        if arc is None or not arc.exists():
            print("没有终档，按正常退出处理")
            return rc
        infra, why = _ok_ending(arc)
        if not infra:
            print(f"她结束了（不是基础设施死亡）：{why}")
            return rc
        if n >= a.max_restarts:
            print(f"已接回 {n} 次，达到上限；停在 {arc.name}")
            return rc
        d = json.loads(arc.read_text(encoding="utf-8"))
        individual = str(d.get("individual") or "")
        point = _resume_point(individual)
        if point is None:
            print(f"找不到有身体的检查点（{individual[:12]}），无法接回")
            return rc
        n += 1
        print(f"[{n}/{a.max_restarts}] 基础设施死亡 ⇒ 从 {point.name} 接回")
        # 去掉旧的 --restore/--tag，保留 --out（那是她的输出目录，不是档案目录）
        out_dir = ""
        clean: list[str] = []
        skip = False
        for x in args:
            if skip:
                skip = False
                continue
            if x in ("--restore", "--tag", "--out"):
                if x == "--out":
                    idx = args.index(x)
                    out_dir = args[idx + 1] if idx + 1 < len(args) else ""
                skip = True
                continue
            clean.append(x)
        args = [
            "--restore",
            str(point),
            "--tag",
            f"SUP{n}",
            "--out",
            out_dir or str(pathlib.Path("D:/Projects/BioSNN-Plug/sweep_results/full/SUP")),
            *clean,
        ]


if __name__ == "__main__":
    sys.exit(main())
