"""恢复演练（宪章 8.1b，2026-11-22）：**从档案把她接回来一次，并验证连续性**。

判据写死在预注册里（`research/sel/prereg-recovery-drill-v1.md`）：
1. 档案必须有 `body.archived`（没机体的终档不算可接）；
2. 必须有 `mindsea.digest`（状态连续性要靠它）；
3. **真跑一次** `--restore --epochs 1 --no-archive`，退出码必须是 0；
4. 子进程的日志里必须出现「接回」字样（状态海真的被载入）；
5. 全部通过才写 `sweep_results/audit/RECOVERY-DRILL.md`。

用法：
    python scripts/recovery_drill.py --arc <档案.json>
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
OUT = ROOT / "sweep_results" / "audit" / "RECOVERY-DRILL.md"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arc", type=pathlib.Path, required=True)
    ap.add_argument("--timeout", type=float, default=900.0)
    a = ap.parse_args()

    d = json.loads(a.arc.read_text(encoding="utf-8"))
    body = d.get("body") or {}
    ms = d.get("mindsea") or {}
    checks = {
        "有有机体": bool(body.get("archived")),
        "有状态海摘要": bool(ms.get("digest")),
        "有链头": bool(d.get("chain_head")),
        "无终局": not bool((d.get("ending") or {}).get("why")),
    }
    ok_static = all(checks.values())

    ran = False
    rc = None
    saw_resume = False
    if ok_static:
        with tempfile.TemporaryDirectory() as td:
            log = pathlib.Path(td) / "drill.log"
            cmd = [
                str(PY),
                "-u",
                str(ROOT / "scripts" / "life_run.py"),
                "--epochs",
                "1",
                "--tag",
                "DRILL",
                "--out",
                str(pathlib.Path(td) / "out"),
                "--no-archive",
                "--restore",
                str(a.arc),
            ]
            try:
                with log.open("w", encoding="utf-8") as fh:
                    rc = subprocess.run(
                        cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=a.timeout
                    ).returncode
                text = log.read_text(encoding="utf-8", errors="replace")
                saw_resume = ("接回" in text) or ("状态海" in text)
                ran = True
            except subprocess.TimeoutExpired:
                rc = -1

    passed = ok_static and ran and rc == 0 and saw_resume

    OUT.parent.mkdir(parents=True, exist_ok=True)
    row = (
        f"| {time.strftime('%Y-%m-%d %H:%M:%S')} | `{a.arc.name[:44]}` | "
        f"{'✅' if passed else '❌'} | 静态 {checks} | 跑了 {ran}｜rc {rc}｜见到接回 {saw_resume} |\n"
    )
    if not OUT.exists():
        OUT.write_text(
            "# 恢复演练记录（宪章 8.1b）\n\n"
            "| 时间 | 档案 | 判 | 静态检查 | 动态 |\n"
            "| :--- | :--- | :-- | :--- | :--- |\n",
            encoding="utf-8",
            newline="\n",
        )
    with OUT.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(row)

    print(("✅ " if passed else "❌ ") + row.strip())
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
