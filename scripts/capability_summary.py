"""读出的汇总表：把 `sweep_results/inverse/logs/*.log` 里所有可解析的结果并成一张表。

用途（仪器债 #15）：同一组臂在**四类读出**上的结果散在多个日志里，
判读时要靠人眼跨文件对照——这个脚本把它们按「臂 → 读出」聚起来。

用法：python capability_summary.py [日志目录]
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(r"D:\Projects\BioSNN-Plug")
PAT = re.compile(
    r"(?P<name>[^:\n]+):\s*(?P<read>时序|模拟态|相位|抽头 \d+)?\+?复值?\s*n=(?P<n>\d+).*?"
    r"centroid (?P<c>[0-9.]+)\s*\|\s*ridge (?P<r>[0-9.]+)\s*\|\s*krr (?P<k>[0-9.]+)"
)


def main() -> int:
    logdir = (
        pathlib.Path(sys.argv[1])
        if len(sys.argv) > 1
        else ROOT / "sweep_results" / "inverse" / "logs"
    )
    rows = []
    for f in sorted(logdir.glob("**/*.log")):
        for ln in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = PAT.search(ln)
            if not m:
                continue
            name = m.group("name").strip().split(":")[0][:28]
            read = (m.group("read") or "抽头 ?").strip()
            rows.append(
                (
                    name,
                    read,
                    int(m.group("n")),
                    float(m.group("c")),
                    float(m.group("r")),
                    float(m.group("k")),
                )
            )
    if not rows:
        print("没有可解析的结果")
        return 1
    print(f"{'臂':28s} {'读出':10s} {'n':>4s} {'centroid':>9s} {'ridge':>7s} {'krr':>7s}")
    for name, read, n, c, r, k in rows:
        print(f"{name:28s} {read:10s} {n:4d} {c:9.3f} {r:7.3f} {k:7.3f}")
    # 同一臂出现在几类读出上
    by = {}
    for name, read, *_ in rows:
        by.setdefault(name, set()).add(read)
    print("\n同一臂覆盖的读出种类（≥3 才算跨读出）：")
    for name, reads in sorted(by.items()):
        flag = "✓" if len(reads) >= 3 else ""
        print(f"  {name:28s} {len(reads)} 类 {sorted(reads)} {flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
