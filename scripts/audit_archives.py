"""档案代审计：每份档案**自己说是哪一代**，和它**躺在哪个目录**对不对得上（2026-11-20）。

用户指出：档案库里只有 SiG1/2/3/7，缺 4/5/6。
历史原因（不掩盖）：
- SiG4/SiG5 用旧命名目录 `g4/`、`g5/`；
- SiG6 当年的 `arch_gen` 恒为 `SiG3` ⇒ **SiG6 个体全躺在 SiG3 里**；
- 从 2026-11-20 起按基因组里实际存在的层归档。

本工具只读：把"段落格式代"与"目录名"对照，列出错位。
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

from scripts.archive_paths import archives
from scripts.silicon_genome import spec_of_segment


def main() -> int:
    rows = []
    for p in archives():
        try:
            a = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        seg = a.get("sig")
        spec = spec_of_segment(seg) if seg else "?"
        d = p.parent.parent.name
        rows.append(
            (
                spec,
                d,
                p.name,
                a.get("mindsea", {}).get("spec") if isinstance(a.get("mindsea"), dict) else None,
            )
        )
    from collections import Counter

    print(f"档案 {len(rows)} 份；目录 × 段落格式代：")
    for (spec, d), n in sorted(Counter((r[0], r[1]) for r in rows).items()):
        print(f"  {d:<6} → 段落 {spec:<5} {n:>4}")
    # 历史归档**不搬**：搬动会让出生记录与世系链里的路径对不上。这里只报告。
    bad = [r for r in rows if r[0] != r[1] and r[1] in ("SiG3", "SiG6", "SiG7")]
    print(f"目录与段落代不一致（SiG3/6/7 内，历史归档，不搬）：{len(bad)} 份")
    for r in bad[:8]:
        print("  ", r[1], r[2], "段落", r[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
