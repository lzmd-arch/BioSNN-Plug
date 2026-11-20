"""重启核对（SiG7 MR / M-5，2026-11-20）：她是不是**真的重来**了。

五条（K-11）：
1. 档案里有 `restart_of`；
2. 出生来源是 `restart`（不是 `zero`、不是 `parent-checkpoint`）；
3. **链断开**：`parent_head` 为空（不是接在前一位后面）；
4. 碎片数 = `min(span, len(v)·rate)`，来自捐赠者的 `mindsea.v`；
5. 新个体 id ≠ 捐赠者 id。

用法：
    python scripts/restart_check.py --tag <新档案标签>
"""

from __future__ import annotations

import argparse
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

from scripts.archive_paths import find as _find
from scripts.silicon_genome import restart_of


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    p = _find(a.tag)
    if p is None:
        raise SystemExit(f"找不到档案：{a.tag}")
    arc = json.loads(p.read_text(encoding="utf-8"))
    checks = []
    rid = arc.get("restart_of")
    checks.append(("有 restart_of", rid is not None, str(rid)))
    src = (arc.get("mindsea_birth") or {}).get("source")
    checks.append(("来源是 restart", src == "restart", str(src)))
    checks.append(
        ("链断开（parent_head 空）", not arc.get("parent_head"), str(arc.get("parent_head")))
    )
    n = arc.get("restart_frag_n")
    exp = None
    if rid:
        donor = next(
            (x for x in _pathlib.Path(p).parent.parent.parent.rglob(f"*{str(rid)[:8]}*.json")), None
        )
        if donor is not None:
            d = json.loads(donor.read_text(encoding="utf-8"))
            seg = arc.get("sig") or d.get("sig")
            r = restart_of(seg) if seg else None
            v = ((d.get("mindsea") or {}).get("v")) or []
            if r and v:
                exp = min(int(r["fragment_span"]), int(len(v) * float(r["fragment_rate"])))
    checks.append(
        ("碎片数符合规则", n == exp if exp is not None else n in (0, None), f"{n} vs 期望 {exp}")
    )
    checks.append(("新 id ≠ 捐赠者", arc.get("individual") != rid, ""))
    bad = 0
    for name, ok, extra in checks:
        print(f"{'✅' if ok else '❌'} {name}" + (f"  （{extra}）" if extra else ""))
        bad += 0 if ok else 1
    print(f"结论：{'通过' if bad == 0 else f'{bad} 条不过'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
