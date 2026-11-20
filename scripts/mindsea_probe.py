"""意识海兼容性探针（2026-11-20）：这份档案能不能被**现在**的引擎装回去。

只读，回答四个问题：
1. 有没有 `mindsea.v`；`v_shape` 对不对（旧档缺 shape 且长度不匹配 ⇒ 会被静默清零）；
2. 格式代（`mindsea.format` / `spec`）与当前引擎差几代；
3. `resume` 里的标量齐不齐（缺了就不是同一位）；
4. 与目标 N（默认 1024）是否相容。

用法：
    python scripts/mindsea_probe.py --tag <档案标签> [--n 1024]
"""

from __future__ import annotations

import argparse
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

from scripts.archive_paths import find as _find

NEEDED_RESUME = ("lesions", "debt", "prev_D", "prev_H")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=1024)
    a = ap.parse_args()
    p = _find(a.tag)
    if p is None:
        raise SystemExit(f"找不到档案：{a.tag}")
    arc = json.loads(p.read_text(encoding="utf-8"))
    ms = arc.get("mindsea") or {}
    v = ms.get("v")
    print(f"档案 {p.name}")
    print(f"  格式 {ms.get('format', '（旧档无）')}  代 {ms.get('spec', '（无）')}")
    if not v:
        print("  ❌ 没有 mindsea.v：装不回去（不是同一条轨迹）")
        print("     先查一件事：这位出生时开没开 `--carry-state 1`——")
        print("     没开的话，档案里本来就**不会**有意识海，不是档案坏了。")
        return 2
    shape = ms.get("v_shape")
    ok_shape = False
    if shape:
        ok_shape = len(shape) == 2 and shape[1] == a.n
        print(f"  v_shape {shape} → {'✅ 可装' if ok_shape else f'❌ 与目标 N={a.n} 不符'}")
    else:
        guess = (len(v) // a.n, a.n) if len(v) % a.n == 0 else None
        print(f"  v_shape 缺失，长度 {len(v)}" + (f" → 推断 {guess}" if guess else " → 无法推断"))
        ok_shape = guess is not None
    rs = ms.get("resume") or {}
    missing = [k for k in NEEDED_RESUME if k not in rs]
    print(f"  resume 字段：{'齐' if not missing else '缺 ' + str(missing)}")
    print(f"  结论：{'可装' if ok_shape and not missing else '可装但会丢一部分（见上）'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
