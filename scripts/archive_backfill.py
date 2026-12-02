"""档案馆回填：**把磁盘上已有、账本里缺的个体补登记**。

背景（2026-12-02）：账本 `LEDGER.json` 原来只在**跑完那一刻**写（`contribution.write`），
于是被 `timeout`/崩溃打断的个体根本没进档案——实测 `SiG` 一格里磁盘上 272 位、
账本只有 161 条，**漏了 111 位**。

`life_run` 现在**出生就登记**一条 `pending` 占位（`contribution.register_pending`），
但**历史缺口**要单独补。这个脚本只做一件事：把 `arc/` 里出现、而账本里没有的
`individual` 补成 `pending: true` 的行。

三条纪律：

1. **默认 dry-run**，加 `--apply` 才写；写之前把原账本备份成 `LEDGER.json.bak-<时间>`；
2. **只追加，不修改、不删除**已有行——已登记的那条是完整的，占位行比它少得多；
3. **只登记能在磁盘上找到证据的**：`arc/` 或 `birth/` 里有文件才算，不凭文件名猜。

用法：

    python scripts/archive_backfill.py                 # 看一眼缺口（默认 SiG 那一格）
    python scripts/archive_backfill.py --dir <格> --apply
"""

from __future__ import annotations

import argparse
import json
import pathlib as _pathlib
import sys
import time

# 直接 `python scripts/x.py` 跑时，`sys.path[0]` 是 `scripts/` 而不是仓库根。
ROOT = _pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import contribution as _contrib  # noqa: E402


def _ids_on_disk(gen_dir: _pathlib.Path) -> set[str]:
    """`arc/` 与 `birth/` 里出现过的 `individual`（能读到就按内容，读不到就按文件名）。"""
    out: set[str] = set()
    for sub in ("arc", "birth"):
        d = gen_dir / sub
        if not d.is_dir():
            continue
        for p in d.glob("*.json"):
            try:
                got = json.loads(p.read_text(encoding="utf-8")).get("individual")
            except Exception:
                got = None
            out.add(str(got) if got else p.name.split("-")[0])
    return {x for x in out if x}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dir",
        default=str(_pathlib.Path.home() / "Desktop" / "千岁档案馆" / "SiG"),
        help="要回填的那一格（默认桌面档案馆的 SiG）",
    )
    ap.add_argument("--apply", action="store_true", help="真的写（默认只看一眼）")
    a = ap.parse_args()

    gen = _pathlib.Path(a.dir)
    if not gen.is_dir():
        print(f"没有这一格：{gen}")
        return 1
    disk = _ids_on_disk(gen)
    rows = _contrib.load(gen)
    known = {str(r.get("individual")) for r in rows}
    missing = sorted(disk - known)

    print(f"{gen}")
    print(f"  账本 {len(known)} 条，磁盘 {len(disk)} 位，缺 {len(missing)} 位")
    for m in missing[:10]:
        print(f"    + {m[:16]}")
    if len(missing) > 10:
        print(f"    …… 另有 {len(missing) - 10} 位")

    if not missing:
        return 0
    if not a.apply:
        print("\n（dry-run：加 --apply 才写）")
        return 0

    led = gen / "LEDGER.json"
    if led.exists():
        bak = led.with_name(f"LEDGER.json.bak-{time.strftime('%Y%m%d-%H%M%S')}")
        bak.write_bytes(led.read_bytes())
        print(f"  原账本已备份：{bak.name}")

    rows.extend({"individual": m, "pending": True} for m in missing)
    rows.sort(key=lambda r: str(r.get("individual")))
    _contrib.save(gen, rows)
    print(f"  已补 {len(missing)} 行（pending=true，不参与纪录比较）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
