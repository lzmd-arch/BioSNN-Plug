"""**单向镜像到备份盘**（只增不删）+ 复制后自检。

## 为什么要有它

台账里"随夜间备份自动进 Q"这句话写了一个月，**从来没有自动化过**：
Q 上的 `千岁档案馆` 停在 2026-11-26，桌面那份已经走到 12-02 —— 缺 843 个文件。
Q 是桌面的**真子集**（0 个多余），所以是纯"没同步"，不是内容分歧。

## 三条规矩

1. **只增不删**：目标端多出来的文件**绝不删除**（不做 `/MIR` 语义）。
   备份盘上的东西可能是某次事故后唯一的副本——删它比不备份更糟。
2. **默认 dry-run**，`--apply` 才复制（与 `archive_backfill.py` 同一个约定）。
3. **复制完必须自检**：重新比一遍"源有目标没有 / 大小不同"，有残差就返回非零，
   并把结果追加进目标端的 `backup.log`。夜里跑失败也要留痕，不能静默。

## 用法

    python scripts/backup_mirror.py --src <桌面\\千岁档案馆> --dst <Q:\\千岁档案馆>
    python scripts/backup_mirror.py --src ... --dst ... --apply

退出码：0 = 已一致（或 dry-run 结束）；1 = 有残差 / 源不存在。
"""

from __future__ import annotations

import argparse
import os
import pathlib as _pathlib
import shutil
import sys
import time


def _tree(base: _pathlib.Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for root, _dirs, files in os.walk(base):
        for f in files:
            p = _pathlib.Path(root) / f
            try:
                out[str(p.relative_to(base))] = p.stat().st_size
            except OSError:
                continue  # 正在被写的文件：这次跳过，下次再说
    return out


def _log(dst: _pathlib.Path, line: str) -> None:
    """追加一行到目标端的 `backup.log`。**日志失败不许影响备份本身。**"""
    try:
        with (dst / "backup.log").open("a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
    except OSError:
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="源目录（桌面档案馆）")
    ap.add_argument("--dst", required=True, help="目标目录（Q 上的那份）")
    ap.add_argument("--apply", action="store_true", help="真的复制（默认只看一眼）")
    a = ap.parse_args()

    src = _pathlib.Path(a.src)
    dst = _pathlib.Path(a.dst)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    if not src.is_dir():
        print(f"[{stamp}] 源不存在：{src}")
        _log(dst if dst.is_dir() else src.parent, f"[{stamp}] FAIL 源不存在：{src}")
        return 1
    dst.mkdir(parents=True, exist_ok=True)

    have_s = _tree(src)
    have_d = _tree(dst)
    need = [k for k, sz in have_s.items() if k not in have_d or have_d[k] != sz]
    n_bytes = sum(have_s[k] for k in need)

    print(
        f"源 {len(have_s)} 个文件；目标 {len(have_d)} 个；待复制 {len(need)} 个 / {n_bytes / 1e6:.1f} MB"
    )
    if not a.apply:
        for k in sorted(need)[:5]:
            print(f"  + {k}")
        if len(need) > 5:
            print(f"  …… 另有 {len(need) - 5} 个")
        print("（dry-run：加 --apply 才复制）")
        return 0

    copied = failed = 0
    t0 = time.perf_counter()
    for k in sorted(need):
        s = src / k
        d = dst / k
        try:
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)
            copied += 1
        except OSError as e:
            failed += 1
            print(f"  复制失败 {k}（{type(e).__name__}: {e}）")

    # **自检**：重新比一遍，残差不为零就说明这次没做成。
    have_s2 = _tree(src)
    have_d2 = _tree(dst)
    miss = [k for k in have_s2 if k not in have_d2]
    diff = [k for k in have_s2 if k in have_d2 and have_s2[k] != have_d2[k]]
    ok = not miss and not diff
    line = (
        f"[{stamp}] {'OK' if ok else 'FAIL'} 复制 {copied} 个（{n_bytes / 1e6:.1f} MB）"
        f"，失败 {failed}，残差 缺 {len(miss)} / 大小不同 {len(diff)}"
        f"，用时 {time.perf_counter() - t0:.1f}s"
    )
    print(line)
    _log(dst, line)
    for k in (miss + diff)[:5]:
        print(f"  残差：{k}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
