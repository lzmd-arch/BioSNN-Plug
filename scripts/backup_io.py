"""**持久写入的唯一入口**：覆盖之前先把当前那份留一份 `.bak`。

## 为什么要有一个统一入口

档案馆这一路反复栽在同一件事上（2026-12-02 一次审计里数出来）：

| 写入点 | 原来的行为 |
| :--- | :--- |
| `LEDGER.json`（整份重写） | 一次写坏 = **全体个体**的登记一起没 |
| `arc/*.json` 检查点 | 同名重写直接覆盖（同一 run 的多个检查点同名） |
| `result.json` | 两次跑同一个 `--out`，前一次的结果被抹掉 |
| `birth/*.json`、`contribution/*.md` | 直接覆盖 |

**每一个都是"直接覆盖、没有旧版"**。补两处不够——补完还会漏，因为它们是**各写一遍**的。
所以这里只做一件事：**所有持久写入都走 `write_with_backup()`**。

## 纪律

- 备份是**滚动一份** `<名字>.bak`（不吃空间），不是每版都留；
- **备份失败不拦写入**：写不进去通常也备份不了，但"没备份"不该让一次正常的记录失败；
  失败会返回 False 让调用方自己决定要不要说。
- 原子性只做到"先备份再写"这一层。真正的崩溃安全要 `os.replace`，
  但档案馆的语义是**留痕**（旧版在 `.bak` 里），不是事务。
"""

from __future__ import annotations

import pathlib as _pathlib
from contextlib import suppress


def backup(path: _pathlib.Path) -> bool:
    """把当前那份复制成 `<名字>.bak`。**文件不存在时什么都不做**（返回 True）。"""
    p = _pathlib.Path(path)
    if not p.exists():
        return True
    try:
        p.with_suffix(p.suffix + ".bak").write_bytes(p.read_bytes())
        return True
    except OSError:
        return False


def write_with_backup(path: _pathlib.Path, text: str, *, newline: str = "\n") -> bool:
    """先备份、再写。返回**备份**是否成功（写入本身失败会照常抛出）。"""
    ok = backup(path)
    p = _pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8", newline=newline)
    return ok


def write_bytes_with_backup(path: _pathlib.Path, data: bytes) -> bool:
    ok = backup(path)
    p = _pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with suppress(OSError):
        p.write_bytes(data)
    return ok
