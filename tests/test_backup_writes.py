"""`write_with_backup()` 的调用点必须与它的签名一致。

**为什么要有这条**：2026-12-02 把六个持久写入点收敛到 `backup_io.write_with_backup()`
时，有两处是从 `path.write_text(..., encoding="utf-8", newline="\\n")` 机械改过来的，
`encoding=` / `newline=` 被留在了调用里 ⇒ `TypeError`。

后果**不是红**，而是**静默少写**：

- 终档那一步抛异常（被上层 `except` 吞掉）⇒ **她的终局档案没写出去**；
- LS 判定那一步同样 ⇒ `arc["ls"]` 从来没进过档案。

`ruff` 看不出来（语法合法），类型检查也没接。所以用这条**结构性守卫**钉住：
扫 `scripts/` 里所有 `write_with_backup(` 的调用，括号配平后不许出现
`encoding=` / `newline=`。
"""

from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
BAD = re.compile(r"\b(?:encoding|newline)\s*=")


def _call_text(text: str, start: int) -> str:
    """从 `write_with_backup(` 的位置开始，按括号配平取完整调用。"""
    i = text.index("(", start)
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "(":
            depth += 1
        elif text[j] == ")":
            depth -= 1
            if depth == 0:
                return text[i : j + 1]
    return text[i:]


def test_no_extra_keywords_in_write_with_backup_calls() -> None:
    bad = []
    for p in sorted((ROOT / "scripts").glob("*.py")):
        if p.name == "backup_io.py":  # 定义处：`newline` 是它自己的形参
            continue
        text = p.read_text(encoding="utf-8")
        for m in re.finditer(r"write_with_backup\s*\(", text):
            call = _call_text(text, m.start())
            if BAD.search(call.replace('newline="\\n"', "")):
                line = text[: m.start()].count("\n") + 1
                bad.append(f"{p.name}:{line}: {call[:80]}")
    assert not bad, "write_with_backup 的调用带了它不接受的参数：\n" + "\n".join(bad)


def test_helper_signature_is_what_the_docs_say() -> None:
    """形参就这两个：`(path, text, *, newline)`。改了这里就要改所有调用点。"""
    import inspect

    from scripts.backup_io import write_with_backup

    params = list(inspect.signature(write_with_backup).parameters)
    assert params == ["path", "text", "newline"]
