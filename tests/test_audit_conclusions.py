"""守卫：**没有一个结论可以静默**

用户 2026-11-19：「确保我们得出过的每一个结论都没有静默。」

这条测试跑 `scripts/audit_conclusions.py`：
每个结论产物必须落在「引用 / 归档线 / 未判读」之一；否则非零退出。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_no_silent_conclusions() -> None:
    p = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "audit_conclusions.py")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert p.returncode == 0, "有结论没归属：\n" + (p.stdout or "")[-2000:]
    assert "可能静默 0" in p.stdout


def test_the_scan_is_not_vacuous() -> None:
    """**0 发现不等于没问题**：必须真的扫到了大量产物。"""
    p = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "audit_conclusions.py")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    head = (p.stdout or "").split("个")[0]
    n = int("".join(ch for ch in head if ch.isdigit()) or 0)
    assert n >= 300, f"只扫到 {n} 个产物——审计可能又空转了"
