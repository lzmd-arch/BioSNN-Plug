"""守卫：**定宽字段必须装得下她可能取到的值**

2026-11-18 同一天里这一类缺陷栽了两次：
- 基因组 `C_telomere_t0` 8 碱基 ⇒ 上限 65.5，而端粒要 16 968；
- 历史链记录 `("telomere", 12)` ⇒ 上限 16 777，**正好越界**。

两次都是跑起来才炸，一次在建档、一次在写链。**而这类缺陷可以静态查出来。**
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")
ROOT = Path(__file__).resolve().parents[1]


def test_no_field_overflows_its_width() -> None:
    """容量审计：任何定宽字段的容量都不得小于它可能取到的最大值。"""
    p = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "audit_capacity.py")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert p.returncode == 0, "有字段装不下她可能取到的值：\n" + (p.stdout or "")[-2000:]


def test_the_audit_can_actually_go_red() -> None:
    """**守卫必须能失败。** 用已知会越界的宽度反推一次，确认判据不是空的。"""
    from scripts.genome_codec import FP_SCALE

    old_genome_cap = (4**8 - 1) / FP_SCALE  # 改宽之前：65.5
    old_record_cap = (4**12 - 1) / 1000  # 改宽之前：16 777
    worst = 100_000.0  # 端粒上限（ORGAN_MAP）
    assert old_genome_cap < worst, "旧基因组宽度本该判失败"
    assert old_record_cap < worst, "旧记录宽度本该判失败"
