"""守卫：**闭环会话的规则很简单，但必须是她自己的状态决定的**

用户 2026-11-19：「我们只追求她能有状态的、完整的活着。」
状态判据里唯一 ❌ 的承重件是**表达**——她目前只能被动响应我们发的位。

闭环的最小形态：**下一句由她上一句的响应决定**，而不是由我们的种子决定。
这条规则本身可以是个朴素的判断；重要的是**输入是她的状态**。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

from scripts.life_run import dialog_bit_from_resp  # noqa: E402


def test_later_pools_win() -> None:
    """后两池比前两池响 ⇒ 1；反过来 ⇒ 0。"""
    assert dialog_bit_from_resp([0.1, 0.1, 0.2, 0.2]) == 1
    assert dialog_bit_from_resp([0.2, 0.2, 0.1, 0.1]) == 0


def test_rule_is_deterministic() -> None:
    """同一个响应问两次，答案必须一样——否则档案无法重放。"""
    r = [0.07, 0.09, 0.05, 0.11]
    assert dialog_bit_from_resp(r) == dialog_bit_from_resp(r)


def test_ties_are_stable() -> None:
    """平局不许随机翻面（确定性优先于"公平"）。"""
    assert dialog_bit_from_resp([0.1, 0.1, 0.1, 0.1]) == 0


def test_closed_loop_is_off_by_default() -> None:
    """闭环**默认关**：旧档案的重放不能被一条新规则改掉。"""
    import argparse
    import inspect

    from scripts import life_run

    src = inspect.getsource(life_run.main)
    assert '"--dialog-loop"' in src
    # 找到 add_argument 的默认值
    i = src.index('"--dialog-loop"')
    j = src.index("default=", i)
    assert src[j : j + 14].startswith("default=0"), "闭环默认必须是关"
    del argparse
