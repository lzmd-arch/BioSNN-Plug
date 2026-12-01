"""沉默守卫的守卫：**提前中止要让"一个纪元内就归零"的塌陷可救**。

背景（台账 v127）：`sq = −0.2` 这类改写能把膜电位在一个纪元内推到 ±50 钳位。
纪元末才判低发放已经太晚 —— 撤回时状态钉在钳位、再也回不来。
`run_spont(silence_guard=...)` 在**步进过程中**每 `guard_every` 步算一次窗口发放，
低于 `guard_below` 就提前中止这一纪元。

**默认必须逐位不变**：不传 `silence_guard` 时，这些检查和一次 `float(z.sum())` 都不执行。
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

from scripts.m6_pools import build_pools, run_spont  # noqa: E402

SEED = 7
T_SPONT = 128
REC = 8


def _run(**kw):
    net = build_pools(SEED, "cpu", 4)
    return run_spont(
        SEED,
        0.5,
        0,
        0.7,
        0.02,
        "cpu",
        4,
        "all",
        0.0,
        0.0,
        -1.0,
        t_hist=0,
        t_spont=T_SPONT,
        record_len=REC,
        net=net,
        **kw,
    )


def test_guard_aborts_when_rate_below_floor() -> None:
    """地板设成一个不可能达到的值 ⇒ 第一个窗口就中止。"""
    sg: dict = {}
    out = _run(silence_guard=sg, guard_every=8, guard_below=10.0)
    assert sg.get("aborted") is True
    assert 0 <= int(sg["at_step"]) < T_SPONT
    assert float(sg["rate"]) < 10.0
    # **中止也不许把返回值弄坏**：snaps 按零发放补齐（她确实是静着的）
    assert out[1].shape[1:] == (1024, REC)
    assert float(out[1].sum()) == 0.0


def test_guard_does_not_abort_above_floor() -> None:
    sg: dict = {}
    _run(silence_guard=sg, guard_every=8, guard_below=0.0)
    assert not sg.get("aborted")


def test_no_guard_is_bit_identical() -> None:
    """不传 `silence_guard` 与传一个 0 地板的守卫，结果必须逐位相同。"""
    a = _run()
    b = _run(silence_guard={}, guard_every=8, guard_below=0.0)
    for x, y in zip(a, b, strict=True):
        assert torch.equal(x, y), "守卫开关动了数值"
