"""早读旁路（KRL-1）的守卫：**它必须什么都不改，只是多收一份快照**。"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

from scripts.hist_families import make_family_hist  # noqa: E402
from scripts.m6_pools import build_pools, run_spont  # noqa: E402


def _run(early: bool):
    dev = "cpu"
    net = build_pools(7, dev, 1, 0.0)
    hist = make_family_hist(0, 11, 32, 4, dev, conc=1.0)
    out = [] if early else None
    rates, snaps, early_mean = run_spont(
        7,
        0.5,
        0,
        1.0,
        0.02,
        dev,
        1,
        t_hist=32,
        t_spont=16,
        record_len=8,
        hist_in=hist,
        net=net,
        early_out=out,
        early_len=4,
    )
    return rates, snaps, early_mean, out


def test_early_out_does_not_change_the_run():
    r0, s0, e0, _ = _run(False)
    r1, s1, e1, out = _run(True)
    assert torch.equal(r0, r1), "rates 必须逐位相同"
    assert torch.equal(s0, s1), "snaps 必须逐位相同"
    assert torch.equal(e0, e1), "early 均值必须逐位相同"
    assert out is not None and len(out) == 4
    assert tuple(out[0].shape) == tuple(s0[:, :, 0].shape)
    # 早读收的是**前** 4 步，与末段 4 步不同（否则旁路接错了窗口）
    assert not torch.equal(out[0], s0[:, :, 0])


def test_early_out_is_off_by_default():
    _, _, _, out = _run(False)
    assert out is None


def _run_modes(k: int):
    dev = "cpu"
    net = build_pools(7, dev, 1, 0.0)
    hist = make_family_hist(0, 11, 32, 4, dev, conc=1.0)
    rates, snaps, _e = run_spont(
        7,
        0.5,
        0,
        1.0,
        0.02,
        dev,
        1,
        t_hist=32,
        t_spont=8,
        record_len=4,
        hist_in=hist,
        net=net,
        field_modes=k,
    )
    return rates, snaps


def test_field_modes_one_is_the_old_path():
    """k=1 必须与不传参数逐位相同：多模场是**新增**的，不许改旧路径。"""
    r0, s0 = _run_modes(1)
    dev = "cpu"
    net = build_pools(7, dev, 1, 0.0)
    hist = make_family_hist(0, 11, 32, 4, dev, conc=1.0)
    rates, snaps, _e = run_spont(
        7,
        0.5,
        0,
        1.0,
        0.02,
        dev,
        1,
        t_hist=32,
        t_spont=8,
        record_len=4,
        hist_in=hist,
        net=net,
    )
    assert torch.equal(r0, rates)
    assert torch.equal(s0, snaps)


def test_field_modes_two_actually_changes_the_run():
    """k=2 必须真的改变轨迹（否则旋钮没接线，I-4 的负结果是假的）。"""
    r1, _ = _run_modes(1)
    r2, _ = _run_modes(2)
    assert not torch.equal(r1, r2)


def _run_gain(gain_start=None, want_out=True):
    dev = "cpu"
    net = build_pools(7, dev, 1, 0.0)
    hist = make_family_hist(0, 11, 32, 4, dev, conc=1.0)
    box = [] if want_out else None
    rates, snaps, _e = run_spont(
        7,
        0.5,
        0,
        1.0,
        0.02,
        dev,
        1,
        t_hist=32,
        t_spont=16,
        record_len=4,
        hist_in=hist,
        net=net,
        eta_gain=1.0,
        gain_start=gain_start,
        gain_out=box,
    )
    return rates, snaps, box


def test_gain_state_is_round_trippable():
    """逆元装置的状态：能取出、能原样接回，且接回后逐位相同。"""
    _r0, _s0, box = _run_gain()
    assert box and box[0].shape == (1024,)
    g = box[0]
    assert float(g.mean()) > 1.05, "自适应打开后增益必须离开 1"
    r1, s1, _ = _run_gain(gain_start=g)
    r2, s2, _ = _run_gain(gain_start=g.clone())
    assert torch.equal(r1, r2) and torch.equal(s1, s2), "同一个增益状态必须可复现"


def test_gain_default_means_ones():
    """`gain_start=None` 必须等价于显式传全 1（旧行为逐位不变）。

    注意：不能断言"末态恒为 1"——历史期的增益自适应（`eta_hist=2.0`）本来就会改它，
    那是 M6 的旧行为，不是新加的。
    """
    r0, s0, _ = _run_gain(gain_start=None)
    r1, s1, _ = _run_gain(gain_start=torch.ones(1024))
    assert torch.equal(r0, r1)
    assert torch.equal(s0, s1)


def test_boost_resolution_order():
    """第四件的「可恢复」：命令行 > 接回的档案 > 1.0（0.0 是「没给」的哨兵）。"""
    from scripts.life_run import _resolve_boost

    assert _resolve_boost(4.0, {"g_field_boost": 2.0}) == 4.0
    assert _resolve_boost(0.0, {"g_field_boost": 2.0}) == 2.0
    assert _resolve_boost(0.0, {}) == 1.0
    assert _resolve_boost(0.0, None) == 1.0
    assert _resolve_boost(0.0, {"g_field_boost": "坏值"}) == 1.0
