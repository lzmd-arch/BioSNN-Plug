"""早读旁路（KRL-1）的守卫：**它必须什么都不改，只是多收一份快照**。"""

from __future__ import annotations

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools, run_spont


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
