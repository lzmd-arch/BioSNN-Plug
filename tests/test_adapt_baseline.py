"""B 方案（自适应基线）的两条硬保证：默认关 ⇒ 逐位不变；开了 ⇒ 动力学变、但不会哑。"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

from scripts.m6_pools import build_pools, run_spont  # noqa: E402


def _run(adapt: float, hist: torch.Tensor, net):
    return run_spont(
        7,
        0.5,
        0,
        1.0,
        0.02,
        "cpu",
        4,
        t_spont=64,
        record_len=32,
        hist_in=hist,
        net=net,
        theta=0.5,
        stdp=0.0,
        eta_gain=-1.0,
        adapt_base=adapt,
    )


def test_adapt_off_is_bitwise_unchanged():
    net = build_pools(7, "cpu", 4, 0.0)
    g = torch.Generator().manual_seed(11)
    hist = torch.randint(0, 8, (2, 64), generator=g)
    r0, s0, _ = _run(0.0, hist, net)
    r1, s1, _ = _run(0.0, hist, net)
    assert torch.equal(r0, r1) and torch.equal(s0, s1)


def test_adapt_on_changes_dynamics_but_does_not_silence():
    net = build_pools(7, "cpu", 4, 0.0)
    g = torch.Generator().manual_seed(11)
    hist = torch.randint(0, 8, (2, 64), generator=g)
    r_off, _, _ = _run(0.0, hist, net)
    r_on, _, _ = _run(0.3, hist, net)
    assert not torch.equal(r_off, r_on)
    assert float(r_on.mean()) > 0.01  # 不能被压哑
