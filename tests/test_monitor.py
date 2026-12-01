"""监护仪的守卫：**只读状态、有界、不翻译**。"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

from scripts.monitor import Monitor, participation_ratio  # noqa: E402

torch.manual_seed(0)


def _state(b: int = 8, n: int = 64) -> torch.Tensor:
    return torch.randn(b, n)


def test_observe_returns_only_numbers():
    """**监护仪不给她贴标签。** 返回值只能是数，不能有类别、文本、索引。"""
    st = Monitor().observe(_state())
    assert set(st) == {"D", "C", "n", "scale"}
    for k, v in st.items():
        assert isinstance(v, float), f"{k} 不是纯数量"
    assert "label" not in st and "class" not in st and "text" not in st


def test_bias_is_bounded():
    m = Monitor(gain=1e3, max_bias=0.05)
    b = m.bias(_state())
    assert float(b.abs().max()) <= 0.05 + 1e-6, "监护仪只能轻推，不能接管"


def test_bias_increases_participation_ratio():
    """**方向必须是对的**：推一下，展开维度应当变大（而不是变小）。"""
    psi = _state(8, 64)
    # 造一个几乎一维的系综
    base = torch.randn(1, 64)
    psi = base + 0.01 * torch.randn(8, 64)
    d0 = participation_ratio(psi)
    m = Monitor(gain=1.0, max_bias=1.0)
    d1 = participation_ratio(psi + m.bias(psi))
    assert d1 > d0, f"推完展开维度没变大：{d0:.3f} → {d1:.3f}"


def test_zero_gain_is_a_no_op():
    psi = _state()
    assert torch.allclose(Monitor(gain=0.0).bias(psi), torch.zeros_like(psi))
