"""周期性重播种的守卫：**把她从周期轨道上推开，但别把她推走样**。

背景（台账 v132）：实测她会锁进一个**精确周期**——85 个纪元里纪元末状态一位不差。
真活着的系统不会一位不差地重复。`reseed_orthogonal()` 就是把这个流域推开：
方向与当前状态**正交**、幅度按当前标准差定标（10%），公式在两处共用。

这个函数**必须在没有周期性的时候也不动数值** —— 所以它只在
`--period-break > 0` 且真的检测到重复时才会被调用；这里直接测它本身的性质。
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

from scripts.life_run import reseed_orthogonal  # noqa: E402


def _state(n: int = 64, seed: int = 3) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(2, n, generator=g)


def test_shape_and_change() -> None:
    v = _state()
    out = reseed_orthogonal(v, 11)
    assert out.shape == v.shape
    assert not torch.equal(out, v), "重播种必须真的改动状态"


def test_direction_is_orthogonal() -> None:
    """叠上去的分量必须与 `v` 正交——否则只是"把整体放大"，推不出秩 1 流域。"""
    v = _state()
    out = reseed_orthogonal(v, 11)
    delta = out - v
    assert (
        abs(float((delta * v).sum()))
        < 1e-3 * float(v.pow(2).sum()) ** 0.5 * float(delta.pow(2).sum()) ** 0.5 + 1e-6
    )


def test_magnitude_is_scale_free() -> None:
    """幅度按 `v` 自身的标准差定标：把小状态放大 100 倍，推的距离也放大 100 倍。"""
    v = _state()
    a = reseed_orthogonal(v, 11, frac=0.1) - v
    b = reseed_orthogonal(v * 100.0, 11, frac=0.1) - v * 100.0
    ratio = float(b.norm() / a.norm())
    assert 80.0 < ratio < 120.0, f"幅度没有跟着尺度走：{ratio:.1f}"


def test_deterministic() -> None:
    """同种子必须给同一个方向（否则不可复现，长跑没法对拍）。"""
    v = _state()
    assert torch.equal(reseed_orthogonal(v, 11), reseed_orthogonal(v, 11))
    assert not torch.equal(reseed_orthogonal(v, 11), reseed_orthogonal(v, 12))
