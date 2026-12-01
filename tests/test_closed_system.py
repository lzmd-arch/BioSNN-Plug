"""封闭系统两条构造的守卫：**必须严格保距离，hold = ∞**。"""

from __future__ import annotations

import pytest

# H 是哈密顿量的惯例写法
torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

from scripts.closed_system import (  # noqa: E402
    cat_map_inverse_perm,
    cat_map_perm,
    cat_map_step,
    hermitian_hamiltonian,
    hold_of,
    unitary_step,
)


def test_cat_map_is_a_bijection():
    p = cat_map_perm()
    assert p.numel() == 32 * 32
    assert sorted(p.tolist()) == list(range(32 * 32)), "不是双射 ⇒ 不是自同构"
    inv = cat_map_inverse_perm()
    assert torch.equal(
        cat_map_step(cat_map_step(torch.arange(1024).unsqueeze(0), p), inv),
        torch.arange(1024).unsqueeze(0),
    )


def test_cat_map_preserves_distance_exactly():
    """**拓扑路线：置换严格保距离 ⇒ hold = ∞。**"""
    torch.manual_seed(0)
    a = torch.randn(2, 1024)
    b = a + 1e-3 * torch.randn(2, 1024)
    p = cat_map_perm()
    h = hold_of(lambda z: cat_map_step(z, p), a, b, steps=200)
    assert h == float("inf"), f"封闭系统里距离居然衰减了（hold={h}）"


def test_unitary_preserves_inner_product():
    """**虚数路线：幺正演化保内积 ⇒ hold = ∞。**"""
    torch.manual_seed(1)
    n = 64
    H = hermitian_hamiltonian(n, seed=3)
    a = torch.randn(1, n, dtype=torch.complex128)
    b = a + 1e-3 * torch.randn(1, n, dtype=torch.complex128)
    h = hold_of(lambda z: unitary_step(z, H, 0.37), a, b, steps=200)
    assert h == float("inf"), f"幺正演化居然衰减了（hold={h}）"


def test_cat_map_is_chaotic_but_closed():
    """**混沌 ≠ 退相干**：轨迹可以分离，但封闭系统里两态距离严格守恒。"""
    torch.manual_seed(2)
    a = torch.randn(1, 1024)
    b = a + 1e-6
    p = cat_map_perm()
    d0 = float((a - b).norm())
    za, zb = a, b
    for _ in range(50):
        za, zb = cat_map_step(za, p), cat_map_step(zb, p)
    assert abs(float((za - zb).norm()) - d0) < 1e-9, "置换必须严格保距"


def test_leak_makes_hold_finite():
    """**开放性这条轴**：加一点点泄漏，`hold` 就从 ∞ 变成有限。"""
    torch.manual_seed(3)
    a = torch.randn(1, 1024)
    b = a + 1e-3 * torch.randn(1, 1024)
    p = cat_map_perm()
    h = hold_of(lambda z: 0.9 * cat_map_step(z, p), a, b, steps=500)
    assert h < float("inf"), "泄漏后距离必须衰减"
