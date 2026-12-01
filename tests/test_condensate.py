"""凝聚态读数的守卫：**占据谱与涡旋都能分辨出结构**。"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

from scripts.condensate import occupation, vortex_count, vorticity  # noqa: E402


def test_pure_condensate_has_full_occupation():
    """**所有样本同一个模 ⇒ 凝聚占比 = 1。**"""
    v = torch.randn(1024)
    psi = v.unsqueeze(0).repeat(8, 1) + 1e-9 * torch.randn(8, 1024)
    assert occupation(psi)["condensate"] > 0.99


def test_fragmented_condensate_is_detected():
    """**两个等权模 ⇒ 碎片化 = 2**（这就像一个 qubit 藏在凝聚体里）。"""
    a, b = torch.randn(1024), torch.randn(1024)
    a, b = a / a.norm(), b / b.norm()
    psi = torch.cat([a.unsqueeze(0).repeat(4, 1), b.unsqueeze(0).repeat(4, 1)])
    st = occupation(psi)
    assert 0.4 < st["condensate"] < 0.6
    assert st["fragmentation"] >= 2


def _vortex_field(side: int = 32, cx: float = 16.0, cy: float = 16.0) -> torch.Tensor:
    ys, xs = torch.meshgrid(
        torch.arange(side, dtype=torch.float64),
        torch.arange(side, dtype=torch.float64),
        indexing="ij",
    )
    return ((xs - cx) + 1j * (ys - cy)).to(torch.complex128)


def test_single_vortex_has_winding_one():
    """**真正的拓扑缺陷**：一个涡旋 ⇒ 某格点绕数 = ±1。"""
    f = _vortex_field()
    v = vorticity(f)
    assert int(v.abs().sum()) >= 1, "涡旋场应当有非零绕数"


def test_uniform_field_has_no_vortices():
    f = torch.ones(32, 32, dtype=torch.complex128) * torch.exp(
        torch.tensor(0.3j, dtype=torch.complex128)
    )
    assert vortex_count(f) == 0


def test_plane_wave_has_no_vortices():
    side = 32
    _ys, xs = torch.meshgrid(
        torch.arange(side, dtype=torch.float64),
        torch.arange(side, dtype=torch.float64),
        indexing="ij",
    )
    phi = 2 * math.pi * xs / side
    f = torch.exp(1j * phi)
    assert vortex_count(f) == 0, "平面波没有涡旋"


# --------------------------------------------------------------------------- #
# 环面上的矢量场：两条零成本守卫
# --------------------------------------------------------------------------- #
def _smooth(side: int = 32) -> torch.Tensor:
    """相位缓变的场（少数平面波叠加）——**只有这种场相位才有意义**。"""
    ys, xs = torch.meshgrid(
        torch.arange(side, dtype=torch.float64),
        torch.arange(side, dtype=torch.float64),
        indexing="ij",
    )
    th = 0.7 * torch.sin(2 * math.pi * xs / side) + 0.5 * torch.cos(2 * math.pi * 2 * ys / side)
    return torch.exp(1j * th)


def test_signed_sum_is_zero_for_phase_smooth_fields():
    """离散旋度是梯度 ⇒ 带符号总和恒为 0。

    **只对相位缓变的场成立**——随机噪声场里相位本身无意义，
    `round` 会随意取整（这也是为什么必须有振幅闸）。
    """
    from scripts.condensate import vortex_guards

    g = vortex_guards(_smooth())
    assert g["signed_ok"], f"带符号绕数不为 0（{g['signed_sum']}）⇒ 仪器 bug"


def test_vortex_count_is_even_for_smooth_fields():
    """**报出奇数就是仪器 bug**，不用问物理。"""
    from scripts.condensate import vortex_guards

    for f in (_smooth(), _smooth() * _vortex_field().to(torch.complex128)):
        g = vortex_guards(f)
        assert g["parity_ok"], f"涡旋数为奇数 {g['total']} ⇒ 仪器 bug"
        assert g["signed_ok"]


def test_amplitude_gate_is_off_by_default():
    """**振幅闸默认关闭**——涡旋核正是 |ψ|→0 处，过闸会把涡旋本身删掉。"""
    from scripts.condensate import vortex_count, vortex_guards

    f = _smooth() * _vortex_field().to(torch.complex128)
    assert vortex_count(f) > 0, "真实涡旋必须被数到"
    g = vortex_guards(f)
    assert g["parity_ok"] and g["signed_ok"], f"守卫不过：{g}"
