"""凝聚态读数的守卫：**占据谱与涡旋都能分辨出结构**。"""

from __future__ import annotations

import math

import torch

from scripts.condensate import occupation, vortex_count, vorticity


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
