"""支撑集结构的守卫：**参与比看不见离散与拓扑**。"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

from scripts.support_structure import cluster_count, structure  # noqa: E402


def test_two_antipodal_points_are_d1_but_two_clusters():
    """**最关键的守卫**：`D = 1` 可以是 qubit，不是"一个点"。"""
    z = torch.tensor([[1.0], [-1.0]])
    st = structure(z, eps=0.5)
    assert abs(st["D"] - 1.0) < 1e-6, f"D 应当是 1，实得 {st['D']}"
    assert st["n_cluster"] == 2, "两个反演点必须被算成 2 个簇"


def test_triangle_vertices_are_three_clusters_not_two_dim():
    z = torch.tensor([[1.0, 0.0], [-0.5, 0.866], [-0.5, -0.866]])
    st = structure(z, eps=0.5)
    assert st["D"] < 3.0, f"二阶矩只有 2，实得 {st['D']}"
    assert st["n_cluster"] == 3


def test_circle_has_one_cluster_and_a_loop():
    th = torch.linspace(0, 2 * 3.1415926, 24, dtype=torch.float64)[:-1]
    z = torch.stack([torch.cos(th), torch.sin(th)], 1).float()
    st = structure(z, eps=0.4)
    assert st["n_cluster"] == 1
    assert st["b1"] >= 1, "圆周应当至少有一个回路"


def test_gaussian_blob_is_one_cluster():
    torch.manual_seed(0)
    z = torch.randn(32, 3)
    st = structure(z, eps=0.8)
    assert st["n_cluster"] == 1


def test_cluster_count_scales_with_eps():
    z = torch.tensor([[0.0], [0.1], [10.0]])
    assert cluster_count(z, eps=0.05) == 3
    assert cluster_count(z, eps=1.0) == 2
    assert cluster_count(z, eps=100.0) == 1
