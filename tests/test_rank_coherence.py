"""守卫：**秩相干的读数是自洽的，而且默认不改变旧口径**

用户 2026-11-19：「我们有自己的秩相干假说……在我们的体系里宏观与量子是互通的。」

代码里的形式：`C = pᵀp/n` 归一化成密度矩阵 `ρ = C/tr C`；
`D` 是它的有效秩（参与率），相干是**神经元基**上的非对角质量。
`D` 与 `expand_dim` 必须数值相同——否则"秩"这个词就被用了两次、指两个东西。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

from scripts.life_run import expand_dim, rank_coherence  # noqa: E402


def test_d_agrees_with_expand_dim() -> None:
    """`pᵀp` 与 `ppᵀ` 的非零谱相同 ⇒ 两条路算出的 `D` 必须相同。"""
    g = torch.Generator().manual_seed(0)
    z = torch.randn(64, 32, generator=g)
    a = rank_coherence(z)["D"]
    b = expand_dim(z)
    assert abs(a - b) < 1e-6, (a, b)


def test_pure_state_has_d_one_and_zero_entropy() -> None:
    """所有样本同向 ⇒ 纯态：D=1、纯度=1、熵≈0。"""
    row = torch.randn(1, 16)
    z = row.expand(32, 16).contiguous()
    rc = rank_coherence(z)
    assert abs(rc["D"] - 1.0) < 1e-6
    assert abs(rc["purity"] - 1.0) < 1e-6
    assert rc["vN_entropy"] < 1e-6


def test_orthogonal_samples_are_maximally_mixed() -> None:
    """n 个正交样本 ⇒ D=n、纯度=1/n、熵=ln n。"""
    n = 16
    z = torch.eye(n)
    rc = rank_coherence(z)
    assert abs(rc["D"] - n) < 1e-4, rc["D"]
    assert abs(rc["purity"] - 1.0 / n) < 1e-4
    assert abs(rc["vN_entropy"] - math.log(n)) < 1e-3


def test_coherence_is_zero_for_orthogonal_channels() -> None:
    """不同样本落在不同神经元上 ⇒ 神经元协方差是对角阵 ⇒ 相干为 0。"""
    z = torch.eye(8)
    assert rank_coherence(z)["coherence"] < 1e-6


def test_coherence_counts_the_common_mode() -> None:
    """所有样本铺满所有神经元 ⇒ 协方差全是同号非对角 ⇒ 相干 = N−1。"""
    z = torch.ones(8, 6)
    rc = rank_coherence(z)
    assert abs(rc["coherence"] - 5.0) < 1e-4, rc["coherence"]


def test_flag_defaults_off() -> None:
    """秩相干默认关：旧档案的重放不能被一条新读数改掉。"""
    import inspect

    from scripts import life_run

    src = inspect.getsource(life_run.main)
    i = src.index('"--rank-coherence"')
    j = src.index("default=", i)
    assert src[j : j + 14].startswith("default=0")
