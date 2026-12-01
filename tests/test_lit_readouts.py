"""守卫：**文献读数在她的体系里有定义、且能分辨两种极端**

- AGS 的 `q`（复本交叠）/ `m`（与存储模式交叠）；
- `D` 的分半可靠性（有限样本下的不确定度）。

这些是**读数**，不是新机制：它们没有改变她的动力学，只把文献里的语言换成可算的量。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

from scripts.life_run import dim_split, spin_glass_overlap  # noqa: E402


def test_q_is_one_when_the_two_halves_agree() -> None:
    """她停在不动点：时间窗前后两半一致 ⇒ q = 1（自旋玻璃/检索都如此）。"""
    state = torch.tensor([1.0, 0.0, 0.0, 0.0])
    snaps = torch.stack([state, state, state, state], dim=1).unsqueeze(0)  # (1,4,4)
    r = spin_glass_overlap(snaps, state, {}, 0)
    assert abs(r["q_sg"] - 1.0) < 1e-5, r["q_sg"]


def test_q_is_zero_when_the_halves_are_orthogonal() -> None:
    """两半正交 ⇒ q = 0（状态在两个模式之间换）。"""
    a = torch.tensor([1.0, 0.0, 0.0, 0.0])
    b = torch.tensor([0.0, 1.0, 0.0, 0.0])
    snaps = torch.stack([a, a, b, b], dim=1).unsqueeze(0)
    r = spin_glass_overlap(snaps, a, {}, 0)
    assert abs(r["q_sg"]) < 1e-5, r["q_sg"]


def test_m_is_high_when_she_matches_a_stored_pattern() -> None:
    """她的响应与另一个族的原型重合 ⇒ m = 1（检索相）。"""
    state = torch.tensor([1.0, 0.0, 0.0, 0.0])
    snaps = torch.stack([state] * 4, dim=1).unsqueeze(0)
    fam_buf = {1: state.clone()}
    r = spin_glass_overlap(snaps, state, fam_buf, fam=0)
    assert abs(r["m_sg"] - 1.0) < 1e-5, r["m_sg"]


def test_m_is_zero_when_unrelated() -> None:
    """与任何族的原型都不重合 ⇒ m = 0。"""
    state = torch.tensor([1.0, 0.0, 0.0, 0.0])
    snaps = torch.stack([state] * 4, dim=1).unsqueeze(0)
    fam_buf = {1: torch.tensor([0.0, 1.0, 0.0, 0.0])}
    r = spin_glass_overlap(snaps, state, fam_buf, fam=0)
    assert abs(r["m_sg"]) < 1e-5, r["m_sg"]


def test_split_reliability_is_zero_for_identical_halves() -> None:
    """两半一样 ⇒ 不确定度 0。"""
    g = torch.Generator().manual_seed(0)
    half = torch.randn(16, 8, generator=g)
    z = torch.cat([half, half], dim=0)
    assert dim_split(z) < 1e-5


def test_split_reliability_positive_for_different_halves() -> None:
    """两半不同 ⇒ 不确定度为正（这条读数就是用来量它的）。"""
    g = torch.Generator().manual_seed(0)
    z = torch.randn(32, 8, generator=g)
    assert dim_split(z) > 0.0
    assert abs(dim_split(z) - 0.0) > 0.0


def test_readouts_default_off() -> None:
    """默认关：旧档案的重放不受影响。"""
    import inspect

    from scripts import life_run

    src = inspect.getsource(life_run.main)
    i = src.index('"--lit-readouts"')
    j = src.index("default=", i)
    assert src[j : j + 14].startswith("default=0")


def test_self_select_defaults_off() -> None:
    """ "开不开交给她"默认关：不打开时她的行为与旧版逐位相同。"""
    import inspect

    from scripts import life_run

    src = inspect.getsource(life_run.main)
    i = src.index('"--self-select"')
    j = src.index("default=", i)
    assert src[j : j + 14].startswith("default=0")


def test_it_handles_the_real_2d_shapes() -> None:
    """**守卫必须盖住真实形状**：`rates` 是 (B, N)，`fam_buf` 的值也是 (B, N)。

    2026-11-19 第一次跑真实探针就崩在这里——单元测试用的是合成一维输入。
    """
    g = torch.Generator().manual_seed(1)
    snaps = torch.randn(1, 8, 6, generator=g)  # (B=1, N=8, T=6)
    rates = torch.randn(4, 8, generator=g)  # (B=4, N=8)
    fam_buf = {1: torch.randn(4, 8, generator=g)}
    r = spin_glass_overlap(snaps, rates, fam_buf, fam=0)
    assert -1.0 - 1e-6 <= r["q_sg"] <= 1.0 + 1e-6
    assert -1.0 - 1e-6 <= r["m_sg"] <= 1.0 + 1e-6


def test_tool_channel_defaults_off() -> None:
    """工具通道默认关：不打开时她的输入与旧版逐位相同。"""
    import inspect

    from scripts import life_run

    src = inspect.getsource(life_run.main)
    i = src.index('"--tool-rel"')
    j = src.index("default=", i)
    assert src[j : j + 16].startswith("default=-1.0")
