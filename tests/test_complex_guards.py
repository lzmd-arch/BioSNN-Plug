"""守卫的反例测试（设计 §六 要求：每条守卫都要有"拿该被拒的档去撞"的测试）。

跑法：`python -m pytest tests/test_complex_guards.py -q`
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.life_run import birth_lock_guard, engine_guard, omega_digest_guard  # noqa: E402
from scripts.m6_pools import build_pools, run_spont  # noqa: E402


# ---- G1：引擎身份不可跨代改变 ------------------------------------------------
def test_engine_mismatch_rejected() -> None:
    with pytest.raises(SystemExit):
        engine_guard("real", "complex")


def test_engine_match_allowed() -> None:
    engine_guard("complex", "complex")
    engine_guard("real", "real")


def test_old_archive_without_engine_allowed() -> None:
    """旧档没有 engine 键 ⇒ 不该被拒（否则所有历史档案都恢复不了）。"""
    engine_guard(None, "complex")
    engine_guard("", "real")


# ---- G2：复值出生锁 ----------------------------------------------------------
def test_complex_birth_locked_without_flag() -> None:
    with pytest.raises(SystemExit):
        birth_lock_guard(1, True, 0)


def test_complex_birth_allowed_with_flag() -> None:
    birth_lock_guard(1, True, 1)


def test_restore_is_not_a_birth() -> None:
    birth_lock_guard(1, False, 0)


def test_real_birth_needs_no_lock() -> None:
    birth_lock_guard(0, True, 0)


# ---- G3：ω 重建 digest ------------------------------------------------------
def _dg(w: torch.Tensor) -> str:
    return hashlib.sha256(w.detach().to("cpu").float().numpy().tobytes()).hexdigest()[:16]


def test_omega_digest_mismatch_rejected() -> None:
    w = torch.zeros(4)
    with pytest.raises(SystemExit):
        omega_digest_guard(w, "deadbeefdeadbeef", _dg)


def test_omega_digest_match_allowed() -> None:
    w = torch.arange(4, dtype=torch.float32)
    omega_digest_guard(w, _dg(w), _dg)


def test_omega_digest_absent_allowed() -> None:
    omega_digest_guard(torch.zeros(4), None, _dg)


# ---- G4：逆元相位需要复值引擎 ------------------------------------------------
def test_inverse_phase_without_omega_rejected() -> None:
    net = build_pools(613, "cpu", 1, 0.0)
    hist = torch.zeros((2, 8), dtype=torch.long)
    with pytest.raises(SystemExit):
        run_spont(
            613,
            0.5,
            0,
            1.0,
            0.0,
            "cpu",
            1,
            t_hist=4,
            t_spont=2,
            record_len=2,
            hist_in=hist,
            net=net,
            inverse_phase=2,
        )


# ---- G5：ω 必须可确定性重建（设计 §七 第 3 条） -------------------------------
def _make_omega(net_seed: int, sigma: float) -> torch.Tensor:
    """与 `life_run` 里那条表达式逐字一致。"""
    from scripts.m6_pools import N

    g = torch.Generator().manual_seed(int(net_seed) + 60601)
    return torch.randn(N, generator=g) * float(sigma)


def test_omega_reconstruction_is_deterministic() -> None:
    a = _make_omega(613, 0.02)
    b = _make_omega(613, 0.02)
    assert torch.equal(a, b)


def test_omega_depends_on_both_seed_and_sigma() -> None:
    base = _make_omega(613, 0.02)
    assert not torch.equal(base, _make_omega(701, 0.02))
    assert not torch.equal(base, _make_omega(613, 0.05))


def test_omega_zero_sigma_is_exactly_zero() -> None:
    """σ=0 时虚部必须恒为 0（CP-0 的前提）。"""
    assert torch.equal(_make_omega(613, 0.0), torch.zeros_like(_make_omega(613, 0.0)))
