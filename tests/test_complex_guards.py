"""守卫的反例测试（设计 §六 要求：每条守卫都要有"拿该被拒的档去撞"的测试）。

跑法：`python -m pytest tests/test_complex_guards.py -q`
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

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


# ---- G6：`phase_gain` 的两端（SiG8 草案的器，2026-11-25）---------------------
def _run_with_phase(*, gain: float | None, inverse: int) -> tuple:
    net = build_pools(613, "cpu", 1, 0.0)
    hist = torch.zeros((1, 8), dtype=torch.long)
    kw = {
        "t_hist": 4,
        "t_spont": 4,
        "record_len": 4,
        "hist_in": hist,
        "net": net,
        "omega": _make_omega(613, 0.02),
        "inverse_phase": inverse,
    }
    if gain is not None:
        kw["phase_gain"] = gain
    return run_spont(613, 0.5, 0, 1.0, 0.0, "cpu", 1, **kw)


def test_phase_gain_one_is_bitwise_default() -> None:
    """g=1 必须与不传逐位相同——默认路径不许被新旋钮碰。"""
    a = _run_with_phase(gain=1.0, inverse=4)
    b = _run_with_phase(gain=None, inverse=4)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_phase_gain_zero_equals_off() -> None:
    """g=0 ⇒ 修正项为零 ⇒ 与 `inverse_phase=0` 逐位相同。"""
    a = _run_with_phase(gain=0.0, inverse=4)
    b = _run_with_phase(gain=None, inverse=0)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


# ---- G7：SiG8 草案的器解码（层不存在必须是"空"，不是"零"）-------------------
def test_sig8_absent_returns_empty() -> None:
    """SiG7 段没有 SiG8 层 ⇒ 必须返回空 dict（调用方据此不合并 ⇒ 逐位不变）。"""
    from scripts.silicon_genome import SIG7_ORGANS, birth, engine_params_sig8, sig8_of

    seg = birth(11, n_organs=SIG7_ORGANS)
    assert sig8_of(seg) is None
    assert engine_params_sig8(seg) == {}


def test_sig8_present_returns_all_organs() -> None:
    from scripts.silicon_genome import SIG8_MAP, SIG8_ORGANS, birth, sig8_of

    seg = birth(11, n_organs=SIG8_ORGANS)
    got = sig8_of(seg)
    assert got is not None and len(got) == len(SIG8_MAP) == 20
    assert set(got) == {name for name, _, _ in SIG8_MAP}


def test_sig8_mapping_is_pinned() -> None:
    """映射表写死后不许漂移：给一组已知输入，逐项核对。"""
    from scripts.silicon_genome import map_sig8

    p = {
        "slow_fraction": 0.5,
        "slow_tau": 0.0,
        "slow_bias": 1.0,
        "hetero_tau": 0.5,
        "phase_estimator": 0.5,  # 中间档 ⇒ 4（瞬时场相位）
        "phase_gain": 0.25,
        "entity_cross": 0.3,
        "entity_fatigue": 0.2,
        "entity_own": 0.1,
        "conv_radius": 0.5,
        "conv_gain": 0.4,
        "counter_gain": 0.6,
        "counter_lag": 1.0,
        "aniso": 0.7,
        "basin_depth": 0.5,
        "pool_tau_kappa": 0.0,
        "pool_tau_target": 0.0,
        "inverse_beta": 0.0,
        "noise_hs_target": 0.0,
        "inverse_modes": 0.0,
    }
    m = map_sig8(p)
    assert m["slow_frac"] == 0.5
    assert m["slow_tau"] == 5.0
    assert m["slow_bias"] == 0.5
    assert m["hetero_tau"] == 0.3
    assert m["inverse_phase"] == 4
    assert m["phase_gain"] == 0.25
    assert m["pool_cross"] == 0.3 and m["pool_fat"] == 0.2 and m["pool_own"] == 0.1
    assert m["conv_radius"] == 6 and m["conv_gain"] == -0.4
    assert m["counter_gain"] == 0.6 and m["counter_lag"] == 4
    assert m["aniso"] == 0.7 and abs(m["basin_depth"] - 0.1) < 1e-12


# ---- G8：池间相位装置（IR-3-3：α=0 必须逐位等于不开）------------------------
def test_pool_phase_zero_gain_is_bitwise_off() -> None:
    net = build_pools(613, "cpu", 4, 0.0)
    hist = torch.zeros((1, 8), dtype=torch.long)
    om = _make_omega(613, 0.02)
    kw = {
        "t_hist": 8,
        "t_spont": 16,
        "record_len": 16,
        "hist_in": hist,
        "net": net,
        "omega": om,
    }
    a = run_spont(613, 0.5, 0, 1.0, 0.0, "cpu", 4, inverse_phase=5, phase_gain=0.0, **kw)
    b = run_spont(613, 0.5, 0, 1.0, 0.0, "cpu", 4, inverse_phase=0, **kw)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_pool_phase_changes_dynamics_when_on() -> None:
    """α>0 且 K>1 时必须真的改变动力学（否则装置是死的）。"""
    net = build_pools(613, "cpu", 4, 0.0)
    hist = torch.zeros((1, 8), dtype=torch.long)
    om = _make_omega(613, 0.02)
    # 16 步时还没有脉冲 ⇒ 相量恒为 0 ⇒ δ=0（装置本来就不该有效果）。拉到 64 步。
    kw = {"t_hist": 32, "t_spont": 64, "record_len": 64, "hist_in": hist, "net": net, "omega": om}
    a = run_spont(613, 0.5, 0, 1.0, 0.0, "cpu", 4, inverse_phase=5, phase_gain=0.5, **kw)
    b = run_spont(613, 0.5, 0, 1.0, 0.0, "cpu", 4, inverse_phase=0, **kw)
    assert not torch.equal(a[1], b[1])


# ---- G9：选择性池相位（phase_select）在 α=0 时仍是"关" ----------------------
def test_pool_phase_select_still_off_at_zero_gain() -> None:
    net = build_pools(613, "cpu", 4, 0.0)
    hist = torch.zeros((1, 8), dtype=torch.long)
    om = _make_omega(613, 0.02)
    kw = {"t_hist": 8, "t_spont": 32, "record_len": 32, "hist_in": hist, "net": net, "omega": om}
    a = run_spont(
        613, 0.5, 0, 1.0, 0.0, "cpu", 4, inverse_phase=5, phase_gain=0.0, phase_select=0.3, **kw
    )
    b = run_spont(613, 0.5, 0, 1.0, 0.0, "cpu", 4, inverse_phase=0, **kw)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


# ---- G10：夹幅度在 α=0 时仍是"关" -------------------------------------------
def test_pool_phase_clip_still_off_at_zero_gain() -> None:
    net = build_pools(613, "cpu", 4, 0.0)
    hist = torch.zeros((1, 8), dtype=torch.long)
    om = _make_omega(613, 0.02)
    kw = {"t_hist": 8, "t_spont": 32, "record_len": 32, "hist_in": hist, "net": net, "omega": om}
    a = run_spont(
        613, 0.5, 0, 1.0, 0.0, "cpu", 4, inverse_phase=5, phase_gain=0.0, phase_clip=0.1, **kw
    )
    b = run_spont(613, 0.5, 0, 1.0, 0.0, "cpu", 4, inverse_phase=0, **kw)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


# ---- G11：只动虚部在 α=0 时仍是"关" -----------------------------------------
def test_pool_phase_axis_still_off_at_zero_gain() -> None:
    net = build_pools(613, "cpu", 4, 0.0)
    hist = torch.zeros((1, 8), dtype=torch.long)
    om = _make_omega(613, 0.02)
    kw = {"t_hist": 8, "t_spont": 32, "record_len": 32, "hist_in": hist, "net": net, "omega": om}
    a = run_spont(
        613, 0.5, 0, 1.0, 0.0, "cpu", 4, inverse_phase=5, phase_gain=0.0, phase_axis=1, **kw
    )
    b = run_spont(613, 0.5, 0, 1.0, 0.0, "cpu", 4, inverse_phase=0, **kw)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


# ---- G12：补偿放大在 α=0 时仍是"关" -----------------------------------------
def test_pool_phase_compensate_still_off_at_zero_gain() -> None:
    net = build_pools(613, "cpu", 4, 0.0)
    hist = torch.zeros((1, 8), dtype=torch.long)
    om = _make_omega(613, 0.02)
    kw = {"t_hist": 8, "t_spont": 32, "record_len": 32, "hist_in": hist, "net": net, "omega": om}
    a = run_spont(
        613, 0.5, 0, 1.0, 0.0, "cpu", 4, inverse_phase=5, phase_gain=0.0, phase_compensate=1, **kw
    )
    b = run_spont(613, 0.5, 0, 1.0, 0.0, "cpu", 4, inverse_phase=0, **kw)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


# ---- G13：液态时间常数在 η=0 时逐位等于不传 --------------------------------
def test_liquid_tau_zero_is_bitwise_off() -> None:
    net = build_pools(613, "cpu", 4, 0.0)
    hist = torch.zeros((1, 8), dtype=torch.long)
    kw = {"t_hist": 8, "t_spont": 32, "record_len": 32, "hist_in": hist, "net": net}
    a = run_spont(613, 0.5, 0, 1.0, 0.0, "cpu", 4, liquid_tau=0.0, liquid_mode=1, **kw)
    b = run_spont(613, 0.5, 0, 1.0, 0.0, "cpu", 4, **kw)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


# ---- G14：完整 LTC（mode 2）在 η=0 时也必须是"关" ---------------------------
def test_liquid_ltc_zero_eta_is_bitwise_off() -> None:
    net = build_pools(613, "cpu", 4, 0.0)
    hist = torch.zeros((1, 8), dtype=torch.long)
    kw = {"t_hist": 8, "t_spont": 32, "record_len": 32, "hist_in": hist, "net": net}
    a = run_spont(613, 0.5, 0, 1.0, 0.0, "cpu", 4, liquid_tau=0.0, liquid_mode=2, **kw)
    b = run_spont(613, 0.5, 0, 1.0, 0.0, "cpu", 4, **kw)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


# ---- G15：按池自适应 τ 在 κ=0 时逐位等于不传 ------------------------------
def test_pool_tau_zero_kappa_is_bitwise_off() -> None:
    net = build_pools(613, "cpu", 4, 0.0)
    hist = torch.zeros((1, 8), dtype=torch.long)
    kw = {"t_hist": 8, "t_spont": 32, "record_len": 32, "hist_in": hist, "net": net}
    a = run_spont(613, 0.5, 0, 1.0, 0.0, "cpu", 4, liquid_mode=3, liquid_kappa=0.0, **kw)
    b = run_spont(613, 0.5, 0, 1.0, 0.0, "cpu", 4, **kw)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


# ---- G16：SiG8 的 pool_tau 两器 → 引擎形参（A 落地）------------------------
def test_sig8_pool_tau_mapping() -> None:
    from scripts.silicon_genome import map_sig8

    base = {
        "slow_fraction": 0.0,
        "slow_tau": 0.0,
        "slow_bias": 0.5,
        "hetero_tau": 0.0,
        "phase_estimator": 0.0,
        "phase_gain": 0.0,
        "entity_cross": 0.0,
        "entity_fatigue": 0.0,
        "entity_own": 0.0,
        "conv_radius": 0.0,
        "conv_gain": 0.0,
        "counter_gain": 0.0,
        "counter_lag": 0.0,
        "aniso": 0.0,
        "basin_depth": 0.0,
        "pool_tau_kappa": 0.0,
        "pool_tau_target": 0.0,
        "inverse_beta": 0.0,
        "noise_hs_target": 0.0,
        "inverse_modes": 0.0,
    }
    off = map_sig8(base)
    assert off["liquid_mode"] == 0 and off["liquid_kappa"] == 0.0  # 缺省 = 关
    on = map_sig8({**base, "pool_tau_kappa": 0.25, "pool_tau_target": 0.5})
    assert on["liquid_mode"] == 3
    assert abs(on["liquid_kappa"] - 0.5) < 1e-12
    assert abs(on["liquid_target"] - 0.06) < 1e-12


# ---- G17：逆元 I-1 在 β=0 时逐位等于不传 -----------------------------------
def test_inverse_beta_zero_is_bitwise_off() -> None:
    net = build_pools(613, "cpu", 4, 0.0)
    hist = torch.zeros((1, 8), dtype=torch.long)
    kw = {"t_hist": 32, "t_spont": 64, "record_len": 64, "hist_in": hist, "net": net}
    a = run_spont(613, 0.5, 0, 1.0, 0.0, "cpu", 4, inverse_beta=0.0, inverse_modes=4, **kw)
    b = run_spont(613, 0.5, 0, 1.0, 0.0, "cpu", 4, **kw)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


# ---- G18：I-2n 在 inv_eta_n=0 时逐位等于旧路径；β=0 时归一化也算不出东西 ----
def test_i2n_zero_is_bitwise_off() -> None:
    net = build_pools(613, "cpu", 4, 0.0)
    hist = torch.zeros((1, 8), dtype=torch.long)
    kw = {"t_hist": 32, "t_spont": 64, "record_len": 64, "hist_in": hist, "net": net}
    a = run_spont(
        613,
        0.5,
        0,
        1.0,
        0.0,
        "cpu",
        4,
        inverse_beta=0.8,
        inverse_modes=4,
        inv_eta_n=0.0,
        **kw,
    )
    b = run_spont(613, 0.5, 0, 1.0, 0.0, "cpu", 4, inverse_beta=0.8, inverse_modes=4, **kw)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_i2n_without_operator_is_bitwise_noop() -> None:
    """β=0 ⇒ 没有残余 ⇒ 归一化分支整段不执行（不碰 w_rec）。"""
    net = build_pools(613, "cpu", 4, 0.0)
    hist = torch.zeros((1, 8), dtype=torch.long)
    kw = {"t_hist": 32, "t_spont": 64, "record_len": 64, "hist_in": hist, "net": net}
    a = run_spont(613, 0.5, 0, 1.0, 0.0, "cpu", 4, inv_eta_n=1.0, **kw)
    b = run_spont(613, 0.5, 0, 1.0, 0.0, "cpu", 4, **kw)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
