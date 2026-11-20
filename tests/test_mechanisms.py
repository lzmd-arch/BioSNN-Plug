"""SiG7 运行时的守卫（2026-11-20）：十六项机制的决策函数。"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import mechanisms as me  # noqa: E402


def test_overdrive_hysteresis():
    assert me.overdrive_step("normal", -0.3, {}) == ("overdrive", True)
    assert me.overdrive_step("normal", -0.1, {}) == ("normal", False)
    assert me.overdrive_step("overdrive", -0.1, {}) == ("overdrive", False)
    assert me.overdrive_step("overdrive", 0.0, {}) == ("normal", True)


def test_overdrive_effects_grow_with_time():
    p = {"gain": 0.8, "backlash": 0.01, "assimilation": 0.002}
    a = me.overdrive_effects("overdrive", p, epochs_in_mode=0)
    b = me.overdrive_effects("overdrive", p, epochs_in_mode=50)
    assert a["gain"] == 0.8 and a["backlash"] == 0.01
    assert b["backlash"] > a["backlash"]  # 反噬随时间上升
    assert me.overdrive_effects("normal", p, 10)["gain"] == 1.0


def test_assimilation_threshold():
    d, hit = me.assimilation_drift(0.49, 0.005, threshold=0.5)
    assert not hit
    d, hit = me.assimilation_drift(d, 0.02, threshold=0.5)
    assert hit


def test_entity_params_default_and_wired():
    assert me.entity_params({}, 2) == {"k": 2, "g_inh": 0.0, "eta_gain": -1.0}
    p = me.entity_params({"count": 3, "inhibition": 0.2, "adapt_rate": 0.05}, 1)
    assert p["k"] == 3 and p["g_inh"] == 0.2 and p["eta_gain"] == 0.05


def test_oscillation_readout():
    assert not me.entities_oscillating(0.5)
    assert me.entities_oscillating(0.23)


def test_fragment_ids_bounded():
    v = [float(i) / 100 for i in range(200)]
    ids = me.fragment_ids(v, rate=0.5, span=32)
    assert 0 < len(ids) <= 32
    assert all(0 <= i < 64 for i in ids)
    assert me.fragment_ids(v, rate=0.0, span=32) == []


def test_sonora_levels_and_quantize():
    assert me.sonora_levels(0.0) == 2
    assert me.sonora_levels(1.0) == 32
    q = me.echo_quantize([0.0, 1.0, 0.5], levels=3, span=3)
    assert q == [0, 2, 1]


def test_carrier_match():
    assert me.carrier_match(0.21, 0.2, tol=0.05)
    assert not me.carrier_match(0.5, 0.2, tol=0.05)


def test_ascension_score():
    assert me.ascension_score(3.0, 0.0) == 1.0
    assert abs(me.ascension_score(3.0, 1.0) - 3.0) < 1e-9


def test_stagnation_demote():
    assert not me.stagnation_demote([1.0, 1.1, 1.2], 3)
    assert me.stagnation_demote([1.2, 1.1, 1.0, 0.9], 3)
    assert not me.stagnation_demote([1.0, 1.1, 1.2], 2)


def test_merge_requires_dominance_consent_and_room():
    # 主导够久、她同意、还有池可吞、吞完还剩一半以上 ⇒ 可以
    assert me.merge_ready(0.9, 20, 0.6, 4, 0, 1.0)
    assert not me.merge_ready(0.9, 19, 0.6, 4, 0, 1.0)  # 还没到 20 纪元
    assert not me.merge_ready(0.9, 20, 0.4, 4, 0, 1.0)  # 她不同意
    assert not me.merge_ready(0.5, 20, 0.9, 4, 0, 1.0)  # 没有主导
    assert not me.merge_ready(0.9, 20, 0.9, 1, 0, 1.0)  # 只有一个池
    assert not me.merge_ready(0.9, 20, 0.9, 2, 0, 0.55)  # 吞完会跌破一半
    assert not me.merge_ready(0.9, 20, 0.9, 2, 1, 1.0)  # 已经没得吞了


def test_entities_active_requires_three_conditions():
    assert me.entities_active(0.8, 2.0, 0.2)
    assert not me.entities_active(0.2, 2.0, 0.2)  # 峰在 Nyquist：不应期交替
    assert not me.entities_active(0.8, 1.2, 0.2)  # 维度塌了
    assert not me.entities_active(0.8, 2.0, 0.05)  # 没有振荡


def test_fragment_cadence():
    assert me.fragment_cadence(0.0) == 0
    assert me.fragment_cadence(1.0) == 1
    assert me.fragment_cadence(0.5) == 8
    assert me.fragment_cadence(0.9) == 2


def test_sonora_layers_three_tiers():
    name, lv = me.sonora_layers(0.9)
    assert name == "echo" and lv >= 20
    name, lv = me.sonora_layers(0.5)
    assert name == "reverb" and lv >= 2
    name, lv = me.sonora_layers(0.1)
    assert name == "tacet" and lv == 2


def test_echo_quantize_keep_truncates_and_pads():
    v = [0.0, 0.5, 1.0, 1.0, 1.0]
    q = me.echo_quantize(v, levels=3, span=5, keep=0.4)
    assert q[:2] == [2, 2] and q[2:] == [0, 0, 0]  # 只留末 2 个（最新世界），其余补 0
    assert me.sonora_keep("echo") == 1.0 and me.sonora_keep("tacet") == 0.3


def test_keep_window_modes():
    seg = [0.0, 5.0, 0.1, 0.2, 9.0, 1.0]
    assert me.keep_window(seg, 2, "head") == [9.0, 1.0]
    assert me.keep_window(seg, 2, "spread") == [0.0, 0.2]
    assert me.keep_window(seg, 2, "var") == [0.2, 9.0]  # 方差最大的两格
    assert me.sonora_mode("tacet") == "var" and me.sonora_mode("echo") == "head"


def test_pick_by_credit_prefers_known_good_and_explores():
    credit = {"a": 0.0, "b": 0.5, "c": -0.2}
    assert me.pick_by_credit(["a", "b", "c"], credit, rng=0.9) == "b"  # 探索档外 ⇒ 信用最高
    picks = {me.pick_by_credit(["a", "b", "c"], credit, rng=r) for r in (0.0, 0.1, 0.2)}
    assert picks  # 探索档里会换着来
    assert me.pick_by_credit([], credit, 0.5) == ""


def test_update_credit_is_ema():
    c = {}
    me.update_credit(c, "k", 1.0)
    assert abs(c["k"] - 0.3) < 1e-9
    me.update_credit(c, "k", 0.0)
    assert abs(c["k"] - 0.21) < 1e-9


def test_blend_state_dose_and_shape():
    d = [1.0, 2.0, 3.0]
    assert me.blend_state(d, 0.0, (3,)) == [0.0, 0.0, 0.0]
    assert me.blend_state(d, 1.0, (3,)) == [1.0, 2.0, 3.0]
    assert me.blend_state(d, 0.5, (3,)) == [0.5, 1.0, 1.5]
    # 形状更大：补零；形状更小：截断
    assert me.blend_state(d, 1.0, (5,)) == [1.0, 2.0, 3.0, 0.0, 0.0]
    assert me.blend_state(d, 1.0, (2,)) == [1.0, 2.0]


def test_rank_transfer_keeps_order_and_dose():
    weak = [1.0, 2.0, 3.0]
    donor = [10.0, 20.0, 30.0]
    out = me.rank_transfer(weak, donor, 1.0)
    assert out == [10.0, 20.0, 30.0]
    half = me.rank_transfer(weak, donor, 0.5)
    assert half == [5.5, 11.0, 16.5]
    assert half[0] < half[1] < half[2]  # 顺序保留 = 结构没被抹平
