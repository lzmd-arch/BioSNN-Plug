"""SiG8 接线守卫（2026-11-28）：**20 个器必须有消费者，旧基因组必须逐位不变**。

这一层的坑是"落盘了、没人读"：`sig8_of` 曾经没有任何消费者，20 个器全是死旋钮。
这些测试把三件事钉死：
1. SiG7 及以前的段 ⇒ `_apply_sig8` 返回空、`args` 一个属性都不动；
2. SiG8 段 ⇒ 器值进 `args`，但**显式命令行优先**；
3. `map_sig8` 的每个输出键（除 `liquid_mode`）在 `life_run` 里都有一个同名旗标。
"""

from __future__ import annotations

import argparse
import pathlib

import pytest

torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

from scripts.life_run import SIG8_ARG_ALIAS, SIG8_GATED_BY_DEVICE, _apply_sig8  # noqa: E402
from scripts.silicon_genome import GEN_LADDER, SIG8_MAP, SIG8_ORGANS, birth, map_sig8  # noqa: E402


def _args() -> argparse.Namespace:
    return argparse.Namespace(
        slow_frac=0.0,
        slow_tau=0.0,
        slow_bias=0.0,
        hetero_tau=-1.0,
        inverse_phase=0,
        phase_gain=1.0,
        pool_cross=0.3,
        pool_fat=0.3,
        pool_own=0.0,
        conv_radius=0,
        conv_gain=0.0,
        counter_gain=0.0,
        counter_lag=1,
        aniso=-1.0,
        basin_depth=-1.0,
        pool_tau_kappa=0.0,
        pool_tau_target=0.06,
        fire_homeostat_target=0.06,
        inverse_beta=0.0,
        inverse_modes=8,
        inverse_device=0,
        _sentinel=1,
    )


def test_old_genome_changes_nothing():
    """SiG7 及以前的段没有这一层 ⇒ 一个属性都不许动（"逐位不变"的第一半）。"""
    seg7 = birth(613, n_organs=149)
    a = _args()
    before = dict(vars(a))
    assert _apply_sig8(a, seg7, []) == {}
    assert vars(a) == before


def test_sig8_genome_flows_into_args():
    seg8 = birth(613, n_organs=SIG8_ORGANS)
    a = _args()
    applied = _apply_sig8(a, seg8, [])
    assert applied and a._resolved_genome is applied
    # 每个注入值都等于映射值（没有偷偷夹取）；装置族的键走 `_genome_gated`
    from scripts.silicon_genome import engine_params_sig8

    want = engine_params_sig8(seg8)
    for k, v in want.items():
        if k == "liquid_mode":
            continue
        if k in SIG8_GATED_BY_DEVICE:
            assert k in a._genome_gated and k not in applied
            continue
        assert getattr(a, SIG8_ARG_ALIAS.get(k, k)) == v


def test_inverse_device_switch_turns_the_gated_family_on():
    """**开关不在基因里**：`--inverse-device 1` 才让装置族的器生效（默认关）。

    设计原话：判据不过就继续关着；而且它每 8 步重估一次主方向，
    开着会把长跑拖到 20 s/纪元量级（实测）。
    """
    seg8 = birth(613, n_organs=SIG8_ORGANS)
    a = _args()
    a.inverse_device = 1
    applied = _apply_sig8(a, seg8, [])
    from scripts.silicon_genome import engine_params_sig8

    want = engine_params_sig8(seg8)
    for k in SIG8_GATED_BY_DEVICE:
        assert SIG8_ARG_ALIAS.get(k, k) in applied, k
        assert getattr(a, SIG8_ARG_ALIAS.get(k, k)) == want[k], k


def test_explicit_command_line_wins_over_genome():
    """命令行是仪器、基因组是"她是谁" ⇒ 显式旗标优先。"""
    seg8 = birth(613, n_organs=SIG8_ORGANS)
    # argparse 已经把命令行值填进 Namespace —— 这里照那个状态构造
    a = _args()
    a.slow_frac = 0.125
    _apply_sig8(a, seg8, ["--slow-frac", "0.125"])
    assert a.slow_frac == 0.125
    # `--x=1` 的写法也算显式
    a2 = _args()
    a2.pool_cross = 0.125
    _apply_sig8(a2, seg8, ["--pool-cross=0.125"])
    assert a2.pool_cross == 0.125
    # 没在命令行里出现的，照基因组
    assert a2.slow_frac != 0.0


def test_every_mapped_key_has_a_flag():
    """**死旋钮守卫**：`map_sig8` 的每个输出键都必须在 `life_run` 里有同名旗标。"""
    root = pathlib.Path(__file__).resolve().parents[1]
    src = (root / "scripts" / "life_run.py").read_text(encoding="utf-8")
    keys = [k for k, _, _ in SIG8_MAP]
    for out in map_sig8(dict.fromkeys(keys, 0.5)):
        if out == "liquid_mode":
            continue
        flag = '"--' + SIG8_ARG_ALIAS.get(out, out).replace("_", "-") + '"'
        assert flag in src, f"{out} 没有消费者（{flag}）"


def test_sig8_is_the_latest_generation():
    assert GEN_LADDER[-1][0] == "SiG8"
    assert GEN_LADDER[-1][1] == SIG8_ORGANS
