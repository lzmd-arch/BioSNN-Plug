"""结转状态的守卫：**她上一纪元结束时的那几个量，下一纪元必须真的接上**。

这两个缺陷都是 2026-12-01 查实的，而且当时**没有任何测试能拦住**：

1. `cfg["v_start"]` / `w_start` / `gain_start` 只在 cfg 里躺着，三条 hybrid 路谁都不读
   ⇒ 纪元 0 逐位相同、纪元 1 起 `v` 8192/8192 全不同（台账 v117）。
2. `w`（虚部膜电位）随状态带出后没人并回 `state` ⇒ 只跑 hybrid 时这条结转被静默丢掉，
   20 纪元后 `D` 1.589 vs 1.566（台账 v121）。

还有一条会更难看：尺寸不符时**抛异常把进程打死**（种子 2024 的 `bn` 是 4608，
而结转来自 1024 那档）。参考侧对形状不符的处置是**重置**，不是崩（台账 v122 补）。
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

from scripts.hybrid_engine import _fresh_state, _merge_state, _seed_v  # noqa: E402

N, B, K = 8, 2, 4
BN = N * B


def _cfg(**over) -> dict:
    cfg = {
        "leak": np.full(N, 0.95, np.float32),
        "seed": 7,
        "p_pace": 0.02,
        "i_pace": 0.5,
        "f_target": 0.08,
    }
    cfg.update(over)
    return cfg


def _fresh(**over) -> dict:
    return _fresh_state(N, B, K, _cfg(**over))


def test_fresh_state_has_the_complex_slots() -> None:
    """`w`/`px`/`py` 必须在初值里占好位——内核要靠它写回。"""
    st = _fresh()
    for k in ("v", "w", "px", "py"):
        assert k in st, f"初值里缺 {k}"
        assert st[k].shape == (BN,)
        assert not st[k].any()


def test_seed_carries_v_w_and_gain() -> None:
    cfg = _cfg(
        v_start=np.full(BN, -3.0, np.float32),
        w_start=np.full(BN, 1.5, np.float32),
        gain_start=np.full(N, 2.0, np.float32),
    )
    st = _seed_v(_fresh(**cfg), cfg, BN, N)
    assert np.allclose(st["v"], -3.0)
    assert np.allclose(st["w"], 1.5)
    assert np.allclose(st["gain"], 2.0)


def test_seed_does_nothing_without_starts() -> None:
    cfg = _cfg()
    st = _seed_v(_fresh(), cfg, BN, N)
    assert not st["v"].any() and not st["w"].any()
    assert np.allclose(st["gain"], 1.0)


@pytest.mark.parametrize("key", ["v_start", "w_start"])
def test_seed_drops_mismatched_shape_instead_of_crashing(key: str) -> None:
    """换档之后 N 会变（种子 2024：bn 4608 对 8192）——**要重置，不能崩**。"""
    cfg = _cfg(**{key: np.full(BN * 2, 1.0, np.float32)})
    st = _seed_v(_fresh(), cfg, BN, N)  # 不抛
    field = "v" if key == "v_start" else "w"
    assert not st[field].any(), "尺寸不符时必须保持零，而不是写进一个错的长度"


def test_seed_drops_mismatched_gain() -> None:
    cfg = _cfg(gain_start=np.full(N * 3, 2.0, np.float32))
    st = _seed_v(_fresh(), cfg, BN, N)
    assert np.allclose(st["gain"], 1.0)


def test_merge_state_carries_w_and_gain() -> None:
    """内核回来的 `w`/`gain` 必须并回 `state`——v121 就是漏了这一步。"""
    st = _fresh()
    src = {
        "v": np.full(BN, 1.0, np.float32),
        "w": np.full(BN, -2.0, np.float32),
        "gain": np.full(N, 3.0, np.float32),
        "g_slow": np.full(BN, 0.5, np.float32),
    }
    _merge_state(st, src)
    assert np.allclose(st["v"], 1.0)
    assert np.allclose(st["w"], -2.0), "内核给的虚部膜电位没有被并回来"
    assert np.allclose(st["gain"], 3.0)
    assert np.allclose(st["g_slow"], 0.5)


def test_merge_state_skips_missing_and_none() -> None:
    """老内核不带 `w`（返回 None）⇒ 跳过，不许把零写进去覆盖掉已有值。"""
    st = _fresh()
    st["w"] = np.full(BN, 4.0, np.float32)
    _merge_state(st, {"v": np.full(BN, 1.0, np.float32), "w": None})
    assert np.allclose(st["v"], 1.0)
    assert np.allclose(st["w"], 4.0), "None 不该覆盖已有的 w"
