"""语言探针的解码器自检（LP-0 的代码层守卫，见 prereg-language-l1-2026-11-23.md）。"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

from scripts.lang_probe import fit_acc  # noqa: E402


def test_decoder_finds_signal():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 8, 240)
    offs = rng.normal(size=(8, 16)) * 2.0
    X = rng.normal(size=(240, 16)) * 0.3 + np.eye(8)[y] @ offs
    assert fit_acc(X, y) > 0.9


def test_decoder_is_at_chance_on_noise():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 8, 240)
    assert fit_acc(rng.normal(size=(240, 16)), y) < 0.25
    # 1024 维走对偶形式，也要是瞎猜
    assert fit_acc(rng.normal(size=(240, 1024)), y) < 0.25


def test_decoder_handles_high_dim_signal():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 8, 240)
    X = rng.normal(size=(240, 1024)) * 0.5 + np.eye(8)[y] @ rng.normal(size=(8, 1024)) * 0.12
    assert fit_acc(X, y) > 0.9


def test_relative_signal_is_scale_free():
    """world-choice 的阈值是 [1.0, 2.5]；信号必须换成"我自己典型值的倍数"。"""
    from scripts.freedoms import relative_signal

    hist = [10.0, 20.0, 30.0, 40.0, 40.0]  # p75 = 40
    assert abs(relative_signal(hist, 40.0) - 1.0) < 0.02
    assert abs(relative_signal(hist, 80.0) - 2.0) < 0.02
    # 空历史不做归一（退回原值），调用方另有烧入期
    assert relative_signal([], 7.0) == 7.0


def test_decoder_handles_one_dimensional_separable_data():
    """LP-0 的原始反例：一维、8 个等距类必须能解。

    8 类 one-hot 最小二乘在这里只有两端能赢（实测 0.25）——现在用 LDA。
    """
    from scripts.lang_probe import fam_hist

    Xs, Ys = [], []
    for e in range(30):
        hh = fam_hist(np.arange(8), 999 + e, 1024, 0.7)
        Xs.append((hh.mean(axis=1) / 7.0)[:, None])
        Ys.append(np.arange(8))
    assert fit_acc(np.concatenate(Xs), np.concatenate(Ys)) > 0.95
