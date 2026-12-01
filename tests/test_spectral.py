"""频谱读数的守卫（2026-11-20）。

守两件事：
1. **周期 2 的不应期交替**必须被标成 `nyquist=True`——它不是振荡；
2. **慢动力学**要能从包络谱里看出来（周期 64 的慢正弦 ⇒ `f_env` 在 1/64 附近）。
"""

from __future__ import annotations

import math
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

from scripts.life_run import spectral  # noqa: E402


def test_alternating_is_flagged_nyquist():
    n = 512
    x = torch.tensor([[1.0 if i % 2 else 0.0 for i in range(n)]])
    snaps = x.unsqueeze(0).repeat(4, 1, 1)  # (B,N,T) 三个维度：批、神经元、时间
    out = spectral(snaps)
    assert out["f_peak"] >= 0.45
    assert out["nyquist"] is True


def test_slow_sine_shows_in_envelope():
    n = 512
    t = torch.arange(n).float()
    slow = torch.sin(2 * math.pi * t / 64.0)
    fast = torch.sign(torch.sin(2 * math.pi * t / 2.0))  # 周期 2 的交替
    x = slow * 0.1 + fast * 0.5 + 0.5
    snaps = x.reshape(1, 1, n).repeat(4, 1, 1)
    out = spectral(snaps)
    assert out["f_peak"] >= 0.45  # 主峰仍在 Nyquist 附近
    # 包络每 8 步一格 ⇒ 周期 64 步 = 8 格 = 1/8（单位是"格"，不是"步"）
    assert abs(out["f_env"] - 1 / 8) < 0.03
