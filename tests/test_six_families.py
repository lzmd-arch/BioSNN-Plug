"""六族实现的守卫（2026-11-21）：模糊 / 粗糙集 / 免疫 / 膜计算 / 量子储备池 / 神经符号。"""

from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

from scripts import fuzzy as fz  # noqa: E402
from scripts import immune as im  # noqa: E402
from scripts import psystem as ps  # noqa: E402
from scripts import rough as rg  # noqa: E402
from scripts.quantum_res import QuantumReservoir  # noqa: E402


def test_fuzzy_boundaries_and_degree():
    assert fz.mu_low_valence(-0.2) == 0.0
    assert fz.mu_low_valence(-0.8) == 1.0
    assert fz.mu_high_arousal(0.5) == 0.0
    assert fz.mu_high_arousal(0.9) == 1.0
    assert 0.0 < fz.distress_degree(-0.31, 0.55) < 0.2
    assert fz.chronic_degree([1.0, 1.0]) == 1.0


def test_rough_dependency_and_reduct():
    rows = [
        {"a": 0, "b": 0, "y": 0},
        {"a": 1, "b": 0, "y": 1},
        {"a": 0, "b": 1, "y": 0},
        {"a": 1, "b": 1, "y": 1},
    ]
    assert rg.dependency(rows, ["a"], "y") == 1.0
    assert rg.dependency(rows, ["b"], "y") == 0.0  # b 不决定 y
    red = rg.reduct(rows, ["a", "b"], "y")
    assert "a" in red and len(red) <= 2


def test_immune_negative_selection():
    ds = im.DetectorSet(seed=3)
    self_paths = ["Desktop/千岁档案馆/SiG6/arc", "sweep_results/longlife"]
    n = ds.train(self_paths, n=32, size=2, extra=im.NONSELF_WORDS)
    assert n > 0
    assert not any(ds.detect(p) for p in self_paths)  # 自我不被报警
    probes = ["etc/root", "proc/ssh", "bin/shadow", ".. /tmp"]
    assert any(ds.detect(p) for p in probes)  # 至少有一个非我被命中


def test_psystem_symport_and_evolve():
    root = ps.Membrane("root", {"a": 2})
    child = ps.Membrane("child", {"b": 1}, parent=root)
    root.children.append(child)
    assert ps.symport_in(child, "a", 1) and child.content.get("a") == 1
    assert ps.symport_out(child, "b", 1) and root.content.get("b") == 1
    assert ps.evolve(child, "a", "c", 1) and child.content.get("c") == 1
    fired = ps.step(child, [("evolve", ("c", "a"), 1)])
    assert fired and "->" in fired[0]


def test_quantum_reservoir_state_norm_and_observables():
    qr = QuantumReservoir(n=4, layers=2, seed=1)
    st = qr.evolve(3)
    assert abs(float((st.abs() ** 2).sum()) - 1.0) < 1e-5  # 酉演化保范数
    obs = qr.observables(st)
    assert obs.shape[0] == 4 + 6
    assert float(obs.abs().max()) <= 1.0 + 1e-5
