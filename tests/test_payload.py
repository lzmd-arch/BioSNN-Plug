"""载荷感染的守卫（2026-11-20）：只改白名单、按剂量与抗性混合。"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import payload as pl  # noqa: E402


def test_parse_drops_unknown_and_clamps():
    raw = {
        "law": {"tanh": 5.0, "evil": 9.0, "__import__": 1.0},
        "dyn": {"s_rec": 99.0, "os": 1.0},
    }
    out = pl.parse(raw)
    assert out["law"] == {"tanh": 2.0}
    assert out["dyn"] == {"s_rec": 2.0}


def test_apply_full_dose_no_resist():
    law, dyn, a = pl.apply(
        {}, {"s_rec": 1.0}, {"law": {"tanh": 0.5}, "dyn": {"s_rec": 1.5}}, 1.0, 0.0
    )
    assert a == 1.0
    assert law == {"tanh": 0.5}
    assert dyn["s_rec"] == 1.5


def test_apply_full_resist_is_immune():
    law, dyn, a = pl.apply(
        {"tanh": 0.2}, {"s_rec": 1.2}, {"law": {"tanh": 1.0}, "dyn": {"s_rec": 2.0}}, 1.0, 1.0
    )
    assert a == 0.0
    assert law == {"tanh": 0.2}
    assert dyn["s_rec"] == 1.2


def test_apply_half_dose_and_half_resist():
    law, _dyn, a = pl.apply(
        {"tanh": 0.0}, {"s_rec": 1.0}, {"law": {"tanh": 1.0}, "dyn": {}}, 0.5, 0.5
    )
    assert abs(a - 0.25) < 1e-9
    assert abs(law["tanh"] - 0.25) < 1e-9


def test_dump_and_load_roundtrip(tmp_path):
    p = tmp_path / "payload.json"
    pl.dump({"tanh": 0.3}, {"s_rec": 1.1}, p, from_individual="x")
    out = pl.load(p)
    assert out["law"] == {"tanh": 0.3}
    assert out["dyn"] == {"s_rec": 1.1}
