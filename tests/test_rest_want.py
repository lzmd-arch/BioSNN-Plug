"""她"要不要休息"的四条分支 + 确定性。"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from scripts.rest_want import should_rest


def _base(**kw):
    d = {
        "energy": 0.8,
        "telo_frac": 0.9,
        "valence": 0.2,
        "val_base": 0.1,
        "epochs_since_rest": 100,
    }
    d.update(kw)
    return should_rest(**d)


def test_rests_when_exhausted():
    assert _base(energy=0.1) == (True, "没力气")


def test_rests_when_old():
    assert _base(telo_frac=0.05) == (True, "太老")


def test_rests_when_pain_is_acute():
    assert _base(valence=-0.6, val_base=0.1) == (True, "难受得厉害")


def test_chronic_low_valence_is_not_pain():
    assert _base(valence=-0.6, val_base=-0.6)[0] is False


def test_refractory_blocks_rest():
    assert _base(energy=0.0, epochs_since_rest=3) == (False, "刚休息过")


def test_deterministic():
    assert _base() == _base()
