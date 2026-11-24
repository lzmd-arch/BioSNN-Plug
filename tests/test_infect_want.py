"""她的感染开关：各分支 + 安全否决 + 器官选择。"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from scripts.infect_want import LANG, PERSONA, choose_organ, should_infect


def _base(**kw):
    d = {
        "signal": 25.0,
        "signal_hist": [10, 12, 14, 16, 18, 20, 22, 24, 26, 28],
        "valence": 0.2,
        "val_base": 0.1,
        "energy": 0.9,
        "d_now": 1.4,
        "firing": 0.02,
        "epochs_since_infect": 100,
        "open_now": False,
    }
    d.update(kw)
    return should_infect(**d)


def test_opens_when_curious():
    assert _base() == ("open", "不懂，想问问")


def test_no_energy():
    assert _base(energy=0.1) == ("keep", "没力气")


def test_pain_keeps_closed():
    assert _base(valence=-0.6, val_base=0.1) == ("keep", "难受")


def test_closes_when_nothing_to_ask():
    assert _base(open_now=True, signal=5.0) == ("close", "没什么要问的")


def test_safety_veto_overrides_her():
    assert _base(open_now=True, d_now=0.5)[0] == "close"
    assert "veto" in _base(open_now=True, firing=0.0)[1]


def test_refractory_blocks_reopen():
    assert _base(epochs_since_infect=3) == ("keep", "保持")


def test_organ_choice():
    assert choose_organ(signal=30, signal_hist=[10, 20], valence=0.2, val_base=0.1) == LANG
    assert choose_organ(signal=30, signal_hist=[10, 20], valence=-0.5, val_base=0.1) == PERSONA
