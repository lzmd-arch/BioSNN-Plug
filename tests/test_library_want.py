"""她"要不要读"的五条分支各有一条反例，另加一条：规则必须可复算、无随机数。"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from scripts.library_want import should_read


def _base(**kw):
    d = {
        "signal": 20.0,
        "signal_hist": [10.0, 12.0, 15.0, 18.0, 19.0, 20.0, 21.0, 22.0, 25.0, 30.0],
        "valence": 0.2,
        "val_base": 0.1,
        "energy": 0.9,
        "epochs_since_read": 50,
    }
    d.update(kw)
    return should_read(**d)


def test_reads_when_curious_and_able():
    ok, why = _base()
    assert ok and why == "不懂且有余力"


def test_not_enough_samples():
    ok, why = _base(signal_hist=[1.0, 2.0])
    assert not ok and why == "样本不足"


def test_no_energy():
    assert _base(energy=0.1)[1] == "没力气"


def test_pain_blocks_reading():
    # 相对她自己的基线掉 0.2 以上才叫难受
    assert _base(valence=-0.5, val_base=0.1)[1] == "难受"
    # 长期负效价但没掉出基线 ⇒ 不拦（否则她一辈子不读）
    assert _base(valence=-0.6, val_base=-0.6)[1] != "难受"


def test_no_surprise():
    assert _base(signal=5.0)[1] == "没有不懂的地方"


def test_refractory():
    assert _base(epochs_since_read=3)[1] == "刚读过"


def test_deterministic():
    assert _base() == _base()
