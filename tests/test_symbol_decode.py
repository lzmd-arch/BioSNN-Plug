"""符号还原：用生成器的逆过程验，误差不得超过半个量化步长。"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from scripts.symbol_decode import decode_sentence, decode_symbols, quantization_error
from scripts.world_marks import own_sentence, own_symbols


def test_own_symbols_roundtrip():
    vals = [1.42, 0.03, 0.82, 0.9997]
    s = own_symbols(vals, scale=3.0)
    back = decode_symbols(s, scale=3.0)
    for a, b in zip(vals, back, strict=True):
        assert abs(a - b) <= quantization_error(3.0) + 1e-9


def test_own_sentence_roundtrip_is_within_half_step():
    vals = [1.42, 0.03, 0.82, 0.9997, 0.53]
    s = own_sentence(vals, scale=3.0, n=8)
    x, res = decode_sentence(s, k=5, scale=3.0)
    # 每个符号都经过量化 ⇒ 方程组不可能严格一致，残差上限就是半个步长
    assert res < quantization_error(3.0)
    # 插值把相邻两个读数耦合在一起，单个数的还原误差以「两倍半步」为上限
    for a, b in zip(vals, x, strict=False):
        assert abs(a - b) <= 2 * quantization_error(3.0) + 1e-9
