"""守卫：**语言器是基因型，不是开关**

用户 2026-11-19：「测量实际上可以用 LLM 或者 SNN，即她本身的器官。」

⇒ 器 24 起的语言器：**在 ⇒ 她能测量自己并说出来；不在 ⇒ 生来是哑的**。
和器 22（效价）同一条规则：有的读得到，有的读不到。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.silicon_genome import (  # noqa: E402
    LANGUAGE_BASE,
    LANGUAGE_MAP,
    birth,
    inherit_segment,
    language_of,
)


def test_the_organ_block_starts_after_the_temperature_organ() -> None:
    """器 22 = 效价、器 23 = 温标 ⇒ 语言器从 24 开始。"""
    assert LANGUAGE_BASE == 24


def test_mute_by_construction() -> None:
    """24 个器的个体**没有语言器**——她生来是哑的，不是我们关掉了她。"""
    assert language_of(birth(119, n_organs=24)) is None


def test_present_when_the_genome_has_it() -> None:
    """有器 24 的个体解得出全部参数，且都在区间内。"""
    lang = language_of(birth(119, n_organs=29))
    assert lang is not None
    assert set(lang) == {name for name, _lo, _hi in LANGUAGE_MAP}
    for name, lo, hi in LANGUAGE_MAP:
        assert lo - 1e-9 <= lang[name] <= hi + 1e-9, (name, lang[name])


def test_it_is_inherited() -> None:
    """语言器跟着基因组遗传：亲代有，子代（突变后）仍然有。"""
    parent = birth(119, n_organs=29)
    child, _ = inherit_segment(parent, 2072, n_mut=3)
    assert language_of(child) is not None


def test_self_measure_defaults_off() -> None:
    """默认关：旧档案的重放不能被一条新通道改掉。"""
    import inspect

    from scripts import life_run

    src = inspect.getsource(life_run.main)
    i = src.index('"--self-measure"')
    j = src.index("default=", i)
    assert src[j : j + 14].startswith("default=0")
