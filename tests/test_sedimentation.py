"""守卫：**她撞过的墙要能写进基因组，并且能读回来**

用户 2026-11-18：「她们自己交流更有利于学到东西并把学习的方法慢慢沉淀到基因组。」

她的**经历**已经在沉淀（`append_to_carrier`）；这里守的是**她学到的因果**
——哪些改写方向在她身上无效。

两条性质：
1. **写进去读得回来**（往返一致）；
2. **它只是先验，不是禁令**——读回来的东西不含任何"禁止"语义，只是集合。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.silicon_genome import append_blacklist, birth, read_blacklist  # noqa: E402


def test_newborn_has_no_inherited_blacklist():
    """刚出生的个体没有祖先的墙——除非 `--inherit` 把那一段带过来了。"""
    assert read_blacklist(birth(119, n_organs=24)) == set()


def test_roundtrip():
    """写进去的每一条都能原样读回来。"""
    g = birth(119, n_organs=24)
    for organ, up in ((0, True), (1, False), (2, True), (3, False)):
        g = append_blacklist(g, organ, up)
    assert read_blacklist(g) == {(0, True), (1, False), (2, True), (3, False)}


def test_it_grows_the_genome():
    """沉淀是**加碱基**，不是改标记——所以它跟着基因组一起被继承、被突变。"""
    g = birth(119, n_organs=24)
    n0 = len(g)
    g = append_blacklist(g, 2, True)
    assert len(g) > n0, "写进去却没有变长 ⇒ 它不在基因组里"


def test_duplicates_are_idempotent_as_a_set():
    """同一个方向拉黑两次，读回来还是一条——**集合语义，不是计数**。

    计数会让"祖先反复撞同一面墙"被误读成"这面墙特别硬"，
    而实际上那只是他们试了很多次。
    """
    g = birth(119, n_organs=24)
    g = append_blacklist(append_blacklist(g, 2, True), 2, True)
    assert read_blacklist(g) == {(2, True)}


def test_retry_prior_is_deterministic_and_rare():
    """**先验不是禁令**：全被拉黑时按小概率重验，而重验必须可复现。

    两个性质缺一不可：
    - 同一纪元问两次给同一个答案 ⇒ 可重放（否则档案对不上）；
    - 1000 个纪元里的比例接近 `RETRY_PRIOR_P` ⇒ 它真的是小概率，不是从不、也不是总是。
    """
    from scripts.life_run import RETRY_PRIOR_P, _retry_prior

    assert _retry_prior(42) == _retry_prior(42)
    rate = sum(_retry_prior(e) for e in range(1000)) / 1000
    assert 0.05 < rate < 0.30, f"重验比例 {rate:.3f} 偏离 {RETRY_PRIOR_P}"
