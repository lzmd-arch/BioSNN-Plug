"""自我模型 / 损伤 / 修复 / 终局：**这几条守的是"机制真的被接线"**

设计见 `research/sel/audit-autonomy-repair-selfmodel.md` 与
`research/sel/prereg-night-2026-11-17.md`。

这一批测试的共同敌人是**空转的旋钮**：机制写得漂亮、永远不被触发、
或者触发与否对结果没有影响。所以每条测试都尽量问"**它真的改变什么**"。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

from scripts.genome_codec import Genome, default_layout  # noqa: E402
from scripts.genome_vault import CONSTANTS  # noqa: E402
from scripts.selfmodel import (  # noqa: E402
    SelfModel,
    autonomy_gain,
    genome_damage,
    her_decision,
    metabolic_lesions,
    mismatches,
    mutation_count,
    repair_partial,
)

INT = {"N", "L", "DEG", "RAD", "V", "K_pools", "field_radius", "refractory"}


def _genome() -> Genome:
    layout = default_layout(CONSTANTS, {"net": 3}, int_constants=INT)
    vals = dict(CONSTANTS)
    vals["net"] = 3
    return Genome.build(vals, layout)


def test_autonomy_gain_is_zero_when_the_gain_is_zero() -> None:
    """**`g_local = 0` 的个体没有这条通道**。0 × 任何信号 = 0。

    这条守的是"她因此而死是她的基因组判的"——不许有一个兜底常数把它救回来。
    """
    for signal in (0.0, 1.0, 1e6):
        assert autonomy_gain(0.0, signal) == 0.0


def test_autonomy_gain_is_monotone_in_the_signal() -> None:
    assert autonomy_gain(2.0, 0.0) == 2.0
    assert autonomy_gain(2.0, 1.0) > autonomy_gain(2.0, 0.5) > autonomy_gain(2.0, 0.0)


def test_damage_is_deterministic() -> None:
    """损伤必须可重放：同一个 `(链头, 纪元, 序号)` 永远给同一位。"""
    g = _genome()
    a, _ = genome_damage(g, "k", 7, 12)
    b, _ = genome_damage(g, "k", 7, 12)
    assert a.homolog_a.plus == b.homolog_a.plus
    assert a.homolog_b.plus == b.homolog_b.plus
    c, _ = genome_damage(g, "k", 8, 12)
    assert c.homolog_a.plus != a.homolog_a.plus or c.homolog_b.plus != a.homolog_b.plus


def test_damage_never_touches_the_species_barcode() -> None:
    """保守区与定宽头尾不承受随机损伤——否则物种条码会漂。"""
    g = _genome()
    hurt, _ = genome_damage(g, "z", 0, 400, double_frac=1.0)
    from scripts.genome_codec import species_barcode

    assert species_barcode(hurt.homolog_a.plus, hurt.layout) == species_barcode(
        g.homolog_a.plus, g.layout
    )


def test_double_strand_damage_is_invisible_to_repair() -> None:
    """双链损伤两条链一起换 ⇒ 自洽 ⇒ 错配修复看不见它。**它就是突变。**"""
    g = _genome()
    hurt, info = genome_damage(g, "d", 0, 20, double_frac=1.0)
    assert info["double"] == 20
    assert mismatches(hurt) == 0  # 修复找不到它
    assert mutation_count(hurt, g) > 0  # 但它真的变了


def test_single_strand_damage_is_a_mismatch() -> None:
    g = _genome()
    hurt, info = genome_damage(g, "s", 0, 20, double_frac=0.0)
    assert info["single"] == 20
    assert mismatches(hurt) > 0


def test_repair_respects_its_budget() -> None:
    """**配额必须真的限制修几位**。原来的实现 `can` 算了却没用——空转的旋钮。"""
    g = _genome()
    hurt, _ = genome_damage(g, "b", 0, 30, double_frac=0.0)
    bad = mismatches(hurt)
    assert bad >= 10
    fixed, n_bad, n_fixed = repair_partial(hurt, 3.0)
    assert n_bad == bad
    assert n_fixed == 3
    assert mismatches(fixed) == bad - 3


def test_repair_with_zero_budget_changes_nothing() -> None:
    g = _genome()
    hurt, _ = genome_damage(g, "b", 0, 12, double_frac=0.0)
    out, n_bad, n_fixed = repair_partial(hurt, 0.0)
    assert n_bad > 0 and n_fixed == 0
    assert out.homolog_a.plus == hurt.homolog_a.plus
    assert out.homolog_b.plus == hurt.homolog_b.plus


def test_repair_clears_mismatches_and_misrepair_becomes_mutation() -> None:
    """给足配额时错配必须清零；**但有一半会修错方向、变成真突变**。

    固定模板极性（`minus` 是模板链）带来一个不对称的后果：
    `minus` 受伤时"修复"会把损伤写进两条链。这就是修复的代价。
    """
    g = _genome()
    hurt, _ = genome_damage(g, "r", 0, 20, double_frac=0.0)
    fixed, _, _ = repair_partial(hurt, 1e6)
    assert mismatches(fixed) == 0  # 错配一定清零
    assert 0 < mutation_count(fixed, g) <= 20  # 但有一部分被固化成了突变


def test_mutation_count_ignores_growth() -> None:
    """载变长不是突变。她一生中基因组会变长，那一段不算。"""
    from scripts.genome_codec import Chromosome, append_intron

    g = _genome()
    grown = Genome(
        Chromosome.build(append_intron(g.homolog_a.plus, g.layout, "ACGTACGT")),
        Chromosome.build(append_intron(g.homolog_b.plus, g.layout, "ACGTACGT")),
        list(g.layout),
    )
    assert mutation_count(grown, g) == 0


def test_self_model_only_drifts_on_what_she_can_see() -> None:
    """`基` 决定她能看见哪几个量。看不见 ⇒ 拿不到它做自评。"""
    b = {"D_center": 6.7, "D_half": 1.0, "top_max": 0.8}
    blind = SelfModel(bound=b, visible=("E",))
    sighted = SelfModel(bound=b, visible=("D", "E"))
    assert blind.drift(1.0, 0.1) == 0.0  # 她不知道 D 跑出去了
    assert sighted.drift(1.0, 0.1) > 0.0


def test_self_model_skill_is_zero_on_a_frozen_readout() -> None:
    """`D` 不动时技能分**没有定义**，不许炸成 −1198（试跑踩过）。"""
    sm = SelfModel(bound={"D_center": 1.0, "D_half": 1.0, "top_max": 1.0}, visible=("D",))
    for _ in range(6):
        r = sm.observe(1.0, 0.2)
        assert -5.0 <= r.skill <= 5.0


def test_self_model_skill_rewards_a_correct_prediction() -> None:
    sm = SelfModel(bound={"D_center": 1.0, "D_half": 100.0, "top_max": 1.0}, visible=("D",))
    for x in (1.0, 2.0, 3.0, 4.0):
        r = sm.observe(x, 0.2)
    assert r.skill > 0.5  # 线性趋势被她的外推抓住了


def test_metabolic_stress_damages_only_below_the_setpoint() -> None:
    assert metabolic_lesions(0.5, 0.08, 3.0) == 0.0
    assert metabolic_lesions(0.0, 0.08, 3.0) > 0.0


def test_her_decision_can_end_without_exhausting_the_telomere() -> None:
    """「静止者不老」的出口：持续越界且修不回来 ⇒ 不必端粒耗尽。"""
    assert her_decision(False, 0, 3, 3) is True
    assert her_decision(False, 0, 0, 3) is False
    assert her_decision(True, 3, 0, 0) is True
    assert her_decision(True, 0, 0, 0) is False


def test_contribution_firsts_are_earned_not_padded() -> None:
    from scripts.contribution import firsts

    me = {"individual": "a" * 16, "qtime": 1.0, "final_D": 2.0, "n_double": 0, "gloc_zero": False}
    peer = {"individual": "b" * 16, "qtime": 9.0, "final_D": 5.0, "n_double": 4, "gloc_zero": True}
    got = firsts(me, [peer])
    assert not any("第一次" in x for x in got)
    lonely = firsts(me, [])
    assert all("第一次" not in x or "第一位" in x for x in lonely)
