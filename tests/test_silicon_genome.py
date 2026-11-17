"""SiG：遗传密码、端粒即碱基、改写语义。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.silicon_genome import (
    CODON_TABLE,
    TELOMERE_UNIT,
    classify_edit,
    param_from_code,
    promoter_strength,
    telomere,
    telomere_units,
    translate,
)


def test_codon_table_is_the_real_one():
    assert len(CODON_TABLE) == 64
    assert sorted(k for k, v in CODON_TABLE.items() if v == "*") == ["TAA", "TAG", "TGA"]
    assert CODON_TABLE["ATG"] == "M"
    assert CODON_TABLE["TGG"] == "W"


def test_translate_stops_at_a_stop_codon():
    assert translate("ATGTTTTAAATG") == "MF"


def test_edits_are_classified_by_their_product():
    """**改写的语义由产物决定**——这是 v1 的"±10% 容差"给不了的。"""
    assert classify_edit("TTT", "TTC") == "synonymous"
    assert classify_edit("TTT", "GTT") == "missense"
    assert classify_edit("TTT" * 3, "TTT" * 3 + "TGA" + "TTT") in (
        "missense",
        "synonymous",
    )
    assert classify_edit("ATGTTT", "ATG" + "TGA") == "nonsense"


def test_synonymous_edits_do_not_change_the_parameter():
    """同义改写不改变基因产物 ⇒ 不改变参数。**v1 里做不到这一点。**"""
    assert param_from_code("GTT" * 10) == param_from_code("GTC" * 10)
    # V（疏水）vs D（极性）—— 换一个真的改变氨基酸族的
    assert param_from_code("GTT" * 10) != param_from_code("GAT" * 10)


def test_telomere_length_is_the_lease():
    seq = telomere(7)
    assert seq == TELOMERE_UNIT * 7
    assert telomere_units(seq) == 7
    assert telomere_units(telomere(7) + "ACGT") == 7
    assert telomere(0) == ""


def test_promoter_is_a_six_base_number_not_a_tata_switch():
    """**启动子是数值，不是"有没有 TATA 盒"。**

    旧断言（`GGGCGG` ⇒ 0、`TATAAA` ⇒ 0.25、加 GC 盒 ⇒ 1.0）钉住的是一个缺陷：
    `birth` 当时把所有启动子都写成 `TATAAA` ⇒ 强度对全体恒为 0.25，
    它退化成"全体 ×0.25 的常数缩放"，器值被压到 0.03–0.16。

    ⇒ 现在测的是**性质**：6 位全序、单调、端点、以及"不同启动子给不同强度"。
    """
    assert promoter_strength("AAAAAA") == 0.0
    assert promoter_strength("TTTTTT") == 1.0
    # 全序：字典序更大的启动子更强（ACGT 是碱基表的序）
    keys = ["AAAAAA", "AAAACC", "AACGTG", "CGTACG", "TTTTTT"]
    vals = [promoter_strength(k) for k in keys]
    assert vals == sorted(vals) and len(set(vals)) == len(vals)
    # **它必须真的分散**：旧版全部落在一个点上
    strengths = {promoter_strength(k) for k in ("ACGTAC", "TATAAA", "GGGCGG", "CATGCA")}
    assert len(strengths) == 4


def test_birth_draws_promoters_that_differ_per_organ_and_per_individual():
    """**出生必须真的抽启动子。** 旧版全部写死 `TATAAA` ⇒ 恒 0.25。"""
    from scripts.silicon_genome import birth, split_segment

    def proms(seg):
        return [o["promoter"] for o in split_segment(seg)["rail_a"]]

    a, b = proms(birth(0, n_organs=24)), proms(birth(1, n_organs=24))
    assert a != b, "不同种子给了同一套启动子"
    assert len(set(a)) > 1, "同一个体的 24 个器共用一个启动子"
    assert len({promoter_strength(p) for p in a}) > 4, "启动子抽出来了但强度没有分散"


# --------------------------------------------------------------------------- #
# 段：头 + 程 + 双轨 + 尾
# --------------------------------------------------------------------------- #
def _seg():
    from scripts.silicon_genome import build_organ, build_segment

    a = [build_organ("TATAAA", "GTTCAA" * 4, ""), build_organ("TATAAA", "GAT" * 5, "ACGT")]
    b = [build_organ("TATAAA", "GTT" * 6, "")]
    return build_segment(a, b, 7, "AA" * 8)


def test_segment_roundtrip():
    from scripts.silicon_genome import split_segment

    i = split_segment(_seg())
    assert i["head"]["magic"] == "ACGTACGT"
    assert i["telomere_units"] == 7
    assert len(i["rail_a"]) == 2 and len(i["rail_b"]) == 1
    assert i["checksum_ok"] is True


def test_carrier_growth_moves_nothing_else():
    """**载变长不改变别的器**——这是 v2 里 `ADDR` 不随插入移动的那条性质。"""
    from scripts.silicon_genome import append_to_carrier, organ_param, split_segment

    seg = _seg()
    before = split_segment(seg)
    after = split_segment(append_to_carrier(seg, "a", 1, "GGGG"))
    assert len(before["rail_a"][1]["carrier"]) == 4
    assert len(after["rail_a"][1]["carrier"]) == 8, "被追加的那个器必须变长"
    assert organ_param(after["rail_a"][0]) == organ_param(before["rail_a"][0])
    assert after["checksum_ok"] and after["telomere_units"] == 7
    assert len(after["rail_b"]) == 1


def test_two_rails_can_carry_two_solutions():
    """**并存解**：两条轨各给一个解，运行时按当前状态选。"""
    from scripts.silicon_genome import build_organ, build_segment, organ_param, split_segment

    a = [build_organ("TATAAA", "GTT" * 8, "")]  # 全疏水
    b = [build_organ("TATAAA", "GAT" * 8, "")]  # 全极性
    i = split_segment(build_segment(a, b, 5, "AA" * 8))
    pa, pb = organ_param(i["rail_a"][0]), organ_param(i["rail_b"][0])
    assert pa != pb, "两条轨必须是两个不同的解"


# --------------------------------------------------------------------------- #
# 出生：一个种子 → 两条轨
# --------------------------------------------------------------------------- #
def test_birth_is_heterozygous_not_a_clone():
    """**A ≠ B**——用户审计发现 v1 造的是克隆，这里不是。"""
    from scripts.silicon_genome import birth, split_segment

    i = split_segment(birth(1, n_organs=6, hetero_loci=2))
    diff = [
        k
        for k, (a, b) in enumerate(zip(i["rail_a"], i["rail_b"], strict=False))
        if a["code"] != b["code"]
    ]
    assert len(diff) == 2, f"应有 2 个杂合位点，实际 {diff}"


def test_birth_is_reproducible_from_the_seed():
    from scripts.silicon_genome import birth

    assert birth(7) == birth(7)
    assert birth(7) != birth(8)


def test_expression_is_per_organ_and_finite():
    from scripts.silicon_genome import birth, express

    p = express(birth(1, n_organs=6))
    assert len(p) == 6
    assert all(0.0 <= x <= 1.0 for x in p)


def test_telomere_in_a_newborn_is_its_bases():
    from scripts.silicon_genome import birth, split_segment

    i = split_segment(birth(3, telomere_repeats=42))
    assert i["telomere_units"] == 42


# --------------------------------------------------------------------------- #
# 界：高维里"损伤"是漂出允许区
# --------------------------------------------------------------------------- #
def test_each_individual_has_its_own_bound():
    """**基因组说"我能去哪"**——不同个体的界不同。"""
    from scripts.silicon_genome import birth, bound_of

    bs = [bound_of(birth(s)) for s in range(1, 6)]
    centers = [b["D_center"] for b in bs]
    assert len({round(c, 3) for c in centers}) > 1, "不同个体应有不同的界"


def test_drift_is_zero_inside_and_positive_outside():
    from scripts.silicon_genome import birth, bound_of, drift, in_bound

    seg = birth(2)
    b = bound_of(seg)
    inside_d = b["D_center"]
    assert in_bound(seg, inside_d, 0.2) is True
    assert drift(seg, inside_d, 0.2) == 0.0
    assert in_bound(seg, inside_d + b["D_half"] + 2.0, 0.2) is False
    assert drift(seg, inside_d + b["D_half"] + 2.0, 0.2) > 0.0


# --------------------------------------------------------------------------- #
# 读（自解释规则）与 基（坍缩偏好）
# --------------------------------------------------------------------------- #
def test_read_mode_is_decidable():
    from scripts.silicon_genome import READ_MODES, birth, is_decidable, read_mode

    for s in range(1, 6):
        seg = birth(s)
        assert is_decidable(seg) is True
        assert read_mode(seg) in READ_MODES


def test_organ_param_follows_her_own_read_mode():
    from scripts.silicon_genome import birth, organ_param_under, read_mode, split_segment

    seg = birth(1)
    m = read_mode(seg)
    org = split_segment(seg)["rail_a"][0]
    assert 0.0 <= organ_param_under(org, m) <= 1.0


def test_basis_is_non_empty_and_a_subset():
    from scripts.silicon_genome import OBSERVABLES, basis_of, birth

    for s in range(1, 6):
        b = basis_of(birth(s))
        assert b, "基不能为空——否则她不能被读"
        assert set(b) <= set(OBSERVABLES)
