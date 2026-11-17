"""SiG：遗传密码、端粒即碱基、改写语义。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.silicon_genome import (
    CODON_TABLE,
    PROMOTER_CORE,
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


def test_no_promoter_means_not_expressed():
    assert promoter_strength("GGGCGG") == 0.0
    assert promoter_strength(PROMOTER_CORE) > 0.0
    assert promoter_strength(PROMOTER_CORE + "GGGCGG" * 4) == 1.0
