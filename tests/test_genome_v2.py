"""基因组 v2 原型的五条判据：**核心区不许因为外围生长而改变**。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.genome_v2 import (
    CORE_LEN,
    append,
    build_core,
    core_bytes,
    core_ok,
    corrupt_payload,
    decode_core,
    read_cassettes,
)

VALS = {"SPECIES": 12345, "SENTINEL": 999, "N_KIND": 3, "BASIC_A": 1024, "BASIC_B": 64}


def _grown() -> str:
    g = build_core(VALS)
    g = append(g, "SNSVSN01", "ACGT" * 5)
    g = append(g, "SNGASX01", "TTGG" * 3)
    return append(g, "CIRCLIF1", "GATT" * 4)


def test_core_length_is_fixed():
    assert len(core_bytes(build_core(VALS))) == CORE_LEN
    assert len(core_bytes(_grown())) == CORE_LEN


def test_v2_1_core_is_byte_identical_after_appending():
    """★★ 硬约束：往附属区插东西，核心逐位不变。"""
    core = build_core(VALS)
    assert core_bytes(_grown()) == core


def test_v2_1b_core_still_decodes_and_checks_after_appending():
    g = _grown()
    assert core_ok(g)
    assert decode_core(g)["BASIC_A"] == 1024
    assert decode_core(g)["SPECIES"] == 12345


def test_v2_2_unknown_tag_is_skipped_not_fatal():
    g = _grown()
    assert len(read_cassettes(g)) == 3
    only = read_cassettes(g, {"SNSVSN01"})
    assert len(only) == 1
    assert only[0][0] == "SNSVSN01"


def test_v2_3_local_damage_only_kills_that_cassette():
    g = _grown()
    bad = corrupt_payload(g, 1)
    assert core_bytes(bad) == core_bytes(g), "核心不许受影响"
    assert core_ok(bad)
    assert len(read_cassettes(bad)) == 2, "只应少掉被损坏那一条"


def test_v2_4_addresses_are_stable_under_insertion():
    g = _grown()
    before = [a for _t, a, _p in read_cassettes(g)]
    g2 = append(g, "SNSVSN01", "CCCC" * 2)
    after = [a for _t, a, _p in read_cassettes(g2)]
    assert after[: len(before)] == before, "已有部件的地址一个都不许动"


def test_cassette_payload_roundtrip():
    g = _grown()
    pays = {t: p for t, _a, p in read_cassettes(g)}
    assert pays["SNSVSN01"] == "ACGT" * 5
    assert pays["SNGASX01"] == "TTGG" * 3
