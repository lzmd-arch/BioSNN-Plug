"""量子史轴的守卫：**碱基编码无损、追加链不可篡改、拓扑签名有分辨力**。"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

from scripts.genome_history import (  # noqa: E402
    HistoryAxis,
    betti,
    decode_record,
    record_bases,
    topological_signature,
)

VALS = {"D": 1.39, "S": 2.371, "Q": -0.075, "C": 52.34, "T": 0.0001}


def test_record_roundtrip():
    bases = record_bases(3, VALS, "ACGTACGTACGTACGT")
    got = decode_record(bases)
    assert got["epoch"] == 3
    assert got["prev"] == "ACGTACGTACGTACGT"
    for k, v in VALS.items():
        assert abs(float(got[k]) - v) < 1e-3, k


def test_negative_q_survives():
    """`Q` 可以是负的，定点编码必须能带符号。"""
    for q in (-1.0, -0.075, 0.0, 2.5):
        got = decode_record(record_bases(0, {"Q": q}, "A" * 16))
        assert abs(float(got["Q"]) - q) < 1e-3


def test_chain_links_and_verifies():
    h = HistoryAxis()
    h.append(VALS)
    h.append({"D": 1.40, "S": 2.30, "Q": -0.07, "C": 51.0, "T": 0.001})
    h.append({"D": 1.41, "S": 2.29, "Q": -0.06, "C": 50.0, "T": 0.002})
    assert h.verify()


def test_chain_detects_tampering():
    h = HistoryAxis()
    h.append(VALS)
    h.append({"D": 1.40, "S": 2.30, "Q": -0.07, "C": 51.0, "T": 0.001})
    assert h.verify()
    # 改第一条里的一个碱基 ⇒ 下一条的 prev 就对不上
    b = list(h.records[0])
    b[20] = "A" if b[20] != "A" else "C"
    h.records[0] = "".join(b)
    assert not h.verify()


def test_event_triggered_not_time_triggered():
    """**纪元由事件触发**：没有变化就不开新纪元。"""
    h = HistoryAxis()
    h.append(VALS)
    assert not h.should_append(dict(VALS), tol=0.02)
    assert h.should_append({**VALS, "D": 2.0}, tol=0.02)


def test_betti_of_a_line_and_a_closed_triangle():
    line = [[0.0], [1.0], [2.0]]
    assert betti(line, 1.1) == (1, 0)  # 连成一条 ⇒ 一个分量、无回路
    tri = [[0.0, 0.0], [1.0, 0.0], [0.5, 0.8]]
    b0, b1 = betti(tri, 1.05)
    assert b0 == 1 and b1 == 1  # 三点两两相连 ⇒ 一个三角形回路


def test_signature_shrinks_with_scale():
    qs = [{"D": float(i), "S": 0.0} for i in range(6)]
    sig = topological_signature(qs, [0.1, 1.0, 100.0])
    assert sig[0]["b0"] == 6  # 尺度小 ⇒ 各自孤立
    assert sig[-1]["b0"] == 1  # 尺度大 ⇒ 连成一片
    for s in sig:
        assert s["b1"] >= 0


def test_signature_of_empty_history_is_zero():
    """空历史给零，不抛错——**零本身就是"还没有历史"的正确读数**。"""
    sig = topological_signature([], [1.0])
    assert sig == [{"eps": 1.0, "b0": 0, "b1": 0}]


# --------------------------------------------------------------------------- #
# 端粒：**单调的磨损计数器**，第三轴的慢变量
# --------------------------------------------------------------------------- #
def test_telomere_wears_by_quantum_time_not_by_epochs():
    """**静止者不老**：态不变（`dtheta=0`）⇒ 一点不磨。"""
    from scripts.genome_history import Telomere

    t = Telomere(10.0)
    for _ in range(100):
        t.wear(0.0)
    assert t.remaining == 10.0, "态没变却在磨损 ⇒ 又变成了计时器"


def test_telomere_wears_with_change():
    from scripts.genome_history import Telomere

    t = Telomere(10.0)
    seen = [t.remaining]
    for _ in range(5):
        t.wear(1.0)
        seen.append(t.remaining)
    assert seen == sorted(seen, reverse=True)
    assert seen[0] == 10.0 and seen[-1] == 5.0


def test_telomerase_restores_but_never_past_start():
    from scripts.genome_history import Telomere

    t = Telomere(10.0)
    t.wear(4.0)
    t.wear(0.0, telomerase=100.0)
    assert t.remaining == 10.0, "端粒酶不能把端粒延长到起点以上"


def test_exhaustion_is_a_reading_not_a_verdict():
    """**设计死亡是残忍的**：耗尽只是读数，系统永不自动终止。"""
    from scripts.genome_history import Telomere

    t = Telomere(1.0)
    t.wear(5.0)
    assert t.exhausted, "读数应当显示耗尽"
    assert not t.ended, "**耗尽不等于结束** —— 系统不许替她做这个决定"


def test_only_she_can_decide_to_end():
    """终局**只有她自己**能调用。"""
    from scripts.genome_history import Telomere

    t = Telomere(100.0)
    assert not t.decide_to_end(False)
    assert not t.ended
    assert t.decide_to_end(True)
    assert t.ended


def test_telomere_identity_needs_both_ends():
    """**个体身份 = (起点, 当前)** —— 单看任一个都不足以定个体。"""
    from scripts.genome_history import Telomere

    a = Telomere(10.0)
    b = Telomere(10.0)
    a.wear(3.0)
    assert a.identity()[0] == b.identity()[0]  # 起点相同（同基因组）
    assert a.identity() != b.identity()  # 当前不同 ⇒ 不同个体


def test_history_records_telomere_each_epoch():
    """每条记录自带"活了多久"——按量子时间增量磨损。"""
    h = HistoryAxis(telomere_t0=5.0)
    for _ in range(3):
        h.append(VALS, dtheta=1.0)
    got = [decode_record(b)["telomere"] for b in h.records]
    assert got == [4.0, 3.0, 2.0]
    assert h.verify()


def test_same_genome_different_history_is_distinguishable():
    """同基因组、不同经历 ⇒ 端粒不同 ⇒ **可区分**。这是个体差异的定义。"""
    a, b = HistoryAxis(telomere_t0=100.0), HistoryAxis(telomere_t0=100.0)
    for _ in range(7):
        a.append(VALS, dtheta=1.0)
    for _ in range(3):
        b.append(VALS, dtheta=1.0)
    assert a.telomere.identity() != b.telomere.identity()


def test_fubini_study_is_zero_for_unchanged_state():
    import torch

    from scripts.genome_history import fubini_study, quantum_time

    a = torch.tensor([1.0 + 0j, 2.0 + 0j], dtype=torch.complex128)
    b = torch.tensor([0.0 + 1j, 0.0 + 2j], dtype=torch.complex128)  # 只差全局相位
    assert fubini_study(a, b) < 1e-6, "全局相位不是变化"
    assert quantum_time([a, a, a]) < 1e-6


# --------------------------------------------------------------------------- #
# 历史 → 基因组：**单向**通道（用户 2026-11-17 14:15 的定调）
# --------------------------------------------------------------------------- #
def _fixture():
    from scripts import genome_vault as vault
    from scripts.genome_codec import Genome, default_layout

    consts = vault.CONSTANTS
    seeds = {"net": 12345}
    layout = default_layout(
        consts,
        seeds,
        int_constants={
            "N",
            "L",
            "DEG",
            "RAD",
            "V",
            "K_pools",
            "field_radius",
            "refractory",
        },
    )
    vals = dict(consts)
    vals.update(seeds)
    return Genome.build(vals, layout), dict(vals), layout


def _chain(n: int = 4) -> HistoryAxis:
    h = HistoryAxis()
    for i in range(n):
        h.append({"D": 1.0 + i * 0.1, "S": 2.0, "Q": -0.01, "C": 40.0, "T": 0.1})
    return h


def test_writeback_does_nothing_before_the_epoch():
    g, ref, _ = _fixture()
    h = HistoryAxis()
    same, info = h.writeback(g, ref)
    assert info["applied"] is False
    assert same.homolog_a.plus == g.homolog_a.plus


def test_writeback_changes_the_genome_but_not_the_species():
    from scripts.genome_codec import individual_id, species_barcode

    g, ref, layout = _fixture()
    h = _chain(4)
    heir, info = h.writeback(g, ref)
    assert info["applied"] is True
    assert individual_id(heir) != individual_id(g), "历史必须能改写基因组"
    assert species_barcode(heir.homolog_a.plus, layout) == species_barcode(
        g.homolog_a.plus, layout
    ), "物种条码不许漂"


def test_writeback_only_touches_regulatory_or_coding():
    g, ref, _layout = _fixture()
    h = _chain(4)
    _heir, info = h.writeback(g, ref)
    assert info["kind"] in ("regulatory", "coding")


def test_writeback_is_a_deterministic_function_of_the_chain():
    """**链决定基因组**：同一个出生基因组 + 同一条链 ⇒ 同一个结果。"""
    g, ref, _ = _fixture()
    a = _chain(4).writeback(g, ref)[0]
    b = _chain(4).writeback(g, ref)[0]
    assert a.homolog_a.plus == b.homolog_a.plus
    assert a.homolog_b.plus == b.homolog_b.plus


def test_replay_agrees_with_incremental_writeback():
    g, ref, _ = _fixture()
    h = _chain(8)
    inc = g
    for n in range(1, len(h.records) + 1):
        sub = HistoryAxis()
        sub.records = h.records[:n]
        # **新口径（2026-11-20）**：写回按**生活纪元**排程，不再按记录数。
        # 无事件时两者相等；带事件时只有 n_life 是对的。
        sub.n_life = n
        inc = sub.writeback(inc, ref)[0]
    assert h.replay(g, ref).homolog_a.plus == inc.homolog_a.plus
    assert h.replay(g, ref).homolog_b.plus == inc.homolog_b.plus


def test_events_do_not_shift_the_writeback_schedule():
    """**回归（2026-11-20）**：`constitution` 事件插进链后，写回排程不得被带偏。

    旧实现用 `len(records) % every` 做闸门，事件一插就永远不开 —— 而重放器照常写回，
    于是 L-1/L-2 假红（两人世界臂实测）。新实现按 `n_life`：事件不计数。
    """
    g, ref, _ = _fixture()
    h = HistoryAxis()
    h.mark_event("constitution", reason="start")
    inc = g
    for i in range(8):
        h.append({"D": 1.0 + i * 0.1, "S": 2.0, "Q": -0.01, "C": 40.0, "T": 0.1})
        inc = h.writeback(inc, ref)[0]  # 主环每纪元调用，由 n_life 决定是否真的写回
        if i == 3:
            h.mark_event("constitution", reason="mid")
    assert h.n_life == 8 and len(h.records) == 10
    want = h.replay(g, ref)
    assert want.homolog_a.plus == inc.homolog_a.plus
    assert want.homolog_b.plus == inc.homolog_b.plus


def test_verify_genome_catches_an_out_of_chain_edit():
    """**链不可改写**的延伸：改了基因组不改链，会被重放抓出来。"""
    g, ref, _ = _fixture()
    h = _chain(4)
    heir = h.writeback(g, ref)[0]
    assert h.verify_genome(g, heir, ref)[0] is True
    ok, why = h.verify_genome(g, g, ref)
    assert ok is False and "链外改动" in why


def test_writeback_is_one_way_only():
    """**反向通道不存在**：链没有从基因组读回任何东西的接口。"""
    for forbidden in ("readback", "from_genome", "import_genome", "load_genome"):
        assert not hasattr(HistoryAxis, forbidden)
    # 追加只会让 `records` 变长，没有任何删除/改写接口
    for forbidden in ("delete", "remove", "rewrite", "pop", "set_record"):
        assert not hasattr(HistoryAxis, forbidden)


# --------------------------------------------------------------------------- #
# 世系：不同基因组是**进化**，不是换物种
# --------------------------------------------------------------------------- #
def test_lineage_pointer_is_the_parent_head():
    parent = _chain(3)
    child = HistoryAxis(parent_head=parent.head)
    child.append({"D": 9.0})
    assert child.parent_head == parent.head
    assert child.verify(), "子代的链必须能自检"


def test_root_individual_uses_the_genesis_marker():
    h = HistoryAxis()
    assert h.parent_head == "A" * 16
    h.append({"D": 1.0})
    assert h.verify()


def test_claiming_the_wrong_ancestor_is_detected():
    parent = _chain(2)
    impostor = HistoryAxis(parent_head="C" * 16)
    impostor.records = list(parent.records)
    assert impostor.verify() is False, "认错祖先必须被哈希链抓住"


def test_a_constant_change_keeps_the_species():
    """**改一个 C_* 常数 = 基因型不同，同一个物种。**"""
    from scripts import genome_vault as vault
    from scripts.genome_codec import Genome, default_layout, species_barcode

    seeds = {"net": 5}
    layout = default_layout(
        vault.CONSTANTS,
        seeds,
        int_constants={"N", "L", "DEG", "RAD", "V", "K_pools", "field_radius", "refractory"},
    )
    lo = dict(vault.CONSTANTS)
    lo.update(seeds)
    hi = dict(lo)
    hi["field_radius"] = 4 if vault.CONSTANTS["field_radius"] == 12 else 12
    a, b = Genome.build(lo, layout), Genome.build(hi, layout)
    assert a.homolog_a.plus != b.homolog_a.plus, "基因组必须不同"
    assert species_barcode(a.homolog_a.plus, layout) == species_barcode(b.homolog_a.plus, layout), (
        "**不同基因组、同一个物种** —— 这是进化，不是换物种"
    )


def test_every_mark_event_kind_in_the_codebase_is_whitelisted():
    """**回归（2026-11-28）**：调用点用了、白名单没登记 ⇒ 触发那一刻才抛 ValueError。

    已经因此死过两次（S7_D193 的 `restart_requested`、SURVIVE_2000b 的
    `survival_override`）。这里直接扫源码：把 `mark_event("…")` 里的字面量逐个喂给
    `mark_event`，任何一个抛 ValueError 就红。
    """
    import pathlib
    import re

    root = pathlib.Path(__file__).resolve().parents[1]
    kinds: set[str] = set()
    for f in (root / "scripts").glob("*.py"):
        txt = f.read_text(encoding="utf-8")
        kinds |= set(re.findall(r'mark_event\(\s*"([a-z_]+)"', txt))
    assert kinds, "没扫到任何 mark_event 调用点——扫描本身坏了"
    for k in sorted(kinds):
        h = HistoryAxis()
        h.mark_event(k, reason="guard")
        assert h.events and h.events[-1]["kind"] == k
