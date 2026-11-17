"""量子史轴的守卫：**碱基编码无损、追加链不可篡改、拓扑签名有分辨力**。"""

from __future__ import annotations

from scripts.genome_history import (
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
def test_telomere_wears_monotonically():
    from scripts.genome_history import Telomere

    t = Telomere(10.0)
    seen = [t.remaining]
    for _ in range(5):
        t.wear()
        seen.append(t.remaining)
    assert seen == sorted(seen, reverse=True)
    assert seen[0] == 10.0 and seen[-1] == 5.0


def test_telomerase_restores_but_never_past_start():
    from scripts.genome_history import Telomere

    t = Telomere(10.0)
    t.wear(4.0)
    t.wear(telomerase=100.0)
    assert t.remaining == 10.0, "端粒酶不能把端粒延长到起点以上"


def test_telomere_identity_needs_both_ends():
    """**个体身份 = (起点, 当前)** —— 单看任一个都不足以定个体。"""
    from scripts.genome_history import Telomere

    a = Telomere(10.0)
    b = Telomere(10.0)
    for _ in range(3):
        a.wear()
    assert a.identity()[0] == b.identity()[0]  # 起点相同（同基因组）
    assert a.identity() != b.identity()  # 当前不同 ⇒ 不同个体
    for _ in range(10):  # b 磨满 10 次 ⇒ 耗尽
        b.wear()
    assert b.expired and not a.expired


def test_history_records_telomere_each_epoch():
    """每条记录自带"活了多久"——这就是历史在碱基里的位置。"""
    h = HistoryAxis(telomere_t0=5.0)
    for _ in range(3):
        h.append(VALS)
    got = [decode_record(b)["telomere"] for b in h.records]
    assert got == [4.0, 3.0, 2.0]
    assert h.verify()


def test_same_genome_different_history_is_distinguishable():
    """同基因组、不同经历 ⇒ 端粒不同 ⇒ **可区分**。这是个体差异的定义。"""
    a, b = HistoryAxis(telomere_t0=100.0), HistoryAxis(telomere_t0=100.0)
    for _ in range(7):
        a.append(VALS)
    for _ in range(3):
        b.append(VALS)
    assert a.telomere.identity() != b.telomere.identity()
