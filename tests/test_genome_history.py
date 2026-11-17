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
