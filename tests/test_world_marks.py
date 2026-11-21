"""会回响的标记：写、按纪元排序、读回成一句话（prereg-world-marks-v1.md）。"""

from __future__ import annotations

from scripts import world_marks as wm


def test_write_and_latest(tmp_path):
    for ep in (10, 0, 5):
        wm.write(tmp_path, ep, D=1.0 + ep / 100, state="中间")
    rows = wm.latest(tmp_path, n=2)
    assert [r["epoch"] for r in rows] == [5, 10]  # 按纪元排序，取最后两条


def test_read_text_is_nonempty_and_mentions_d(tmp_path):
    wm.write(tmp_path, 3, D=2.5, state="不息")
    txt = wm.read_text(tmp_path, n=1)
    assert "2.5" in txt and "不息" in txt


def test_read_text_empty_when_no_marks(tmp_path):
    assert wm.read_text(tmp_path) == ""


def test_own_symbols_is_her_state_not_our_sentence(tmp_path):
    """自由书写：内容是她的读数量化，读回时不加我们的形容词。"""
    from scripts.world_marks import own_symbols

    sym = own_symbols([0.0, 0.5, 1.5, 3.0], scale=3.0)
    assert len(sym) == 4 and all(c in "0123456789abcdef" for c in sym)
    wm.write(tmp_path, 7, D=1.5, own=sym)
    txt = wm.read_text(tmp_path, n=1)
    assert txt == f"她写过 {sym}"


def test_own_symbols_clamps_and_handles_nan():
    from scripts.world_marks import own_symbols

    assert own_symbols([-5.0, 99.0], scale=1.0) == "0f"
    assert own_symbols([float("nan")], scale=1.0) == "0"
