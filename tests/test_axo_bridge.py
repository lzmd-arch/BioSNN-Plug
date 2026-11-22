"""信件桥：投递、按水位只读一次、她的话可追加可回读。"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from scripts.axo_bridge import read_inbox, say, send, tail_outbox, to_tokens


def test_send_and_read_once(tmp_path):
    a = send("你好", tmp_path, who="human")
    assert a.exists()
    msgs, top = read_inbox(tmp_path)
    assert len(msgs) == 1 and msgs[0]["text"] == "你好"
    again, top2 = read_inbox(tmp_path, after_ts=top)
    assert again == [] and top2 == top  # 水位之后不再重复读


def test_say_appends_and_tail(tmp_path):
    say(tmp_path, "第一句", epoch=1)
    say(tmp_path, "第二句", epoch=2)
    rows = tail_outbox(tmp_path, n=5)
    assert [r["text"] for r in rows] == ["第一句", "第二句"]
    assert rows[1]["epoch"] == 2


def test_to_tokens_is_bounded():
    ids = to_tokens("天地玄黄" * 100, vocab=64, cap=10)
    assert len(ids) == 10 and all(0 <= i < 64 for i in ids)
