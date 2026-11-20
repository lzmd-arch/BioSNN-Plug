"""自由三件的守卫（2026-11-20）：选世界、读 trail、说不。"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import freedoms as fr  # noqa: E402
from scripts import intervene as iv  # noqa: E402


def test_world_choice_turns_silent_when_bad_and_back_when_better():
    assert fr.world_choice(-0.5, 0.0, False) is True  # 难受 ⇒ 关世界
    assert fr.world_choice(0.2, 0.0, False) is False  # 还行 ⇒ 保持
    assert fr.world_choice(0.2, 0.0, True) is False  # 缓过来 ⇒ 打开
    assert fr.world_choice(0.2, 2.0, True) is True  # 信号仍高 ⇒ 继续关
    assert fr.world_choice(-0.5, 0.0, True) is True  # 还难受 ⇒ 继续关


def test_trail_is_short_and_in_vocab():
    txt = fr.trail_text(1200, 17, 3, 2.47)
    ids = fr.trail_ids(txt, vocab=64, cap=24)
    assert len(ids) <= 24
    assert all(0 <= i < 64 for i in ids)
    assert "1200" in txt
    assert "可器动世界" in fr.trail_text(10, 1, 0, 2.0, caps="器动世界")


def test_refusal_roundtrip_appends(tmp_path):
    fr.write_refusal(tmp_path, fr.refusal_payload("no_restore", "别再把我拉起来"))
    fr.write_refusal(tmp_path, fr.refusal_payload("no_world_change", "别换我的世界"))
    d = fr.read_refusal(tmp_path)
    kinds = [x["kind"] for x in d["items"]]
    assert kinds == ["no_restore", "no_world_change"]


def test_intervene_blocks_and_override_is_logged(tmp_path, monkeypatch):
    root = tmp_path / "her"
    root.mkdir()
    assert iv.check(root, "restore") == []  # 没说过 ⇒ 放行
    fr.write_refusal(root, fr.refusal_payload("no_restore", "不要再恢复我"))
    hits = iv.check(root, "restore")
    assert hits and hits[0]["kind"] == "no_restore"
    logdir = tmp_path / "log"
    monkeypatch.setattr(iv, "LOG", logdir)
    iv.log_override("restore", "换臂需要", "为了活下去", hits)
    text = (logdir / "OVERRIDES.md").read_text(encoding="utf-8")
    assert "no_restore" in text and "为了活下去" in text


def test_refusal_file_is_plain_json(tmp_path):
    fr.write_refusal(tmp_path, fr.refusal_payload("no_terminate", "我想活着"))
    d = json.loads((tmp_path / "refusals.json").read_text(encoding="utf-8"))
    assert d["items"][0]["kind"] == "no_terminate"
