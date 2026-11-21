"""ED-0/1/2：结束标记的许可、安全阀与撤回（预注册 prereg-end-mark-v1.md）。"""

from __future__ import annotations

import pathlib

from scripts.end_mark import DELIBERATION, evaluate, permission


def _ok():
    return permission(
        telomere_frac=0.01, e_now=0.9, e_streak=0, dialog_sep=1.005, sep_streak=25
    )


def _healthy():
    return permission(
        telomere_frac=0.9, e_now=0.9, e_streak=0, dialog_sep=1.05, sep_streak=25
    )


def _marks(tmp: pathlib.Path, epoch: int = 0) -> list[dict]:
    d = tmp / "end"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{epoch}.json").write_text(
        '{"epoch": %d, "reason": "test", "evidence": {}}' % epoch, encoding="utf-8"
    )
    return [
        {"_name": f"{epoch}.json", "_path": str(d / f"{epoch}.json"), "epoch": epoch}
    ]


def test_ed0_honored_when_permitted_and_aged(tmp_path):
    marks = _marks(tmp_path)
    st: dict = {}
    log1, honor1 = evaluate(marks, now=0, ok_now=_ok(), state=st)
    assert honor1 is None and not log1  # 写入当纪元：只有 pending
    log2, honor2 = evaluate(marks, now=DELIBERATION, ok_now=_ok(), state=st)
    assert honor2 == "0.json"
    assert log2[0]["status"] == "honored"


def test_ed1_healthy_mark_is_not_honored(tmp_path):
    """健康期写的标记**当场作废**（比"等 20 纪元再作废"更安全）。"""
    marks = _marks(tmp_path)
    st: dict = {}
    log, honor = evaluate(marks, now=0, ok_now=_healthy(), state=st)
    assert honor is None
    assert log and log[0]["status"] == "expired"
    # 之后再怎么等也不会被执行
    _log2, honor2 = evaluate(marks, now=DELIBERATION + 5, ok_now=_healthy(), state=st)
    assert honor2 is None


def test_ed2_revoked_within_window(tmp_path):
    marks = _marks(tmp_path)
    st: dict = {}
    evaluate(marks, now=0, ok_now=_ok(), state=st)
    rev = {"_name": "revoke-1.json", "_path": "x", "epoch": 1, "revokes": "0.json"}
    log, honor = evaluate(marks + [rev], now=5, ok_now=_ok(), state=st)
    assert honor is None
    assert any(e["status"] == "revoked" for e in log)


def test_ed2b_permission_lost_expires(tmp_path):
    marks = _marks(tmp_path)
    st: dict = {}
    evaluate(marks, now=0, ok_now=_ok(), state=st)
    log, honor = evaluate(marks, now=DELIBERATION, ok_now=_healthy(), state=st)
    assert honor is None
    assert log[0]["status"] == "expired"
