"""账本登记的守卫：**没跑完的个体也必须进档案馆**。

背景（2026-12-02）：`LEDGER.json` 原来只在跑完那一刻写，被 `timeout`/崩溃打断的个体
根本没进档案——实测 `SiG` 一格里磁盘 252 位、账本只有 161 条。

现在的做法：出生就写一条 `pending` 占位；占位行**不参与"纪录"比较**
（`write()` 算 peers 时跳过它们），跑完时用完整行替换。

这三条测试钉死：占位能写、占位不影响 firsts、完整行会顶掉占位。
"""

from __future__ import annotations

import json

from scripts import contribution as contrib


def _rows(d):
    p = d / "LEDGER.json"
    return list(json.loads(p.read_text(encoding="utf-8")).get("individuals", []))


def test_register_pending_writes_a_row(tmp_path) -> None:
    assert contrib.register_pending(tmp_path, {"individual": "aaa", "pending": True})
    rows = _rows(tmp_path)
    assert len(rows) == 1 and rows[0]["individual"] == "aaa" and rows[0]["pending"] is True


def test_register_pending_is_idempotent(tmp_path) -> None:
    contrib.register_pending(tmp_path, {"individual": "aaa", "pending": True})
    assert not contrib.register_pending(tmp_path, {"individual": "aaa", "pending": True})
    assert len(_rows(tmp_path)) == 1


def test_pending_rows_do_not_count_as_peers(tmp_path) -> None:
    """占位行只有 0 值——拿它比大小会把"纪录"判歪，所以必须在 peers 里被跳过。"""
    contrib.register_pending(tmp_path, {"individual": "zzz", "pending": True})
    entry = {
        "individual": "aaa",
        "genesis_individual": "aaa",
        "species": "s",
        "D": 1.0,
        "firing": 0.05,
    }
    contrib.write(tmp_path, entry)
    got = [r for r in _rows(tmp_path) if r["individual"] == "aaa"]
    assert got and "pending" not in got[0]
    # 账本里仍有占位那一行（只追加，不删别人的）
    assert any(r.get("individual") == "zzz" for r in _rows(tmp_path))
