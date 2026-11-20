"""升格网络仪器的守卫（2026-11-20）。

守三件事：
1. 太短的档案**不许**算权重（不补造）；
2. `W` 的定义就是 `self_fraction × 中位 D × 稳定度`，改动会让 ASC 的判据失效；
3. 世系选亲代只从"有权重"的池里选，池空时退回顺序继承（默认行为不变）。
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ascension import weight, weight_of_archive  # noqa: E402
from scripts.long_lineage import _pick_parent  # noqa: E402


def _arc(path: pathlib.Path, n: int, d: float = 3.0, sf: float = 1.0) -> pathlib.Path:
    q = [{"epoch": i, "D": d, "self_fraction": sf} for i in range(n)]
    path.write_text(json.dumps({"quantities": q}), encoding="utf-8")
    return path


def test_short_archive_has_no_weight(tmp_path):
    assert weight([{"epoch": i, "D": 3.0} for i in range(39)]) is None
    assert weight_of_archive(_arc(tmp_path / "short.json", 39)) is None


def test_weight_is_fraction_times_median_times_stability(tmp_path):
    w, parts = weight([{"epoch": i, "D": 3.0, "self_fraction": 0.5} for i in range(40)])
    # D 恒定 ⇒ 稳定度 1、中位 3，W = 0.5 × 3 × 1
    assert abs(parts["stability"] - 1.0) < 1e-12
    assert abs(w - 1.5) < 1e-12


def test_missing_self_fraction_is_flagged_not_defaulted():
    w, parts = weight([{"epoch": i, "D": 3.0} for i in range(40)])
    # 缺字段 ⇒ W_core = 3 × 1，且 sf_n = 0（读者能看见"这一项没测"）
    assert parts["sf_n"] == 0
    assert abs(w - 3.0) < 1e-12


def test_weight_recovers_self_fraction(tmp_path):
    hi = weight([{"epoch": i, "D": 4.0, "self_fraction": 1.0} for i in range(120)])[0]
    lo = weight([{"epoch": i, "D": 4.0, "self_fraction": 0.6} for i in range(120)])[0]
    assert hi > lo


def test_pick_parent_skips_unweighted_and_falls_back():
    pool = [
        {"idx": 0, "arc": "a", "w": 1.0},
        {"idx": 1, "arc": "b", "w": 3.0},
        {"idx": 2, "arc": "c", "w": None},
    ]
    arc, note = _pick_parent(pool, "seq")
    assert arc == "b" and "L001" in note
    assert _pick_parent([], "seq")[0] == "seq"
    assert _pick_parent([{"idx": 0, "arc": "a", "w": None}], "seq")[0] == "seq"


def test_demotion_excludes_branch_until_expiry():
    pool = [
        {"idx": 0, "arc": "a", "w": 1.0, "sens": 1.0},
        {"idx": 1, "arc": "b", "w": 3.0, "sens": 1.0},
    ]
    assert _pick_parent(pool, "seq", None, 0)[0] == "b"
    assert _pick_parent(pool, "seq", {1: 10}, 5)[0] == "a"  # 降级期内跳过
    assert _pick_parent(pool, "seq", {1: 10}, 11)[0] == "b"  # 到期恢复
