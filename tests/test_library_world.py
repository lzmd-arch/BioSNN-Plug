"""图书馆读入口的两条保证：确定性（同纪元同结果）与外生（不同纪元读不同段）。"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from scripts.library_world import read


def _make_lib(tmp: pathlib.Path) -> pathlib.Path:
    (tmp / "books").mkdir()
    (tmp / "written").mkdir()
    (tmp / "books" / "a.txt").write_text("天地玄黄宇宙洪荒" * 40, encoding="utf-8")
    (tmp / "books" / "b.txt").write_text("人之初性本善" * 40, encoding="utf-8")
    rows = [
        {"epoch": 0, "id": "a", "start": 0, "chars": 8},
        {"epoch": 1, "id": "b", "start": 10, "chars": 8},
    ]
    (tmp / "schedule.json").write_text(
        json.dumps({"seed": 1, "epochs": 2, "rows": rows}, ensure_ascii=False), encoding="utf-8"
    )
    return tmp


def test_deterministic_and_exogenous(tmp_path):
    root = _make_lib(tmp_path)
    t0, i0 = read(0, root, vocab=64, need=16, rows=2)
    t0b, _ = read(0, root, vocab=64, need=16, rows=2)
    t1, i1 = read(1, root, vocab=64, need=16, rows=2)
    assert t0 == t0b  # 同纪元必须逐位相同
    assert i0["id"] == "a" and i1["id"] == "b"
    assert t0 != t1
    assert len(t0) == 2 and len(t0[0]) == 16
    assert i0["bytes"] > 0 and len(i0["sha256"]) == 64
