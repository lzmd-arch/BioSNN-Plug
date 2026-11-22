"""阅读选择的三条保证：确定性、未读过的优先、读完会推进并且熟悉度上升。"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from scripts.library_read import choose, load, update


def _lib(tmp: pathlib.Path) -> pathlib.Path:
    cat = {
        "books": [{"id": "a", "chars": 500}, {"id": "b", "chars": 500}],
        "written": [],
    }
    (tmp / "catalog.json").write_text(json.dumps(cat), encoding="utf-8")
    return tmp


def test_deterministic(tmp_path):
    root = _lib(tmp_path)
    a = choose(root, 10)
    b = choose(root, 10)
    assert a == b


def test_unread_book_goes_first_then_rotates(tmp_path):
    root = _lib(tmp_path)
    first = choose(root, 10)
    assert first["id"] in {"a", "b"}
    update(root, first["id"], 10, sep=0.0)
    second = choose(root, 11)
    assert second["id"] != first["id"]  # 另一本还没读过 ⇒ 分更高


def test_update_advances_and_raises_familiarity(tmp_path):
    root = _lib(tmp_path)
    c0 = choose(root, 5)
    st0 = load(root)
    update(root, c0["id"], 5, sep=3.0)
    st1 = load(root)
    assert st0.get("books", {}).get(c0["id"]) is None
    assert st1["books"][c0["id"]]["offset"] > 0
    assert st1["books"][c0["id"]]["familiarity"] > 0.1
