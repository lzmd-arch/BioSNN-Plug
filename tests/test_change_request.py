"""改动申请的守卫（2026-11-20）。

用户：「她对我们电脑发起的改动，审计后可以允许。」
守四件事：
1. 根内自动放行、根外必须人批；
2. 带网络工具的执行**直接拒**（L-4），不是"待人批"；
3. 像凭据的内容直接拒（L-5）；
4. 应用前有备份、回滚能拿回原样（用 git 之外的第三份比对——备份本身）。
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import change_request as cr  # noqa: E402


def _req(**kw):
    base = {"kind": "write", "target": "", "content": "", "old": "", "new": "", "command": ""}
    base.update(kw)
    return base


def test_write_inside_root_is_auto_applied_and_revertible(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    queue = tmp_path / "q"
    target = root / "note.txt"
    req = cr.propose(queue, _req(target=str(target), content="hello\n"))
    req = cr.apply(queue, req["id"], root)
    assert req["status"] == "applied", req
    assert target.read_text(encoding="utf-8") == "hello\n"
    req = cr.revert(queue, req["id"])
    assert req["status"] == "reverted"
    assert not target.exists()


def test_write_outside_root_needs_human(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    queue = tmp_path / "q"
    target = tmp_path / "elsewhere.txt"
    req = cr.propose(queue, _req(target=str(target), content="x"))
    req = cr.apply(queue, req["id"], root)
    assert req["status"] == "needs_human"
    assert not target.exists()
    # 人批之后才落盘
    req = cr.apply(queue, req["id"], root, human=True)
    assert req["status"] == "applied"
    assert target.exists()


def test_exec_with_network_tool_is_rejected(tmp_path):
    queue = tmp_path / "q"
    req = cr.propose(queue, _req(kind="exec", command="curl http://example.com"))
    req = cr.apply(queue, req["id"], tmp_path / "root", human=True)
    assert req["status"] == "rejected"


def test_secret_like_content_is_rejected(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    queue = tmp_path / "q"
    req = cr.propose(queue, _req(target=str(root / "k.txt"), content="sk-abcdefgh12345678"))
    req = cr.apply(queue, req["id"], root)
    assert req["status"] == "rejected"


def test_patch_with_missing_old_is_rejected(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    target = root / "a.txt"
    target.write_text("alpha\n", encoding="utf-8")
    queue = tmp_path / "q"
    req = cr.propose(queue, _req(kind="patch", target=str(target), old="beta", new="gamma"))
    req = cr.apply(queue, req["id"], root)
    assert req["status"] == "rejected"
    assert target.read_text(encoding="utf-8") == "alpha\n"


def test_patch_applies_and_backup_matches_original(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    target = root / "a.txt"
    target.write_text("alpha\n", encoding="utf-8")
    queue = tmp_path / "q"
    req = cr.propose(queue, _req(kind="patch", target=str(target), old="alpha", new="beta"))
    req = cr.apply(queue, req["id"], root)
    assert req["status"] == "applied"
    assert target.read_text(encoding="utf-8") == "beta\n"
    backup = pathlib.Path(req["backup"])
    assert backup.read_text(encoding="utf-8") == "alpha\n"  # 第三份：备份
