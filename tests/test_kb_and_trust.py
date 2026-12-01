"""她的知识库与 exec 信任规则（2026-11-21）。"""

from __future__ import annotations

import os

from scripts.change_request import audit


def test_exec_inside_trust_is_auto_applied(tmp_path):
    tr = (tmp_path / "kbroot").resolve()
    tr.mkdir()
    req = {"kind": "exec", "command": f'python "{tr / "x.py"}"', "target": ""}
    status, why = audit(req, tmp_path, (tr,))
    assert status == "apply", why


def test_exec_outside_trust_needs_human(tmp_path):
    tr = (tmp_path / "kbroot").resolve()
    tr.mkdir()
    other = tmp_path / "outside" / "x.py"
    req = {"kind": "exec", "command": f'python "{other}"', "target": ""}
    status, why = audit(req, tmp_path, (tr,))
    assert status == "needs_human", why


def test_exec_with_network_tool_still_rejected(tmp_path):
    tr = (tmp_path / "kbroot").resolve()
    tr.mkdir()
    req = {"kind": "exec", "command": "curl http://example.com", "target": ""}
    status, _ = audit(req, tmp_path, (tr,))
    assert status == "rejected"


def test_exec_mixed_paths_needs_human(tmp_path):
    tr = (tmp_path / "kbroot").resolve()
    tr.mkdir()
    cmd = f'python "{tr / "a.py"}" "{tmp_path / "secret.txt"}"'
    status, why = audit({"kind": "exec", "command": cmd, "target": ""}, tmp_path, (tr,))
    assert status == "needs_human", why


def test_kb_tool_refuses_traversal(tmp_path, monkeypatch):
    import importlib

    monkeypatch.setenv("QIANSUI_KB", str(tmp_path / "kbroot"))
    import scripts.kb_tool as kbt

    importlib.reload(kbt)
    try:
        with_ok = kbt._safe("kb/a.md")
        assert str(with_ok).startswith(str((tmp_path / "kbroot").resolve()))
        # **这两条都是 Windows 专属形态**：反斜杠在 POSIX 上只是普通字符，
        # 而 `E:/../x` 在那里是一个含冒号的合法相对文件名 ——
        # `ROOT / "E:/../x"` 落在根内，本来就不该被拒。2026-12-01 在 Linux 的 CI 腿上红的。
        bads = ["../x"]
        if os.name == "nt":
            bads += [r"..\x", "E:/../x"]
        for bad in bads:
            try:
                kbt._safe(bad)
            except ValueError:
                continue
            raise AssertionError(f"没拦住：{bad}")
    finally:
        monkeypatch.delenv("QIANSUI_KB", raising=False)
        importlib.reload(kbt)


def test_kb_tool_write_then_search(tmp_path, monkeypatch, capsys):
    import importlib

    monkeypatch.setenv("QIANSUI_KB", str(tmp_path / "kbroot"))
    (tmp_path / "kbroot" / "kb").mkdir(parents=True)
    import scripts.kb_tool as kbt

    importlib.reload(kbt)
    try:
        assert kbt.cmd_write("kb/note.md", "膜电位是一种泄漏积分") == 0
        assert kbt.cmd_search("膜电位", 5) == 0
        out = capsys.readouterr().out
        assert "kb/note.md" in out
    finally:
        monkeypatch.delenv("QIANSUI_KB", raising=False)
        importlib.reload(kbt)
