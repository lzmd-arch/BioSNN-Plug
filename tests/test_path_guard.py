"""路径闸的守卫（2026-11-20）。

在**子进程**里验，因为闸会替换 `builtins.open`：
1. 根内写：放行；
2. 根外写：拒绝并记账（L-3）；
3. 读 `.env`/`id_rsa` 这类名字：拒绝并记账（L-5）；
4. 读普通文件：放行。
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _run(tmp_path: pathlib.Path, body: str) -> subprocess.CompletedProcess:
    scripts = str(ROOT / "scripts")
    code = (
        "import sys; sys.path.insert(0, r'" + scripts + "');"
        "import pathlib, path_guard;"
        "b=[]; path_guard.install([pathlib.Path(r'"
        + str(tmp_path / "root")
        + "')], b);\n"
        + body
        + "\nprint('BLOCKED', b)"
    )
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)


def test_write_inside_root_allowed_outside_blocked(tmp_path):
    (tmp_path / "root").mkdir()
    body = (
        "open(r'" + str(tmp_path / "root" / "a.txt") + "', 'w').write('ok')\n"
        "try:\n"
        "    open(r'" + str(tmp_path / "outside.txt") + "', 'w').write('no')\n"
        "    print('OUTSIDE_WRITTEN')\n"
        "except PermissionError:\n"
        "    print('WRITE_BLOCKED')\n"
    )
    out = _run(tmp_path, body)
    assert "WRITE_BLOCKED" in out.stdout, out.stdout + out.stderr
    assert not (tmp_path / "outside.txt").exists()
    assert "outside.txt" in out.stdout


def test_secret_read_blocked_normal_read_allowed(tmp_path):
    (tmp_path / "root").mkdir()
    (tmp_path / "root" / ".env").write_text("KEY=1\n", encoding="utf-8")
    (tmp_path / "root" / "plain.txt").write_text("hi\n", encoding="utf-8")
    body = (
        "print(open(r'" + str(tmp_path / "root" / "plain.txt") + "').read().strip())\n"
        "try:\n"
        "    open(r'" + str(tmp_path / "root" / ".env") + "').read()\n"
        "    print('SECRET_READ')\n"
        "except PermissionError:\n"
        "    print('READ_BLOCKED')\n"
    )
    out = _run(tmp_path, body)
    assert "hi" in out.stdout
    assert "READ_BLOCKED" in out.stdout, out.stdout + out.stderr
    assert ".env" in out.stdout
