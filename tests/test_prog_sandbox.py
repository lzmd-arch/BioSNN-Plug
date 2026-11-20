"""进程笼子：能跑、能杀、能吃住内存（2026-11-21）。"""

from __future__ import annotations

import sys

import pytest

from scripts.prog_sandbox import run

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="作业对象是 Windows 的")


def test_runs_and_captures_output(tmp_path):
    r = run('python -c "print(6*7)"', cwd=tmp_path, timeout_s=30)
    assert r["status"] == "ok"
    assert r["rc"] == 0
    assert "42" in r["out"]
    assert r["sandboxed"] is True


def test_timeout_kills_the_tree(tmp_path):
    r = run('python -c "import time;time.sleep(30)"', cwd=tmp_path, timeout_s=1.2)
    assert r["status"] == "timeout"
    assert r["wall_s"] < 20


def test_memory_limit_is_enforced(tmp_path):
    r = run(
        'python -c "a=bytearray(800*1024*1024);print(len(a))"',
        cwd=tmp_path,
        timeout_s=60,
        mem_mb=256,
    )
    assert r["sandboxed"] is True
    assert r["rc"] != 0 or r["status"] == "timeout"


def test_minimal_environment_does_not_leak(tmp_path):
    # 我们自己设一个变量，子进程里不该看见
    import os

    os.environ["AXO_TEST_SECRET_XYZ"] = "leak-me"
    try:
        r = run(
            "python -c \"import os;print(os.environ.get('AXO_TEST_SECRET_XYZ','absent'))\"",
            cwd=tmp_path,
            timeout_s=30,
        )
    finally:
        os.environ.pop("AXO_TEST_SECRET_XYZ", None)
    assert "absent" in r["out"]
