"""L4/L5 的接线：方程能进动力学、宿主申请能被审计执行（2026-11-21）。"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

from scripts.ast_sandbox import compile_expr  # noqa: E402
from scripts.change_request import audit, propose  # noqa: E402
from scripts.m6_pools import run_spont  # noqa: E402


def _kw() -> dict:
    return {
        "alpha": 0.5,
        "hist_seed": 0,
        "scale": 1.0,
        "p": 0.02,
        "dev": "cpu",
        "t_hist": 4,
        "t_spont": 4,
    }


def test_law_expr_none_is_bit_identical_to_old_path() -> None:
    a = run_spont(3, **_kw())
    b = run_spont(3, **_kw(), law_expr=None, law_expr_stats={})
    assert torch.equal(a[0], b[0])


def test_law_expr_changes_dynamics_and_is_counted() -> None:
    stats: dict = {}
    a = run_spont(3, **_kw())
    b = run_spont(3, **_kw(), law_expr=compile_expr("0.5*tanh(v)"), law_expr_stats=stats)
    assert not torch.equal(a[0], b[0])
    assert stats.get("ok", 0) > 0
    assert stats.get("fail", 0) == 0


def test_a_broken_expression_does_not_kill_the_run() -> None:
    stats: dict = {}
    # `min` 少给一个参数：编译期合法，运行期 TypeError ⇒ 计数 +1，但不炸。
    out = run_spont(3, **_kw(), law_expr=compile_expr("min(v)"), law_expr_stats=stats)
    assert out[0].shape[0] == 32
    assert stats.get("fail", 0) > 0


def test_host_request_inside_root_is_auto_applied(tmp_path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    q = root / "queue"
    req = propose(
        q,
        {"kind": "write", "target": str(root / "note.md"), "content": "hi", "rationale": "test"},
    )
    status, _why = audit(req, root)
    assert status == "apply"


def test_host_request_outside_root_needs_human(tmp_path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    q = tmp_path / "q"
    req = propose(q, {"kind": "write", "target": str(tmp_path / "elsewhere.md"), "content": "x"})
    status, _why = audit(req, root)
    assert status == "needs_human"


def test_host_request_with_secret_is_rejected(tmp_path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    q = tmp_path / "q"
    req = propose(
        q,
        {"kind": "write", "target": str(root / "x.md"), "content": "sk-ABCDEFGH12345678"},
    )
    status, _why = audit(req, root)
    assert status == "rejected"


def test_queue_file_shape_is_json(tmp_path) -> None:
    q = tmp_path / "q"
    req = propose(q, {"kind": "write", "target": str(tmp_path / "a.md"), "content": ""})
    on_disk = json.loads((q / f"{req['id']}.json").read_text(encoding="utf-8"))
    assert on_disk["status"] == "proposed"
