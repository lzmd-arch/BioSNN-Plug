"""AST 沙箱的守卫（L4）：能算，但不能逃（2026-11-21）。"""

from __future__ import annotations

import pytest

from scripts.ast_sandbox import SandboxError, compile_expr, digest

torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

ENV = {
    "v": torch.tensor([1.0, -2.0, 0.0]),
    "cur": torch.tensor([0.5, 0.5, 0.5]),
    "drive": torch.tensor([0.5, 0.5, 0.5]),
    "z": torch.tensor([1.0, 0.0, 1.0]),
    "t": 3.0,
    "theta": 0.5,
    "dt": 1.0,
}


@pytest.mark.parametrize(
    "expr",
    [
        "0.2*tanh(v)",
        "v*v*0.1 - 0.3",
        "tanh(cur)**2",
        "clip(v, -1.0, 1.0)",
        "v if t < 1 else -v",
        "tanh(v) + 0.01*cur*cur - 0.3",
        "min(v, 0.0) + max(v, 0.0)",
        "abs(v) + sign(v)",
    ],
)
def test_accepts_safe_expressions(expr: str) -> None:
    f = compile_expr(expr)
    out = f(ENV)
    assert out is not None


def test_matches_plain_python_on_tensors() -> None:
    v = ENV["v"]
    cur = ENV["cur"]
    f = compile_expr("0.2*tanh(v) + 0.01*cur*cur - 0.3")
    want = 0.2 * torch.tanh(v) + 0.01 * cur * cur - 0.3
    assert torch.allclose(f(ENV), want)


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('calc')",
        "eval('1+1')",
        "open('x','w')",
        "(1).__class__.__bases__",
        "v.__class__",
        "v[0]",
        "[x for x in (1, 2)]",
        "{1: 2}",
        "(1, 2)",
        "lambda: 1",
        "'a'*3",
        "b'x'",
        "f'{v}'",
        "globals()",
        "__builtins__",
        "None",
        "True",
        "not v",
    ],
)
def test_rejects_escapes(expr: str) -> None:
    with pytest.raises(SandboxError):
        compile_expr(expr)


def test_budget_is_enforced() -> None:
    with pytest.raises(SandboxError):
        compile_expr("1" + "+1" * 200)
    with pytest.raises(SandboxError):
        compile_expr("tanh(" * 20 + "v" + ")" * 20)
    with pytest.raises(SandboxError):
        compile_expr("1" * 600)


def test_digest_is_stable_and_short() -> None:
    assert digest("0.2*tanh(v)") == digest("0.2*tanh(v)")
    assert digest("0.2*tanh(v)") != digest("0.3*tanh(v)")
    assert len(digest("x")) == 16


def test_name_whitelist_is_not_a_backdoor() -> None:
    for name in ("globals", "locals", "vars", "dir", "getattr", "type", "object"):
        with pytest.raises(SandboxError):
            compile_expr(f"{name}")
