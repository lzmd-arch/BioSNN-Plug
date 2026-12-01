"""`law` 字节码与参考求值必须**逐位相同**（2026-11-30）。

这是进 GPU 内核之前的那道门：字节码走的是一条新代码路径，只要发射器把操作数顺序、
结合性、常量折叠口径、三元的惰性搞错，这里就会红。两侧的数值库都是 torch，
所以位型必须完全一致——不是"差不多"。

判据来自 `scripts/law_parity.py`；本文件只是把它钉进 CI。
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

from scripts.law_bytecode import UnsupportedError, compile_law  # noqa: E402
from scripts.law_parity import HAND, MUST_REJECT, compare, make_env, random_exprs  # noqa: E402

#: 幂与取模：内核现在也支持了（常量指数走 torch 的专用快路）
POW_MOD = ("v**2*0.1", "v**3*0.01", "(v % 1.0)*0.1", "v**2.5*0.1", "v**-1.0*0.1")


@pytest.mark.parametrize("text", HAND)
def test_hand_bit_exact(text: str) -> None:
    for seed in (12345, 1, 2, 3):
        ok, why = compare(text, make_env(seed))
        assert ok, f"{text}: {why}"


@pytest.mark.parametrize("text", MUST_REJECT)
def test_hazardous_constructs_are_rejected(text: str) -> None:
    with pytest.raises((UnsupportedError, ValueError)):
        compile_law(text)


def test_random_bit_exact() -> None:
    env = make_env(12345)
    bad = []
    for text in random_exprs(300, seed=0):
        ok, why = compare(text, env)
        if not ok:
            bad.append(f"{text} :: {why}")
    assert not bad, "\n".join(bad[:10])


def test_kernel_ready_includes_pow_and_mod() -> None:
    for text in POW_MOD:
        ok, why = compile_law(text).kernel_ready()
        assert ok, f"{text}: {why}"
    ok, why = compile_law("(-0.2)*(-0.5*relu(v))").kernel_ready()
    assert ok, why


def test_constant_exponent_uses_the_fast_path() -> None:
    """`v**2` 必须编成 `POW_K`（内核里走 `x*x`），不能落到一般 `powf`。

    torch 的 `pow_tensor_scalar` 对 2 / 3 / 0.5 / -0.5 / -1 / -2 有专用快路，
    走的不是 `powf`；对不上就差 1 ulp。
    """
    from scripts.law_bytecode import OP_POW_K

    prog = compile_law("v**2")
    assert OP_POW_K in prog.ops_used()
    assert prog.consts[-1] == 2.0
    # 指数是运行时量时退回一般 powf
    prog2 = compile_law("v**cur")
    assert OP_POW_K not in prog2.ops_used()


def test_scalar_subtree_is_hoisted_not_folded_in_f32() -> None:
    """含 `t` 的纯标量子树要**整棵交主机**，不能在 f32 里逐 op 算。

    `t / -0.4142` 在参考侧是 Python 的 f64 除法；若我们把常量先压成 f32，
    末位会差 1 ulp（这是随机对拍里最先炸的一类）。
    """
    prog = compile_law("(t / -0.4142)*0.1*v")
    assert prog.scalar_srcs, "应当有标量槽"
    assert any("t /" in s or "-0.4142" in s for s in prog.scalar_srcs)


def test_reference_raising_scalar_slot_is_rejected() -> None:
    """参考侧每步都抛异常的式子，内核复现不了"这一步什么都不做" ⇒ 拒收。"""
    with pytest.raises(UnsupportedError):
        compile_law("0.1*(t/0.0)*v")
