# ruff: noqa: N812, C408
"""GPU 步进内核的**逐位回归**：b>1 / 复值引擎 / 椭圆局部场 / 律的路由。

这几条是 2026-11-30 那轮把 GPU 通道真正打开时建立的判据，此前只存在于仓外的一次性脚本里。
它们守的是四件**互相独立**的事：

1. **b>1**：一块一行 + 集群屏障（`cl.sync()`）。b=1 的逐位不变是回归红线。
2. **复值引擎**：她天生带 σ_ω；`w/px/py` 的状态语义有一条**必须照抄参考侧**的怪癖
   （参考路径每次调用都从零重开虚部）。
3. **椭圆局部场**：`nidx_k=133` 不是方形；内核用「行掩码 + popc」数，与参考的索引表逐位相同。
4. **律的路由**：含 `tanh` 的字典律**不能**进 GPU（CUDA 的 `tanhf` 与 CPU 不是同一实现，
   实测 16% 的输入差 1–2 ulp）；不含 tanh 的必须走 GPU 且逐位相同。

没有 CUDA 的机器上整个文件跳过——CI 不跑它，本地有卡才跑。
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import scripts.hybrid_engine as HE  # noqa: E402
import scripts.m6_pools as M  # noqa: E402
from scripts import gpu_step  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="没有 CUDA")

SEED = 613
T_SPONT = 64

BASE = dict(
    scale=0.12,
    gf=0.2,
    g_local=0.1,
    theta=0.5,
    reset=0.5,
    r=3.0,
    rho=1.0,
    decay=0.9,
    tgain=0.3,
    fat_rho=0.9,
    pown=0.3,
    pfat=0.3,
    pcross=0.1,
    f_target=0.08,
    ref_mode=0,
    t_spont=T_SPONT,
    seed=SEED,
    p_pace=0.02,
    i_pace=0.5,
    hetero_tau=0.0016,
    field_scope="all",
    eta_gain=2.0,
    conv_radius=3,
    conv_gain=-0.307,
    basin_depth=0.08,
    basins=2.0,
    glia_gain=0.2,
    glia_target=0.06,
    glia_mode=3,
    slow_frac=0.15,
    slow_tau=120.0,
    slow_bias=0.02,
    noise_sigma=0.01,
    pool_tau_kappa=0.36,
    pool_tau_target=0.08,
    _k=4,
    law={},
)

NET = M.build_pools(SEED, "cpu", 4)
N = int(NET[3].numel())
N_SLOW = round(0.15 * N)


@pytest.fixture(autouse=True)
def _gpu_backend(monkeypatch):
    """判据只在 `auto` 下有意义：`cpu` 会让两边都走 Rust，成了自比自。"""
    monkeypatch.setenv("QS_STEP_BACKEND", "auto")


def _cfg(**extra) -> dict:
    c = dict(BASE, **extra)
    c["leak"] = HE.make_leak(SEED, N, c["hetero_tau"], N_SLOW, c["slow_tau"])
    return c


def _hist(b: int, steps_in: int = 5) -> torch.Tensor:
    return torch.randint(
        0, NET[0].shape[0], (b, steps_in), generator=torch.Generator().manual_seed(7)
    )


def _assert_bitwise(ref: dict, got: dict, keys=("v", "z", "gain", "g_slow")) -> None:
    for k in ("snaps_in", "snaps_sp"):
        a, c = np.asarray(ref[k]), np.asarray(got[k])
        assert a.shape == c.shape, f"{k} 形状 {a.shape} ≠ {c.shape}"
        assert np.array_equal(a, c), f"{k} 不一致"
    for k in keys:
        a = np.asarray(ref["state"][k])
        c = np.asarray(got["state"][k])
        assert a.shape == c.shape, f"state[{k}] 形状 {a.shape} ≠ {c.shape}"
        assert np.array_equal(a.view(np.uint32), c.view(np.uint32)), f"state[{k}] 不一致"
    assert float(ref["state"]["f_run"]) == float(got["state"]["f_run"]), "f_run 不一致"


def _run_both(net, hist, cfg, monkeypatch):
    """参考侧**必须显式走 Rust 内核**，否则就成了自比自。"""
    monkeypatch.setenv("QS_STEP_BACKEND", "cpu")
    try:
        ref = HE.run_epoch(net, hist, dict(cfg))
    finally:
        monkeypatch.setenv("QS_STEP_BACKEND", "auto")
    # **走真实分派**（`hybrid_engine` 里的 `covered()`），不是直接调 `gpu_step`：
    # 这样"该回落 Rust 的必须回落"这条才真的被守住了。
    got = HE.run_epoch(net, hist, dict(cfg))
    return ref, got


@pytest.mark.parametrize("b", [1, 8])
def test_no_slow_layer_bitwise(b, monkeypatch):
    """`slow_frac=0` ⇒ `n_slow == 0`：`phi_g` 走的是「池均值求和」那一支（不是计数），
    相位 A 里那一段与有慢层时**完全不同的代码**。"""
    cfg = _cfg(slow_frac=0.0)
    hist = _hist(b)
    assert gpu_step.covered(NET, hist, cfg), gpu_step._reject(NET, hist, dict(cfg))
    ref, got = _run_both(NET, hist, cfg, monkeypatch)
    _assert_bitwise(ref, got)


@pytest.mark.parametrize("b", [1, 2, 4, 8])
def test_batch_rows_bitwise(b, monkeypatch):
    """b 块 = b 行，一块一行，集群里一起同步。b=1 是回归红线。"""
    cfg = _cfg()
    hist = _hist(b)
    assert gpu_step.covered(NET, hist, cfg), gpu_step._reject(NET, hist, dict(cfg))
    ref, got = _run_both(NET, hist, cfg, monkeypatch)
    _assert_bitwise(ref, got)


@pytest.mark.parametrize("b", [1, 8])
def test_complex_engine_bitwise(b, monkeypatch):
    """复值引擎：虚部状态必须照参考侧**每次从零重开**的语义。"""
    omega = np.asarray(
        (torch.randn(N, generator=torch.Generator().manual_seed(SEED + 60601)) * 0.15).numpy(),
        np.float32,
    )
    cfg = _cfg(omega=omega)
    hist = _hist(b)
    assert gpu_step.covered(NET, hist, cfg), gpu_step._reject(NET, hist, dict(cfg))
    ref, got = _run_both(NET, hist, cfg, monkeypatch)
    _assert_bitwise(ref, got)


def test_complex_second_epoch_carries_state(monkeypatch):
    """第二个纪元带 `state` 续跑：复值状态在参考侧每次都归零，GPU 必须跟着归零。"""
    omega = np.asarray(
        (torch.randn(N, generator=torch.Generator().manual_seed(SEED + 60601)) * 0.15).numpy(),
        np.float32,
    )
    cfg = _cfg(omega=omega)
    hist = _hist(4)
    monkeypatch.setenv("QS_STEP_BACKEND", "cpu")
    try:
        r1 = HE.run_epoch(NET, hist, dict(cfg))
        r2 = HE.run_epoch(NET, hist, dict(cfg), state=r1["state"])
    finally:
        monkeypatch.setenv("QS_STEP_BACKEND", "auto")
    g1 = gpu_step.run_epoch(NET, hist, dict(cfg))
    g2 = gpu_step.run_epoch(NET, hist, dict(cfg), state=g1["state"])
    _assert_bitwise(r2, g2)


@pytest.mark.parametrize("b", [1, 8])
def test_elliptic_local_field_bitwise(b, monkeypatch):
    """`nidx_k=133`（`make_near_idx(6, 32, 0.25)`）：行掩码数出来的必须与索引表逐位相同。"""
    cfg = _cfg(near_idx=np.ascontiguousarray(HE.make_near_idx(6, 32, 0.25), np.uint32))
    hist = _hist(b)
    assert gpu_step.covered(NET, hist, cfg), gpu_step._reject(NET, hist, dict(cfg))
    ref, got = _run_both(NET, hist, cfg, monkeypatch)
    _assert_bitwise(ref, got)


@pytest.mark.parametrize(
    ("law", "want_gpu"),
    [
        ({}, True),
        ({"sq": 0.2, "bias": 0.05}, True),
        ({"cub": -0.2}, True),
        # **`tanh`/`drive2` 现在可以进 GPU**（2026-12-02）：三边换成共用的 `tanhf_poly`
        # 之后它们与 CPU 逐位相同，`gpu_law_parity` 与这条都在验这件事。
        # （原来这里写 `False`，理由是"CUDA 的 `tanhf` 与 CPU 不是同一实现"。）
        ({"tanh": 0.3}, True),
        ({"drive2": 0.2}, True),
        ({"tanh": 0.2, "sq": 0.1}, True),
    ],
)
def test_law_routing_and_bitwise(law, want_gpu, monkeypatch):
    cfg = _cfg(law=law)
    hist = _hist(2)
    assert gpu_step.covered(NET, hist, cfg) is want_gpu, gpu_step._reject(NET, hist, dict(cfg))
    ref, got = _run_both(NET, hist, cfg, monkeypatch)
    _assert_bitwise(ref, got)
