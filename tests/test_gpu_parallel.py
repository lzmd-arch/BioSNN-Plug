# ruff: noqa: N812, C408
"""**两个 / 三个独立个体并发跑，结果必须与逐个顺序跑逐位相同。**

这是"并发只为把 GPU 用满"的全部含义：并发不改变任何一个个体本身。
所以两条输出可以互为交叉验证——如果并发会扰动结果，交叉验证就无从谈起。

内核一次只占 8 个 SM（一块一行 × b 块），这张卡 30 个，实测正好放得下 3 个 cluster
（第 4 个开始翻倍，见台账 v98）。`run_epoch_many` 把每个个体放到自己的 stream 上；
`run_epoch` 末尾只同步**自己那条流**，否则设备级同步会把并发的另一条一起等掉。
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
    t_spont=256,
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


@pytest.fixture(autouse=True)
def _gpu_backend(monkeypatch):
    monkeypatch.setenv("QS_STEP_BACKEND", "auto")


def _cfg(n: int, **extra) -> dict:
    c = dict(BASE, **extra)
    c["leak"] = HE.make_leak(SEED, n, c["hetero_tau"], round(0.15 * n), c["slow_tau"])
    c["near_idx"] = np.ascontiguousarray(HE.make_near_idx(6, 32, 0.25), np.uint32)
    # 主基准是复值引擎（她的个体天生带 σ_ω）
    c["omega"] = np.asarray(
        (torch.randn(n, generator=torch.Generator().manual_seed(SEED + 60601)) * 0.15).numpy(),
        np.float32,
    )
    return c


def _tasks(k: int, **extra):
    """k 个**不同的个体**：不同的权重（不同 `build_pools` 种子）、不同的输入经历。"""
    nets = [M.build_pools(SEED + 100 + i, "cpu", 4) for i in range(k)]
    n = int(nets[0][3].numel())
    cfg = _cfg(n, **extra)
    tasks = []
    for i, net in enumerate(nets):
        hist = torch.randint(
            0, net[0].shape[0], (8, 32), generator=torch.Generator().manual_seed(7 + i)
        )
        assert gpu_step.covered(net, hist, cfg), gpu_step._reject(net, hist, dict(cfg))
        tasks.append((net, hist, dict(cfg), None))
    return tasks


def _assert_same(a: dict, b: dict) -> None:
    for k in ("snaps_in", "snaps_sp"):
        x, y = np.asarray(a[k]), np.asarray(b[k])
        assert x.shape == y.shape and np.array_equal(x, y), k
    for k in ("v", "z", "gain", "g_slow", "f_i"):
        x, y = np.asarray(a["state"][k]), np.asarray(b["state"][k])
        assert x.shape == y.shape, k
        assert np.array_equal(x.view(np.uint32), y.view(np.uint32)), k
    assert float(a["state"]["f_run"]) == float(b["state"]["f_run"]), "f_run"


@pytest.mark.parametrize("k", [2, 3])
def test_parallel_matches_sequential(k):
    """并发的每一份输出，必须与它单独跑时**逐位相同**。"""
    tasks = _tasks(k)
    seq = [gpu_step.run_epoch(*t) for t in tasks]
    par = gpu_step.run_epoch_many(tasks)
    assert len(par) == len(tasks)
    for i, (a, b) in enumerate(zip(seq, par, strict=True)):
        _assert_same(a, b)


def test_parallel_matches_sequential_with_state():
    """纪元结转也走同一条路：带 `state` 的第二纪元并发跑，结果照样逐位相同。"""
    tasks = _tasks(2)
    seq1 = [gpu_step.run_epoch(*t) for t in tasks]
    par1 = gpu_step.run_epoch_many(tasks)
    t2 = [(t[0], t[1], t[2], s["state"]) for t, s in zip(tasks, seq1, strict=True)]
    seq2 = [gpu_step.run_epoch(*t) for t in t2]
    par2 = gpu_step.run_epoch_many(t2)
    for i, (a, b) in enumerate(zip(seq2, par2, strict=True)):
        _assert_same(a, b)
        _assert_same(seq1[i], par1[i])


def test_same_individual_rejected():
    """同一个个体并发跑会互相覆盖缓冲 ⇒ 必须**明确报错**，不能静默出错。"""
    tasks = _tasks(1)
    with pytest.raises(ValueError, match="同一个个体"):
        gpu_step.run_epoch_many([tasks[0], tasks[0]])


def test_different_architecture_rejected():
    """架构参数占的是模块级常量内存 ⇒ 不一致必须报错。"""
    a = _tasks(1, conv_radius=3)[0]
    b = _tasks(1)[0]
    n = int(b[0][3].numel())
    b = (b[0], b[1], _cfg(n, conv_radius=2), None)
    with pytest.raises(ValueError, match="架构参数"):
        gpu_step.run_epoch_many([a, b])
