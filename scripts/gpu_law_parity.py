"""`law_expr` 的内核解释器：**不依赖参考侧**的判据（2026-11-30）。

参考侧只能用 `run_spont`（Rust 内核不认律），而主机侧的 `run_spont` 路径与内核之间
还隔着 `hybrid_parity` 那一整套。所以这里换一种更强的判据：**用不变量**。

两类：

1. **恒零律**。表达式写成"算出来精确是 0"，于是 `nv + 0.0` 必须与原路径
   **逐位相同**。只要有一条不同，就说明那条指令/那个函数在核心里不对。
   这条同时验证了：字节码装载、栈机、atom、常量池、标量槽、比较、`and/or`、跳转；
2. **可判定的律**。`(50.0 - v)` 必须把每步的 `nv` 精确推到 +50（全发放、终态 v=50），
   `(-1e9)` 必须推到 -50（全不发放）。这验证律值**真的作用到了状态上**。

用法：
    python scripts/gpu_law_parity.py
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import scripts.gpu_parity as G  # noqa: E402,N812
from scripts.law_bytecode import compile_law  # noqa: E402

TS = 32
SI = 1

#: 恒零律：算出来精确是 0.0 ⇒ 必须与原路径**逐位**相同
IDENTICAL = [
    ("zero", "0.0*v"),
    ("mul", "(0.0*v)*1.0"),
    ("div", "(0.0*v)/1.0"),
    ("add", "(0.0*v) + (0.0*cur)"),
    ("exp", "(0.0*v) + 1e9*(exp(0.0*v) - 1.0)"),
    ("tanh", "(0.0*v) + 1e9*tanh(0.0*v)"),
    ("sigmoid", "(0.0*v) + 1e9*(sigmoid(0.0*v) - 0.5)"),
    ("abs", "(0.0*v) + 1e9*abs(0.0*v)"),
    ("relu", "(0.0*v) + 1e9*relu(0.0*v)"),
    ("sign", "(0.0*v) + 1e9*sign(0.0*v)"),
    ("clip", "(0.0*v) + 1e9*clip(0.0*v, -1.0, 1.0)"),
    ("min", "(0.0*v) + 1e9*min(0.0*v, 0.0*v)"),
    ("max", "(0.0*v) + 1e9*max(0.0*v, 0.0*v)"),
    ("cmp_false", "(0.0*v > 1.0)"),
    ("float_cmp_false", "(0.0*v > 1.0) or (0.0*cur > 1.0)"),
    ("jump_t", "(0.0*v if t > 100.0 else 0.0*cur)"),
    ("jump_f", "(0.0*v if t < 100.0 else 0.0*cur)"),
    ("slot", "(0.0*v) + t*0.0"),
    # —— 幂与取模（2026-11-30）：常量指数走 torch 的专用快路 ——
    ("pow2", "(0.0*v)**2"),
    ("pow3", "(0.0*v)**3"),
    ("pow05", "(0.0*v)**0.5"),
    ("pow25", "(0.0*v)**2.5"),
    ("pow17", "(0.0*v)**1.7"),
    ("pow_m2", "((0.0*v + 1.0)**-2.0) - 1.0"),
    ("mod", "(0.0*v) % 1.0"),
    ("mod_neg", "(0.0*v - 0.25) % -0.5 + 0.25"),
]


#: 与 `run_spont` 比对的律：都取自她真会写的那一类
RUNSPONT_LAWS = [
    "(-0.2)*(-0.5*relu(v))",
    "0.2*tanh(v) + 0.01*cur*cur",
    "0.1*(v - 0.5)",
    "0.3*v + 0.1*cur",
    "0.05*sign(v)",
    "0.1*clip(v, -1.0, 1.0)",
    "0.1*min(v, cur)",
    "(50.0 - v)",
    "(0.0*v > 1.0)",
    "(v if t > 4.0 else cur)*0.1",
    # —— 幂与取模 ——
    "0.1*(v**2)",
    "0.1*(v**3)",
    "0.05*(v**2.5)",
    "0.1*(v % 1.0)",
    "0.1*((v - 0.3)**2)",
]


def _runspont_section() -> int:
    """与 **CUDA 上的 `run_spont`** 比发放（生产里就是它在算）。

    不能拿 `hybrid_parity.reference`（CPU）比：torch 的 CPU `tanh` 与 CUDA 的
    `tanhf` 可以差 1 ulp，那会冤枉内核。先跑一条**无律对照**；对照不过就说明
    这台仪器本身不成立，后面的结果一律不认。
    """
    import scripts.m6_pools as M  # noqa: N812
    from scripts import gpu_step
    from scripts.ast_sandbox import compile_expr

    seed = int(G.BASE_CFG["seed"])
    net = G.M.build_pools(seed, "cpu", 4)
    hist = torch.randint(0, net[0].shape[0], (1, SI), generator=torch.Generator().manual_seed(7))
    cfg = dict(G.BASE_CFG)
    cfg["t_spont"] = TS
    # `gpu_step` 要 CPU 上的 net；`run_spont` 在 cuda 上跑 ⇒ 两边各用一份
    net_cuda = tuple(t.to("cuda") for t in net)
    hist_cuda = hist.to("cuda")

    def ref_snaps(law_text):
        _fn = compile_expr(law_text) if law_text else None
        _r, _s, _e = M.run_spont(
            seed,
            0.5,
            0,
            float(cfg["scale"]),
            0.02,
            "cuda",
            4,
            "all",
            0.0,
            0.0,
            -1.0,
            t_spont=TS,
            record_len=TS,
            hist_in=hist_cuda,
            net=net_cuda,
            theta=float(cfg["theta"]),
            refractory=float(cfg["r"]),
            ref_rho=float(cfg["rho"]),
            thr_gain=float(cfg["tgain"]),
            thr_decay=float(cfg["decay"]),
            g_field=float(cfg["gf"]),
            reset_coupling=float(cfg["reset"]),
            pool_own=float(cfg["pown"]),
            pool_fat=float(cfg["pfat"]),
            pool_cross=float(cfg["pcross"]),
            g_local=float(cfg["g_local"]),
            hetero_tau=float(cfg["hetero_tau"]),
            f_target=float(cfg["f_target"]),
            i_pace=float(cfg["i_pace"]),
            ref_mode=int(cfg["ref_mode"]),
            law_expr=_fn,
        )
        return _s.detach().cpu().numpy().reshape(-1, TS).astype(np.uint8)

    def gpu_snaps(law_text):
        c = dict(cfg)
        if law_text:
            c["law_prog"] = compile_law(law_text)
        return np.ascontiguousarray(gpu_step.run_epoch(net, hist, c)["snaps_sp"]).astype(np.uint8)

    print()
    print("── 与 CUDA 的 run_spont 比发放（真参考）──")
    ctl_a, ctl_b = ref_snaps(None), gpu_snaps(None)
    if not np.array_equal(ctl_a, ctl_b):
        d = int((ctl_a != ctl_b).sum())
        print(f"❌ 无律对照就不过（{d}/{ctl_a.size} 不同）⇒ 这台仪器不成立，后面的结果不认")
        return 1
    print("✅ 无律对照逐位相同（仪器成立）")

    bad = 0
    for text in RUNSPONT_LAWS:
        a, b = ref_snaps(text), gpu_snaps(text)
        if np.array_equal(a, b):
            print(f"✅ {text:<32} 发放逐位相同（{int(a.sum())} 个脉冲）")
        else:
            bad += 1
            print(f"❌ {text:<32} {int((a != b).sum())}/{a.size} 不同")
    return bad


#: 字典式律项：五个固定项 + 两组**顺序相反**的对照
#: （浮点加法不满足结合律 ⇒ 顺序不同结果不一定相同，这正是要验的）
LAWDICT_CASES = [
    {"tanh": 0.2},
    {"sq": 0.1},
    {"cub": -0.05},
    {"drive2": 0.1},
    {"bias": 0.02},
    {"tanh": 0.1, "sq": 0.05},
    {"sq": 0.05, "tanh": 0.1},
    {"bias": 0.01, "cub": -0.02},
    {"drive2": 0.2, "tanh": -0.1},
]


def _lawdict_section() -> int:
    """字典式律（`law={项: 系数}`）对 **CUDA 上的 `run_spont`**。

    这个比表达式律更值得验：她的长跑里 711/874 次回落都是它。
    累加**必须按 dict 的插入顺序**（浮点加法不满足结合律），所以用例里特意放了两组
    顺序相反的对照。
    """
    import scripts.m6_pools as M  # noqa: N812
    from scripts import gpu_step

    seed = int(G.BASE_CFG["seed"])
    net = G.M.build_pools(seed, "cpu", 4)
    hist = torch.randint(0, net[0].shape[0], (1, SI), generator=torch.Generator().manual_seed(7))
    cfg = dict(G.BASE_CFG)
    cfg["t_spont"] = TS
    net_cuda = tuple(t.to("cuda") for t in net)
    hist_cuda = hist.to("cuda")

    def ref(law_dict):
        _r, _s, _e = M.run_spont(
            seed,
            0.5,
            0,
            float(cfg["scale"]),
            0.02,
            "cuda",
            4,
            "all",
            0.0,
            0.0,
            -1.0,
            t_spont=TS,
            record_len=TS,
            hist_in=hist_cuda,
            net=net_cuda,
            theta=float(cfg["theta"]),
            refractory=float(cfg["r"]),
            ref_rho=float(cfg["rho"]),
            thr_gain=float(cfg["tgain"]),
            thr_decay=float(cfg["decay"]),
            g_field=float(cfg["gf"]),
            reset_coupling=float(cfg["reset"]),
            pool_own=float(cfg["pown"]),
            pool_fat=float(cfg["pfat"]),
            pool_cross=float(cfg["pcross"]),
            g_local=float(cfg["g_local"]),
            hetero_tau=float(cfg["hetero_tau"]),
            f_target=float(cfg["f_target"]),
            i_pace=float(cfg["i_pace"]),
            ref_mode=int(cfg["ref_mode"]),
            law=dict(law_dict),
        )
        return _s.detach().cpu().numpy().reshape(-1, TS).astype(np.uint8)

    def gpu(law_dict):
        c = dict(cfg)
        c["law"] = dict(law_dict)
        return np.ascontiguousarray(gpu_step.run_epoch(net, hist, c)["snaps_sp"]).astype(np.uint8)

    print()
    print("── 字典式律（law={项:系数}）：与 CUDA 的 run_spont 比发放 ──")
    bad = 0
    for d in LAWDICT_CASES:
        a, b = ref(d), gpu(d)
        tag = ",".join(f"{k}={v}" for k, v in d.items())
        if np.array_equal(a, b):
            print(f"✅ {tag:<26} 逐位相同（{int(a.sum())} 个脉冲）")
        else:
            bad += 1
            print(f"❌ {tag:<26} {int((a != b).sum())}/{a.size} 不同")
    return bad


def _ref_val(fn: str, x: float) -> float:
    """torch CUDA 上的 f32 取值（就是参考侧真正会算出来的那个数）。"""
    t = torch.tensor(x, dtype=torch.float32, device="cuda")
    if fn == "tanh":
        # **参考侧用的是共用的 `tanhf_poly`**（2026-12-02）：原生 `tanhf` 在 CUDA 与 CPU
        # 上不是同一实现，所以三边统一换成多项式。这里必须跟着换——否则这条检查
        # 比的是"内核 vs torch"，而真正要比的是"内核 vs 参考"。
        from scripts.m6_pools import tanhf_poly

        r = tanhf_poly(t)
    elif fn == "exp":
        r = torch.exp(t)
    elif fn == "sigmoid":
        r = torch.sigmoid(t)
    elif fn == "abs":
        r = torch.abs(t)
    elif fn == "relu":
        r = torch.relu(t)
    elif fn == "sign":
        r = torch.sign(t)
    elif fn == "clip":
        r = torch.clamp(t, -0.25, 0.25)
    elif fn == "min":
        r = torch.minimum(t, torch.tensor(0.1, dtype=torch.float32, device="cuda"))
    elif fn == "max":
        r = torch.maximum(t, torch.tensor(0.1, dtype=torch.float32, device="cuda"))
    else:  # pragma: no cover
        raise AssertionError(fn)
    return float(r.item())


def _fn_expr(fn: str, x: float) -> str:
    a = f"(0.0*v + {x!r})"
    if fn == "clip":
        call = f"clip({a}, -0.25, 0.25)"
    elif fn in ("min", "max"):
        call = f"{fn}({a}, 0.1)"
    else:
        call = f"{fn}({a})"
    return f"(0.0*v) + 1e9*({call} - {_ref_val(fn, x)!r})"


def _fn_bitwise() -> int:
    bad = 0
    for fn in ("tanh", "exp", "sigmoid", "abs", "relu", "sign", "clip", "min", "max"):
        for x in (0.5, -0.5, 1.0, 2.5, 0.1, -3.0):
            text = _fn_expr(fn, x)
            prog = compile_law(text)
            ok, why = prog.kernel_ready()
            if not ok:
                print(f"⚠️  {fn:<8} x={x:<5} 不进内核：{why}")
                bad += 1
                continue
            r = G.run_case(f"{fn}@{x}", steps_in=SI, ts=TS, law_prog=prog)
            same = np.array_equal(bits(_BASE_V), bits(r["gpu_v"])) and np.array_equal(
                _BASE_SP.view(np.uint8), r["gpu_sp"].view(np.uint8)
            )
            if not same:
                print(f"❌ {fn}({x}) 与 torch 不逐位（差 1 ulp 会被 ×1e9 放大）")
                bad += 1
    print(
        f"{'✅' if bad == 0 else '❌'} 9 个函数 × 6 个点：{'全部逐位相同' if bad == 0 else f'{bad} 处不同'}"
    )
    return bad


def bits(a) -> np.ndarray:
    return np.ascontiguousarray(a, np.float32).view(np.uint32)


_BASE_SP = None
_BASE_V = None


def main() -> int:
    global _BASE_SP, _BASE_V
    base = G.run_case("base", steps_in=SI, ts=TS)
    b_sp, b_v = base["gpu_sp"], base["gpu_v"]
    _BASE_SP, _BASE_V = b_sp, b_v
    print(f"[base] v 范围 [{b_v.min():.4f}, {b_v.max():.4f}]；发放 {int(b_sp.sum())}/{b_sp.size}")
    bad = 0

    print("\n── 恒零律：必须与原路径逐位相同 ──")
    for name, text in IDENTICAL:
        prog = compile_law(text)
        ok, why = prog.kernel_ready()
        if not ok:
            print(f"⚠️  {name:<14} 不进内核：{why}")
            bad += 1
            continue
        r = G.run_case(name, steps_in=SI, ts=TS, law_prog=prog)
        sp_ok = np.array_equal(b_sp.view(np.uint8), r["gpu_sp"].view(np.uint8))
        v_ok = np.array_equal(bits(b_v), bits(r["gpu_v"]))
        if sp_ok and v_ok:
            print(f"✅ {name:<14} {text[:56]}")
        else:
            bad += 1
            d = (bits(b_v) != bits(r["gpu_v"])).sum()
            print(
                f"❌ {name:<14} snaps={'✓' if sp_ok else '✗'} v={'✓' if v_ok else f'✗ {d} 个不同'}"
            )
            print(f"   {text}")

    print()
    print("── 函数逐位对拍（以 torch CUDA 为准）──")
    # 恒零律只把函数喂到 0/0.5/1 这几个点，证明不了 `tanhf` 与 torch 在别处一致。
    # 这里把 **torch CUDA 上算出来的 f32 值**当常量写回表达式：内核若差 1 ulp，
    # `1e9*(f(x) − C)` 就是 ~60 而不是 0 ⇒ 被 clamp 成 50 ⇒ 立刻可判。
    bad += _fn_bitwise()

    bad += _runspont_section()
    bad += _lawdict_section()

    print("\n── 可判定的律：必须精确推到边界 ──")
    # +50 那一档只查"每个神经元至少发一次"：不应期（r=2）会把某些步压掉，那不是律的问题。
    cases = [
        ("plus50", "(50.0 - v)", 50.0, "first"),
        ("minus1e9", "(-1e9)", -50.0, "none"),
    ]
    for name, text, want, sp_mode in cases:
        r = G.run_case(name, steps_in=SI, ts=TS, law_prog=compile_law(text))
        sp = r["gpu_sp"]
        dev = float(np.max(np.abs(r["gpu_v"] - want)))
        if sp_mode == "first":
            # v 恒 50 ⇒ 每个神经元迟早都会发；不应期让"某一步全发"不成立，
            # 但"每个神经元至少发一次"是必然的。
            sp_ok = bool(sp.max(axis=1).all())  # (n, ts)：每个神经元跨时间的最大
            note = f"每个神经元至少发放一次={'✓' if sp_ok else '✗'}"
        else:
            sp_ok = bool((sp == 0).all())
            note = f"全程零发放={'✓' if sp_ok else '✗'}"
        ok = dev <= 1e-4 and sp_ok
        print(f"{'✅' if ok else '❌'} {name:<14} 终态 v 距 {want:+.0f} 最大 {dev:.2e}；{note}")
        bad += 0 if ok else 1

    print()
    if bad:
        print(f"❌ {bad} 处不过")
        return 1
    print("✅ 全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
