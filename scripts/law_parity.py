"""`law` 字节码 vs `ast_sandbox` 参考求值的**逐位对拍**（2026-11-30）。

进内核之前的第一道门。同一个表达式、同一批输入：

- 参考侧：`ast_sandbox.compile_expr(text)(env)` —— 就是 `run_spont` 真正调用的那条路；
- 我们这侧：`law_bytecode.compile_law(text).eval(env)` —— 栈机，另一条代码路径。

要求 **bit-exact**。它测的是**发射器**（操作数顺序、结合性、括号、常量折叠口径），
不是数值库——两侧都走 torch，所以只要顺序对，位型就必须相同。

另外报一组 `eval_np`（numpy float32）对参考的偏差，那是**内核数值的预演**：
算术应当仍是 0 偏差，超越函数允许几个 ulp。

用法：
    python scripts/law_parity.py            # 手写用例 + 随机用例
    python scripts/law_parity.py --n 2000   # 改随机用例数
"""

from __future__ import annotations

import argparse
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from scripts.ast_sandbox import SandboxError, compile_expr  # noqa: E402
from scripts.law_bytecode import UnsupportedError, compile_law  # noqa: E402

#: 手写用例：每一个都对应一种构造（或一种**该被拒绝**的构造）
HAND = [
    # —— 基本算术与结合性 ——
    "(-0.2)*(-0.5*relu(v))",
    "0.2*tanh(v) + 0.01*cur*cur",
    "0.1*(v - 0.5)",
    "-v*0.5 + 0.25",
    "+v*0.0",
    "0.3 - v*0.1 - cur*0.2",
    "0.5*(v + cur)/2.0",
    # —— 常量折叠口径（陷阱①） ——
    "v*(0.1*0.2)",
    "v*(0.1*0.2*0.3)",
    "(v + 0.1*0.7)*1.0",
    "v*(2.0**0.5)",
    "v*(1.0/3.0)",
    # —— 九个函数 ——
    "0.1*tanh(v)",
    "0.1*abs(v)",
    "0.1*relu(v)",
    "0.1*sigmoid(v)",
    "0.1*exp(-abs(v))",
    "0.05*sign(v)",
    "0.1*clip(v, -1.0, 1.0)",
    "0.1*clip(v, theta, dt)",
    "0.1*min(v, cur)",
    "0.1*max(v, cur)",
    "0.1*min(0.0, max(v, -1.0))",
    # —— 幂与取模（内核暂未放行，主机侧先过） ——
    "v**2*0.1",
    "v**3*0.01",
    "(v % 1.0)*0.1",
    # —— 三元（条件必须是标量） ——
    "0.1*(v if theta > dt else cur)",
    "0.1*(v if t > 2.0 else cur)",
    "0.1*(v if -1.0 < 0.0 else cur)",
    # —— 根上的 bool（参考侧 nv + _le 的行为：0/1） ——
    "v > 0.6",
    "(0.0 < v) and (v < 1.0)",
    "(v > 0.6) or (cur > 0.0)",
    "theta > dt",
    "(0.0 < v < 1.0)",
    "(0.0 < v < 1.0 < 2.0)",
    # —— 常量条件的三元要先折叠（否则常量部分落不进 f64） ——
    "abs(v + (-1.9767 - (1.6949 if dt > theta else 0.0)))",
    "(-1.9199 if dt > theta else (-v)) - -0.1303",
    "0.5*(0.2137 - ((-1.6542 - dt) if dt > theta else (-cur)))",
    "(-(dt if dt > theta else (v - v))) + -1.3714",
    # —— 纯标量子树（含 t）走主机 f64 ——
    "(t / -0.4142)*0.1",
    "max((-1.711 / t), v)*0.1",
    "0.1*((-0.5747 + t) + -1.9402)*v",
    # —— 深一点，测栈深 ——
    "0.1*(tanh(v) + clip(0.5*v + 0.25*cur, -2.0, 2.0))",
    "0.01*(v*v*v - 0.3*v*v + 0.5*v - 0.1*cur*cur*cur)",
]

#: 这些**必须**被 `UnsupportedError` 拒绝（否则就是内核里的坑）
MUST_REJECT = [
    "(v > 0.6)*0.1",  # bool 参与四则
    "0.05*((v > 0.6) and (cur > 0.0))",  # bool 参与四则
    "((0.0 < v) and (v < 1.0))*1.0",
    "-(v > 0.5)",  # 对 bool 取负
    "v if (v > 0.5) else cur",  # 张量条件的三元（参考侧每步抛异常）
    "clip(v, 1.0, 0.0)",  # lo > hi（参考侧每步抛异常）
    "clip(v, -abs(v), 1.0)",  # 界不是常量
    "tanh(v, 0.5)",  # 参数个数不对
    "((v if t > 8.0 else 0.4059) * -0.5038)",  # 三元两支一标量一张量
    "clip(0.5, -1.0, 1.0)",  # clip 的标量输入（参考侧 TypeError）
    "0.1*(t/0.0)*v",  # 标量槽求不出来（参考侧每步都抛）
]


def make_env(seed: int, shape=(4, 64)):
    g = np.random.default_rng(seed)
    v = g.standard_normal(shape).astype(np.float32)
    cur = (g.standard_normal(shape) * 0.5).astype(np.float32)
    z = (g.random(shape) < 0.05).astype(np.float32)
    return {
        "v": torch.from_numpy(v),
        "cur": torch.from_numpy(cur),
        "drive": torch.from_numpy(cur),
        "z": torch.from_numpy(z),
        "t": float(seed % 17),
        "theta": 0.5,
        "dt": 1.0,
    }


def bits(x) -> np.ndarray:
    """把 torch / numpy 结果统一成 **float32 位型**。"""
    if isinstance(x, bool):
        return np.float32(1.0 if x else 0.0).view(np.uint32)
    if isinstance(x, (int, float)):
        return np.float32(x).view(np.uint32)
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().to(torch.float32).numpy().view(np.uint32)
    return np.asarray(x, dtype=np.float32).view(np.uint32)


def np_env(env):
    return {k: (v.numpy() if isinstance(v, torch.Tensor) else v) for k, v in env.items()}


def compare(text: str, env) -> tuple[bool, str]:
    try:
        prog = compile_law(text)
    except UnsupportedError as exc:
        ref_fn = compile_expr(text)
        try:
            ref_fn(dict(env))
        except Exception as exc2:
            return True, f"两侧都不行（参考侧抛 {type(exc2).__name__}，我们拒收）"
        return True, f"⚠️ 我们拒收但参考侧能算：{exc}"
    ref_fn = compile_expr(text)
    ref = got = None
    ref_exc = our_exc = None
    try:
        ref = ref_fn(dict(env))
    except Exception as exc:  # 参考侧自己就抛
        ref_exc = exc
    try:
        got = prog.eval(dict(env))
    except Exception as exc:
        our_exc = exc
    if ref_exc is not None:
        if our_exc is not None:
            return True, f"两侧都抛 {type(ref_exc).__name__}（一致）"
        # 参考侧每步都失败 ⇒ nv 不变；我们却算出了值 ⇒ 内核会与她不一致
        return False, f"参考侧抛 {type(ref_exc).__name__}，我们算出值——内核会不一致"
    if our_exc is not None:
        return False, f"我们这侧抛 {type(our_exc).__name__}: {our_exc}"
    rb, gb = bits(ref), bits(got)
    if rb.shape != gb.shape:
        return False, f"形状不同 ref{rb.shape} vs got{gb.shape}"
    if not np.array_equal(rb, gb):
        n = int((rb != gb).sum())
        i = int(np.argmax(rb != gb))
        return False, f"{n}/{rb.size} 位型不同；首个 ref={rb.flat[i]:#x} got={gb.flat[i]:#x}"
    # numpy 预演（内核数值）
    nb = bits(prog.eval_np(np_env(env)))
    if nb.shape == rb.shape and not np.array_equal(nb, rb):
        rf = rb.view(np.float32)
        nf = nb.view(np.float32)
        with np.errstate(all="ignore"):
            d = np.abs(rf - nf)
            rel = d / np.maximum(np.abs(rf), np.float32(1e-30))
        return True, f"torch 逐位 ✅ ；numpy 最大相对偏差 {float(np.nanmax(rel)):.2e}"
    return True, "torch 逐位 ✅ ；numpy 也逐位"


# ── 随机表达式 ────────────────────────────────────────────────────────────
_ATOMS_NUM = ("v", "cur", "drive", "z", "t", "theta", "dt")
_FUNCS_1 = ("tanh", "abs", "relu", "sigmoid", "exp", "sign")
_FUNCS_2 = ("min", "max")


def _num(rng: random.Random, d: int) -> str:
    if d <= 0:
        r = rng.random()
        if r < 0.55:
            return rng.choice(_ATOMS_NUM)
        return repr(round(rng.uniform(-2.0, 2.0), 4))
    r = rng.random()
    if r < 0.22:
        return rng.choice(_ATOMS_NUM)
    if r < 0.34:
        return repr(round(rng.uniform(-2.0, 2.0), 4))
    if r < 0.52:
        return f"({_num(rng, d - 1)} {rng.choice('+-*/')} {_num(rng, d - 1)})"
    if r < 0.62:
        return f"(-{_num(rng, d - 1)})"
    if r < 0.78:
        return f"{rng.choice(_FUNCS_1)}({_num(rng, d - 1)})"
    if r < 0.86:
        return f"{rng.choice(_FUNCS_2)}({_num(rng, d - 1)}, {_num(rng, d - 1)})"
    if r < 0.93:
        lo = round(rng.uniform(-3.0, 0.0), 3)
        hi = round(lo + rng.uniform(0.1, 3.0), 3)
        return f"clip({_num(rng, d - 1)}, {lo}, {hi})"
    c = rng.choice(["t > 0.0", "theta > dt", "t > 8.0", "dt > theta", "t <= 4.5", "theta < dt"])
    return f"({_num(rng, d - 1)} if {c} else {_num(rng, d - 1)})"


def random_exprs(n: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        s = _num(rng, rng.randint(1, 4))
        if rng.random() < 0.06:  # 偶尔来一条"根上是 bool"的
            s = f"({_num(rng, 2)} {rng.choice(['<', '>', '<='])} {_num(rng, 2)})"
        try:
            compile_expr(s)
        except SandboxError:
            continue
        # 只收**我们已经支持**的（UnsupportedError 的进拒收清单，不算失败）
        try:
            compile_law(s)
        except UnsupportedError:
            continue
        out.append(s)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400, help="随机用例数")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    env = make_env(12345)
    bad = 0

    print("── 手写用例 ──")
    cover = 0
    for text in HAND:
        ok, why = compare(text, env)
        try:
            k_ok, _ = compile_law(text).kernel_ready()
        except UnsupportedError:
            k_ok = False
        tag = "K" if k_ok else "·"
        if "⚠️" in why:
            cover += 1
        print(f"{'✅' if ok else '❌'} [{tag}] {text:<52s} {why}")
        bad += 0 if ok else 1
        # 换几批输入再比一次（覆盖不同的 v 分布）
        for s in (1, 2, 3):
            ok2, why2 = compare(text, make_env(s))
            if not ok2:
                print(f"    ❌ seed={s}: {why2}")
                bad += 1

    print("\n── 必须被拒绝的构造 ──")
    for text in MUST_REJECT:
        try:
            compile_law(text)
        except UnsupportedError as exc:
            print(f"✅ 拒收 {text:<44s} {exc}")
        except SandboxError as exc:
            print(f"✅ 拒收(沙箱) {text:<38s} {exc}")
        else:
            print(f"❌ 没拒绝：{text}")
            bad += 1

    print(f"\n── 随机用例 ×{args.n} ──")
    fails = 0
    for text in random_exprs(args.n, args.seed):
        ok, why = compare(text, env)
        if not ok:
            fails += 1
            if fails <= 10:
                print(f"❌ {text}\n   {why}")
    print(f"随机：{args.n - fails}/{args.n} 逐位相同")
    bad += fails

    print()
    if cover:
        print(f"⚠️ 手写用例里有 {cover} 条只能回落 CPU（参考侧抛异常，或用了内核没开的指令）")
    if bad:
        print(f"❌ 共 {bad} 处不一致")
        return 1
    print("✅ 全部逐位相同")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
