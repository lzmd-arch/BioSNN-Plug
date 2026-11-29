"""GPU 内核的**随机配置扫**（2026-11-30）。

`gpu_parity.py` 的 15 例是手写的，覆盖了每条机制，但**每条机制只有一个工作点**。
`_reject()` 放行的是一个相当大的参数空间，而"放行即正确"这句话目前只有那 15 例撑着。
这把伞要撑开给人看，就得在覆盖内随机取样。

做法：从覆盖空间里随机抽配置，逐例跑 `gpu_parity.run_case`（参考侧是 Rust 内核），
要求 `snaps / v / gain / f_i / f_run` **五样全逐位相同**。`_reject()` 说不覆盖的就跳过，
单独计数——那不是失败，是边界。

用法：
    python scripts/gpu_sweep.py              # 默认 40 例
    python scripts/gpu_sweep.py --n 200
"""

from __future__ import annotations

import argparse
import os
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 计时对扫没意义；每例只跑一次内核，省掉 9 次重复
os.environ.setdefault("QS_GPU_REPS", "1")
# `_reject()` 第一条就是 `backend() == "cpu"`；不设这个就一律判不覆盖
os.environ.setdefault("QS_STEP_BACKEND", "auto")

import scripts.gpu_parity as G  # noqa: E402,N812


def _sample(rng: random.Random) -> dict:
    """在 `_reject()` 认得的空间里抽一组机制参数。"""
    c: dict = {}
    # 卷积场
    c["conv_radius"] = rng.choice([0, 1, 2, 3, 4])
    c["conv_gain"] = 0.0 if c["conv_radius"] == 0 else rng.uniform(-0.5, 0.5)
    # 多井
    c["basin_depth"] = rng.choice([0.0, rng.uniform(0.01, 0.12)])
    c["basins"] = rng.choice([1.0, 2.0, 2.5])
    # 胶质（mode 3；mode 2 被 `_reject` 挡）
    c["glia_gain"] = rng.choice([0.0, rng.uniform(0.05, 0.4)])
    c["glia_target"] = rng.uniform(0.02, 0.2)
    c["glia_tau"] = rng.uniform(20.0, 200.0)
    c["glia_mode"] = 3
    # 慢层
    c["slow_frac"] = rng.choice([0.0, rng.uniform(0.05, 0.25)])
    c["slow_tau"] = rng.uniform(50.0, 800.0)
    c["slow_bias"] = rng.uniform(-0.05, 0.05)
    # 池项
    c["pown"] = rng.uniform(0.0, 0.3)
    c["pfat"] = rng.uniform(0.0, 0.3)
    c["pcross"] = rng.uniform(0.0, 0.2)
    # 局部场 / 全局抑制 / 底噪 / 增益
    c["g_local"] = rng.uniform(0.0, 0.5)
    c["g_inh"] = rng.uniform(0.0, 0.2)
    c["noise_sigma"] = rng.choice([0.0, rng.uniform(0.001, 0.03)])
    c["eta_gain"] = rng.choice([-1.0, rng.uniform(0.5, 3.0)])
    c["theta"] = rng.uniform(0.35, 0.7)
    c["reset"] = rng.uniform(0.2, 0.8)
    # 池数（`build_pools` 的 K）与池 τ
    c["_k"] = rng.choice([1, 2, 4])
    c["pool_tau_kappa"] = rng.choice([0.0, rng.uniform(0.1, 0.5)])
    c["pool_tau_target"] = rng.uniform(0.03, 0.12)
    return c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ts", type=int, default=48)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    seed_net = int(G.BASE_CFG["seed"])
    done = skipped = bad = 0
    fails: list[tuple[str, list[str]]] = []

    for i in range(args.n):
        over = _sample(rng)
        # 先问 `_reject` 收不收——不收就跳过，那不是失败
        net = G.M.build_pools(seed_net, "cpu", int(over["_k"]))
        n = int(net[3].numel())
        cfg = dict(G.BASE_CFG)
        cfg.update(over)
        cfg["t_spont"] = args.ts
        cfg["near_idx"] = None
        cfg["law"] = {}
        try:
            from scripts import gpu_step

            why = gpu_step._reject(net, None, cfg)
        except Exception as exc:  # 造不出来就当不可覆盖
            why = f"{type(exc).__name__}"
        if why:
            skipped += 1
            continue

        steps_in = rng.choice([1, 2, 5, 8])
        r = G.run_case(f"rnd{i}", over, steps_in=steps_in, ts=args.ts)
        flags = [r["same_sp"], r["same_v"], r["same_gain"], r["same_fi"], r["same_fr"]]
        if all(flags):
            done += 1
        else:
            bad += 1
            names = ["snaps", "v", "gain", "f_i", "f_run"]
            fails.append((f"rnd{i}", [n for n, f in zip(names, flags, strict=True) if not f]))
            if len(fails) <= 5:
                print(f"❌ rnd{i} 全开 n={n} steps_in={steps_in} :: {fails[-1][1]}")
                print(f"   {over}")

    print()
    print(f"逐位相同 {done}/{done + bad}（跳过 {skipped} 例：`_reject` 不覆盖）")
    if bad:
        print(f"❌ {bad} 例不一致")
        return 1
    print("✅ 覆盖空间内没有反例")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
