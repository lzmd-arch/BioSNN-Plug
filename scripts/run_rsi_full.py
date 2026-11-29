"""起一个**最高权限 + 全部机制**的个体（`prereg-rsi-full-v1.md` 的执行器）。"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = [
    # **引擎选常驻内核（hybrid）**：默认的 `py` 是纯 torch `run_spont`，
    # 实测 `step_s` 14–15 s/纪元；hybrid 是 **1.45 s（10×）**，而语义是逐位同一套
    # （43/43，见 `scripts/hybrid_parity.py`）。不支持的配置由 `_hybrid_epoch` 按名字拒绝。
    "--engine-impl",
    "hybrid",
    "--metab-f-eq",
    "0",
    "--latest",
    "1",
    "--genome-v2",
    "1",
    "--all-permissions",
    "1",
    "--self-edit",
    "1",
    "--edit-veto",
    "invariants",
    "--grow",
    "1",
    "--merge",
    "1",
    # **`--infect` 不是开关**（2026-11-28 修）：它要的是"从哪份档案感染"的**路径**。
    # 原来这里写 `--infect 1`，运行时的报错是
    # `感染失败（AttributeError: 'int' object has no attribute 'read_text'），按零初态`
    # ——被 try 吞掉，个体照样出生，但**从来没有感染过**。要感染就显式传档案路径。
    "--sleeve",
    "1",
    "--sleeve-every",
    "10",
    "--overdrive",
    "1",
    "--sonora",
    "1",
    "--world-choice",
    "1",
    "--self-trail",
    "1",
    "--world-marks",
    "1",
    "--sediment-write",
    "1",
    "--sediment-read",
    "1",
    "--tools",
    "1",
    "--tool-formulas",
    "1",
    "--tool-every",
    "10",
    "--constitution-every",
    "10",
    "--archive-every",
    "40",
    "--archive-body",
    "1",
    "--self-measure",
    "1",
    "--selfmodel",
    "1",
    "--entities",
    "1",
    "--lit-readouts",
    "1",
    "--rank-coherence",
    "1",
    "--pool-cross",
    "0.3",
    "--pool-fat",
    "0.3",
    "--body-params",
    "1",
    "--self-select",
    "1",
    "--self-history",
    "1",
    "--sleep-authority",
    "1",
    "--dyn-authority",
    "1",
    "--goal-authority",
    "1",
    "--law-self",
    "1",
    "--neuron-authority",
    "1",
    "--homeostat",
    "1.0",
    "--homeostat-integral",
    "0.05",
    "--affect-couple",
    "1",
    "--affect-act",
    "1",
    "--metab-income",
    "1",
    "--noise-homeostat",
    "1",
    "--glia-gain",
    "0.2",
    "--glia-mode",
    "3",
    "--glia-target",
    "0.06",
    "--edit-unmoved-eps",
    "0.01",
    "--rsi-holdout",
    "0.2",
    "--rsi-holdout-epochs",
    "20",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=613)
    ap.add_argument("--tag", default="RSI_FULL")
    ap.add_argument("--out", default=None)
    # **未识别的参数原样透传给 `life_run.py`**（原来只认四个，`--seg-timing` 这类诊断开关
    # 根本递不进去，导致"纪元里步进占多少"这种问题问不出来）。
    a, extra = ap.parse_known_args()
    out = a.out or str(ROOT / "sweep_results" / "rsi_full" / a.tag)
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "life_run.py"),
        "--epochs",
        str(a.epochs),
        "--net-seed",
        str(a.seed),
        "--tag",
        a.tag,
        "--out",
        out,
    ]
    cmd += BASE + list(extra)
    print(" ".join(cmd), flush=True)
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
