"""Hybrid 段执行（接手清单第 1 步）：状态进、状态出，中间走 Rust 内核。

只包一层：pack_p335 → 子进程 → unpack_p335_out。不改任何动力学。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.rust_step_io import pack_p335, unpack_p335_out

KERNEL = Path(r"D:/Projects/_scratch/qstep-p335")


def run_segment(state: dict, drive: dict, params: dict) -> dict:
    """跑一段（drive 里给 hist/pre 的这段切片），返回新的 v/ref/thr/z/snaps。"""
    blob = pack_p335(
        state["v"],
        state["ref"],
        state["z"],
        state["thr"],
        params["gain"],
        params["w_in"],
        drive["hist"],
        drive["pre"],
        params["wrec"],
        params["pid"],
        params["gf"],
        params["nslow"],
        params["slowb"],
    )
    (KERNEL / "in.bin").write_bytes(blob)
    subprocess.run(
        ["cargo", "run", "--release", "--quiet"], cwd=KERNEL, check=True, stdout=subprocess.DEVNULL
    )
    n, steps = state["v"].shape[0], len(drive["hist"])
    snaps, v, ref, thr = unpack_p335_out((KERNEL / "out.bin").read_bytes(), n, steps)
    return {"v": v, "ref": ref, "thr": thr, "z": snaps[-1].copy(), "snaps": snaps}


if __name__ == "__main__":
    F32 = np.float32
    N, STEPS, V, FAN = 32, 8, 8, 4
    rng = np.random.default_rng(1001)
    state = {
        "v": (rng.random(N, dtype=F32)).astype(F32),
        "ref": np.zeros(N, F32),
        "z": (rng.random(N) < 0.2).astype(np.uint8),
        "thr": np.zeros(N, F32),
    }
    params = {
        "gain": (rng.random(N, dtype=F32) * 1.5).astype(F32),
        "w_in": (rng.random((V, N), dtype=F32) * 0.6).astype(F32),
        "wrec": (rng.random((N, FAN), dtype=F32) * 0.4 - 0.2).astype(F32),
        "pre": rng.integers(0, N, size=(N, FAN)).astype(np.uint32),
        "pid": (np.arange(N) // (N // 4)).astype(np.uint32),
        "gf": F32(0.3),
        "nslow": 8,
        "slowb": F32(0.05),
    }
    drive = {"hist": rng.integers(0, V, size=STEPS).astype(np.uint32), "pre": params["pre"]}
    out = run_segment(state, drive, params)
    print(
        "[hybrid_engine] snaps", out["snaps"].shape, "| 有限值", bool(np.isfinite(out["v"]).all())
    )
