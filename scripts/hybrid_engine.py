"""Hybrid 段执行：状态进、状态出，中间走 Rust 步进内核（`rust/step_kernel`）。

分工（规格 §八）：
- **Rust**：一步的膜/脉冲/不应期/池项/场；
- **Python**：增益更新（`exp` 位级不一致，只能在 torch 里算）、STDP、读数、档案。

增益每 4 步更新一次 ⇒ **段长必须整除 4**，段边界把新 `gain` 打进头部。

与 `run_spont` 的逐位关系由 `scripts/hybrid_parity.py` 守住（8 个配置）。
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.rust_step_io import pack_p337, unpack_p337_out

KERNEL = Path(
    os.environ.get(
        "QS_STEP_KERNEL", str(Path(__file__).resolve().parents[1] / "rust" / "step_kernel")
    )
)
SEG = 64  # **段长**（v19）：增益每 4 步在内核里更新，所以段长不再受它约束。
# 段长只影响往返次数：64 步一段时每步摊到的 Python 开销约为 4 步一段的 1/16。
_MODE = os.environ.get("QS_KERNEL_MODE", "proc")  # "proc" = 常驻进程；"file" = 旧的文件往返
_PROCS: dict[Path, KernelProcess] = {}


def _binary(kernel: Path) -> Path:
    name = "step_kernel.exe" if os.name == "nt" else "step_kernel"
    return Path(kernel) / "target" / "release" / name


class KernelProcess:
    """常驻内核进程：一次启动，按 `u32 len + blob` 的帧收发。

    每 4 步起一个 `cargo run` 会把提速全部吃掉（实测 0.12× ⇒ 8.6 s/纪元）；
    常驻之后开销只剩 2 次管道写读。
    """

    def __init__(self, kernel: Path):
        self.kernel = Path(kernel)
        exe = _binary(self.kernel)
        if not exe.exists():
            subprocess.run(
                ["cargo", "build", "--release", "--quiet"],
                cwd=self.kernel,
                check=True,
                stdout=subprocess.DEVNULL,
            )
        self.proc = subprocess.Popen(
            [str(exe), "--stdio"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )

    def setup(self, blob: bytes) -> bytes:
        """cmd 1：建会话并跑第一段；回旧格式（含状态）。"""
        import struct

        self.n = struct.unpack_from("<I", blob, 4)[0]
        self.b = struct.unpack_from("<I", blob, 8)[0]
        self.bn = self.n * self.b
        return self._call(b"" + blob)

    def tick(self, steps_in: int, steps_sp: int, f_run, gain, hist_u32, noise=None) -> dict:
        """cmd 2：只传增益与 token（v5 起还有本段噪声）；回 snaps + f_run + fat。"""
        import struct

        gain = np.ascontiguousarray(gain, np.float32)
        hist = np.ascontiguousarray(hist_u32, np.uint32).reshape(-1)
        body = struct.pack("<IId", int(steps_in), int(steps_sp), float(f_run))
        body += gain.tobytes() + hist.tobytes()
        # **噪声整段跟在 hist 后**（只在 setup 时声明过 sigma≠0 才需要）
        if noise is not None:
            body += np.ascontiguousarray(noise, np.float32).tobytes()
        raw = self._call(b"" + body)
        ln = struct.unpack("<I", raw[:4])[0]
        snaps = np.frombuffer(raw[4 : 4 + ln], np.uint8).copy()
        o = 4 + ln
        fr = struct.unpack("<d", raw[o : o + 8])[0]
        o += 8
        nk = struct.unpack("<I", raw[o : o + 4])[0]
        o += 4
        fat = np.frombuffer(raw[o : o + nk * 4], np.float32).copy()
        o += nk * 4
        # **v18**：段末的 f_i（n 个 f32）；老内核没有这一段
        f_i = (
            np.frombuffer(raw[o : o + self.n * 4], np.float32).copy()
            if len(raw) >= o + self.n * 4
            else None
        )
        o += self.n * 4
        gain = (
            np.frombuffer(raw[o : o + self.n * 4], np.float32).copy()
            if len(raw) >= o + self.n * 4
            else None
        )
        return {"snaps": snaps, "f_run": fr, "fat": fat, "f_i": f_i, "gain": gain}

    def query(self) -> dict:
        """cmd 3：取末态 v/ref/thr/f_run/fat。"""
        import struct

        raw = self._call(b"")
        n = int(self.n)
        bn = int(self.bn)
        v = np.frombuffer(raw[: bn * 4], np.float32).copy()
        o = bn * 4
        ref = np.frombuffer(raw[o : o + bn * 4], np.float32).copy()
        o += bn * 4
        thr = np.frombuffer(raw[o : o + bn * 4], np.float32).copy()
        o += bn * 4
        fr = struct.unpack("<d", raw[o : o + 8])[0]
        o += 8
        nk = struct.unpack("<I", raw[o : o + 4])[0]
        o += 4
        fat = np.frombuffer(raw[o : o + nk * 4], np.float32).copy()
        o += nk * 4
        g_slow = (
            np.frombuffer(raw[o : o + bn * 4], np.float32).copy()
            if len(raw) >= o + bn * 4
            else None
        )
        fi_off = o + bn * 4
        f_i = (
            np.frombuffer(raw[fi_off : fi_off + n * 4], np.float32).copy()
            if len(raw) >= fi_off + n * 4
            else None
        )
        g_off = fi_off + n * 4
        gain = (
            np.frombuffer(raw[g_off : g_off + n * 4], np.float32).copy()
            if len(raw) >= g_off + n * 4
            else None
        )
        # **v20**：`push_state` 末尾多了一块虚部膜电位（bn 个 f32）。不解析它，
        # 末态就以**输入期刚结束**那份为准（实测 max|w| 0.91 对 4.49）。
        w_off = g_off + n * 4
        wn = (
            np.frombuffer(raw[w_off : w_off + bn * 4], np.float32).copy()
            if len(raw) >= w_off + bn * 4
            else None
        )
        return {
            "v": v,
            "ref": ref,
            "thr": thr,
            "f_run": fr,
            "fat": fat,
            "g_slow": g_slow,
            "f_i": f_i,
            "gain": gain,
            "w": wn,
            "n": n,
            "bn": bn,
        }

    def _call(self, payload: bytes) -> bytes:
        self.proc.stdin.write(len(payload).to_bytes(4, "little"))
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()
        hdr = self.proc.stdout.read(4)
        if len(hdr) != 4:
            raise RuntimeError("[step_kernel] 常驻进程没有回帧（挂了？）")
        n = int.from_bytes(hdr, "little")
        data = self.proc.stdout.read(n)
        if len(data) != n:
            raise RuntimeError(f"[step_kernel] 帧不完整：{len(data)}/{n}")
        return data

    def request(self, blob: bytes) -> bytes:
        self.proc.stdin.write(len(blob).to_bytes(4, "little"))
        self.proc.stdin.write(blob)
        self.proc.stdin.flush()
        hdr = self.proc.stdout.read(4)
        if len(hdr) != 4:
            raise RuntimeError("[step_kernel] 常驻进程没有回帧（挂了？）")
        n = int.from_bytes(hdr, "little")
        data = self.proc.stdout.read(n)
        if len(data) != n:
            raise RuntimeError(f"[step_kernel] 帧不完整：{len(data)}/{n}")
        return data

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def kernel_process(kernel: Path = KERNEL) -> KernelProcess:
    key = Path(kernel)
    if key not in _PROCS:
        _PROCS[key] = KernelProcess(key)
    return _PROCS[key]


def close_kernel(kernel: Path | None = None) -> None:
    keys = [Path(kernel)] if kernel is not None else list(_PROCS)
    for k in keys:
        p = _PROCS.pop(k, None)
        if p is not None:
            p.close()


atexit.register(close_kernel)


def make_leak(
    seed: int, n: int, hetero_tau: float = 0.0, n_slow: int = 0, slow_tau: float = 500.0
) -> np.ndarray:
    """与 `run_spont` 逐位同形的漏电系数（同一个生成器、同一个表达式）。"""
    tg = torch.Generator().manual_seed(seed + 9091)
    tau = (20.0 * torch.exp(hetero_tau * torch.randn(n, generator=tg))).clamp(5.0, 200.0)
    if n_slow > 0:
        tau = tau.clone()
        tau[:n_slow] = float(slow_tau)
    return (1.0 - 1.0 / tau).numpy().astype(np.float32)


#: 邻域索引表**只由 (radius, l_size, aniso) 决定** ⇒ 缓存。她的半径/各向异性在长跑里
#: 几乎不变，而这张表是 `n × K`（她那里 1024×133），每次重建要跑 K 次 numpy 取模，
#: 实测 **1.86 ms/纪元**——完全白花。返回的数组设成只读，防调用方就地改写缓存。
@functools.lru_cache(maxsize=8)
def make_near_idx(radius: int, l_size: int, aniso: float = 0.0) -> np.ndarray:
    """与 `run_spont` 逐项同形的邻域索引表（`N > 4096` 时它用的就是这张表）。

    点的收集顺序、`aniso` 的写法、环面回绕都照抄；顺序不同会让 `mean(2)` 的和序不同。
    """
    n = l_size * l_size
    ii = np.arange(n)
    xi, yi = ii % l_size, ii // l_size
    r = int(radius)
    ax = 1.0 + max(0.0, float(aniso))
    offs = [
        (a, b)
        for a in range(-r, r + 1)
        for b in range(-r, r + 1)
        if (a * a) / (ax * ax) + b * b <= r * r
    ]
    nb = np.empty((n, len(offs)), dtype=np.int64)
    for k, (a, b) in enumerate(offs):
        nb[:, k] = ((yi + a) % l_size) * l_size + ((xi + b) % l_size)
    nb.setflags(write=False)  # 缓存的表，别让调用方就地改
    return nb


def make_conv_kernel(radius: int) -> np.ndarray:
    """与 `run_spont` 逐位同形的**二维高斯核**（在 CPU 上用 torch 算）。

    内核里只做乘加；核值必须由同一套 `torch.exp` 产生——Rust 的 `exp` 与 torch
    的向量化实现可能差最后一位，所以**不重算**，直接传进去。
    """
    r = max(1, int(radius))
    ax = torch.arange(-r, r + 1).float()
    k = torch.exp(-(ax**2) / (2.0 * (r / 2.0) ** 2))
    k = k / k.sum()
    return (k[:, None] * k[None, :]).numpy().astype(np.float32)


def make_pace(seed: int, n: int, p: float, i_pace: float) -> np.ndarray:
    """自发期那条常数电流（`run_spont` 的 `pace`）。"""
    gen = torch.Generator().manual_seed(seed + 31337)
    return ((torch.rand(n, generator=gen) < p).float() * i_pace).numpy().astype(np.float32)


def run_segment(net_s, hist_u32, state, scal, *, scope_pool: bool = False, kernel=KERNEL) -> dict:
    """跑一段（≤4 步），返回新的状态（`fat`/`f_run` 一并带出）。"""
    hist = np.ascontiguousarray(hist_u32, np.uint32)
    blob = pack_p337(net_s, hist, state, scal, scope_pool=scope_pool)
    if _MODE == "file":
        (kernel / "in.bin").write_bytes(blob)
        subprocess.run(
            ["cargo", "run", "--release", "--quiet"],
            cwd=kernel,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        raw = (kernel / "out.bin").read_bytes()
    else:
        raw = kernel_process(kernel).request(blob)
    n = int(state["leak"].size)
    b = int(np.asarray(state["v"]).size) // max(n, 1)
    steps = int(hist.size) // max(b, 1) + int(scal["steps_sp"])
    return unpack_p337_out(raw, n, steps, b)


def _run_epoch_proc(net, hist, cfg: dict, state: dict | None, *, kernel=KERNEL) -> dict:
    """常驻会话版：静态量只进一次，之后每 4 步只传增益 + token。"""
    w_in, pre, wrec, pid = net
    n = int(pid.numel())
    k_pools = int(pid.max().item()) + 1
    hist_np = hist.detach().cpu().numpy() if torch.is_tensor(hist) else np.asarray(hist)
    b = int(hist_np.shape[0]) if hist_np.ndim == 2 else 1
    bn = b * n
    if "leak" not in cfg:
        cfg = dict(cfg)
        cfg["leak"] = make_leak(
            cfg["seed"],
            n,
            cfg.get("hetero_tau", 0.0),
            round(float(cfg.get("slow_frac", 0.0)) * n),
            cfg.get("slow_tau", 500.0),
        )
    if state is None:
        state = _fresh_state(n, b, k_pools, cfg)
        state = _seed_v(state, cfg, bn, n)
    if cfg.get("near_idx") is not None:
        state["nidx"] = np.ascontiguousarray(cfg["near_idx"], np.uint32)
    f_target = np.float32(cfg["f_target"])
    _eta = float(cfg.get("eta_gain", -1.0))
    eta_hist = 2.0 if _eta < 0.0 else _eta
    # **v19**：`f_i` 与增益都由内核维护（`f_i` 逐 step、增益每 4 步），
    # Python 不再算，只在段末镜像回来。`eta_hist` 仍要送进内核（见 `hp`）。
    f_i = torch.full((n,), float(f_target), dtype=torch.float32)
    net_s = ((w_in.to(torch.float32) * float(cfg["scale"])).contiguous(), pre, wrec, pid)
    hp = {
        "gf": float(cfg["gf"]),
        "f_target": float(cfg["f_target"]),
        "theta": np.float32(cfg["theta"]),
        "reset": np.float32(cfg["reset"]),
        "r": np.float32(cfg["r"]),
        "rho": np.float32(cfg["rho"]),
        "decay": np.float32(cfg["decay"]),
        "tgain": np.float32(cfg["tgain"]),
        "fat_rho": np.float32(cfg["fat_rho"]),
        "om_fat": np.float32(1.0 - cfg["fat_rho"]),
        "pown": np.float32(cfg["pown"]),
        "pfat": np.float32(cfg["pfat"]),
        "pcross": np.float32(cfg["pcross"]),
        "glocal": float(cfg.get("g_local", 0.0)),
        "ref_mode": int(cfg["ref_mode"]),
        "gain_spont": 1 if float(cfg.get("eta_gain", -1.0)) >= 0.0 else 0,
        # **v19**：增益的更新内率搬进内核
        "eta_hist": float(eta_hist),
        "steps_sp": 0,
        # **v12 慢层**
        "n_slow": round(float(cfg.get("slow_frac", 0.0)) * n),
        "slow_bias": float(cfg.get("slow_bias", 0.0)),
        "g_inh": float(cfg.get("g_inh", 0.0)),
        # **v16 按池 τ**
        "liquid_kappa": float(cfg.get("pool_tau_kappa", 0.0)),
        "liquid_target": float(cfg.get("pool_tau_target", 0.06)),
        # **她的更新律**（2026-11-30）：空 dict ⇒ 内核整段不跑律
        "law": dict(cfg.get("law") or {}),
        "law_prog": cfg.get("law_prog"),
    }
    scope_pool = str(cfg.get("field_scope", "all")) == "pool"
    # **噪声由 Python 生成**（v5）：内核里没有 RNG，也不需要。
    # 与 `run_spont` 同序同形——同一个种子 (`seed + 977`)、**每步一次 `(b, n)` 抽样**；
    # 一次抽 `(steps, b, n)` 会走 torch 另一条向量化路径，值不一样。
    _sigma = float(cfg.get("noise_sigma", 0.0))
    _noise_all = None
    if _sigma != 0.0:
        _steps_all = int(hist_np.shape[-1]) + int(cfg["t_spont"])
        # **整条噪声序列只由 (seed, b, n, steps) 决定 ⇒ 跨纪元缓存**（v21）。
        # 她的一生是同一个种子反复跑同一个 `t_spont`，原来每个纪元都重抽 1025 次
        # `torch.randn((b,n))`，摊到 7.8 µs/步，和内核本身一个量级。
        _noise_all = _noise_seq(int(cfg["seed"]), b, n, _steps_all)
    # **v6 卷积场**：`run_spont` 里 conv 在 cur 的末尾；这里把核算好传进去
    _c_gain = float(cfg.get("conv_gain", 0.0))
    _c_r = int(cfg.get("conv_radius", 0))
    conv_cfg = None
    if _c_gain != 0.0 and _c_r > 0:
        conv_cfg = (_c_gain, _c_r, make_conv_kernel(_c_r))
    # **v7 多井**：`π·basins` 先在 Python 算成 f32（与 torch 的标量转换同一步）
    _b_depth = float(cfg.get("basin_depth", 0.0))
    basin_cfg = None
    if _b_depth > 0.0:
        basin_cfg = (_b_depth, math.pi * float(cfg.get("basins", 1.0)))
    # **v10 复值引擎**：ω 的 cos/sin 必须由 torch 算（numpy 的实现差 ulp）
    cx_cfg = None
    if cfg.get("omega") is not None:
        _om = torch.as_tensor(np.asarray(cfg["omega"], np.float32), dtype=torch.float32)
        cx_cfg = (torch.cos(_om).numpy(), torch.sin(_om).numpy())
    # **v9 外置驱动**：`cur_add` 是每步加在 cur 上的常数（bn 个 f32）
    _cur_add = cfg.get("cur_add")
    cur_add_cfg = None if _cur_add is None else np.asarray(_cur_add, np.float32).reshape(-1)
    if cur_add_cfg is not None:
        if cur_add_cfg.size == n:
            # sleeve 的驱动是**逐神经元**的（n），run_spont 里按 (B,N) 广播
            cur_add_cfg = np.tile(cur_add_cfg, b)
        if cur_add_cfg.size != bn:
            raise SystemExit(f"[hybrid] cur_add 长度 {cur_add_cfg.size} ≠ bn {bn}")
    glia_cfg = (
        (
            float(cfg.get("glia_gain", 0.0)),
            float(cfg.get("glia_target", 0.0)),
            float(cfg.get("glia_tau", 100.0)),
            int(cfg.get("glia_mode", 1)),
        )
        if float(cfg.get("glia_gain", 0.0)) > 0.0
        else None
    )
    proc = kernel_process(kernel)
    snaps_in: list[np.ndarray] = []
    snaps_sp: list[np.ndarray] = []
    first = True
    for phase, nsteps, outlist in (
        ("in", int(hist_np.shape[-1]), snaps_in),
        ("sp", int(cfg["t_spont"]), snaps_sp),
    ):
        t_local = 0
        s0 = 0
        while s0 < nsteps:
            seg = min(SEG, nsteps - s0)
            scal = dict(hp)
            scal["steps_sp"] = seg if phase == "sp" else 0
            steps_in = seg if phase == "in" else 0
            hseg = (
                hist_np[..., s0 : s0 + seg].reshape(-1).astype(np.uint32)
                if phase == "in"
                else np.zeros(0, np.uint32)
            )
            _n0 = int(hist_np.shape[-1]) if phase == "sp" else 0
            noise_seg = (
                None if _noise_all is None else _noise_all[_n0 + t_local : _n0 + t_local + seg]
            )
            if first:
                blob = pack_p337(
                    net_s,
                    hseg,
                    state,
                    scal,
                    scope_pool=scope_pool,
                    glia=glia_cfg,
                    noise_sigma=_sigma,
                    noise=noise_seg,
                    conv=conv_cfg,
                    basin=basin_cfg,
                    cur_add=cur_add_cfg,
                    complex_cfg=cx_cfg,
                )
                out = proc.setup(blob)
                snaps = (
                    np.frombuffer(out[4:], np.uint8, count=steps_in * bn).reshape(steps_in, bn)
                    if steps_in
                    else np.zeros((0, bn), np.uint8)
                )
                tail = unpack_p337_out(out, n, steps_in + int(scal["steps_sp"]), b)
                _merge_state(state, tail)
                first = False
            else:
                r = proc.tick(
                    steps_in,
                    int(scal["steps_sp"]),
                    state["f_run"],
                    state["gain"],
                    hseg,
                    noise_seg,
                )
                snaps = r["snaps"].reshape(steps_in + int(scal["steps_sp"]), bn)
                _merge_state(state, r)
            # **每段一次，不再逐 step 走 Python**（v18）。原来那 6 个 torch 调用
            # （reshape/astype/mean/from_numpy/乘/加）在 B=1 上摊到约 31 µs/步。
            # `f_i` 的 EMA 已搬进内核（与 torch 逐位相同：批均值走 `sum/b`）；
            # **增益仍留在 torch 里算**——`exp` 与 libm 在 [-2, 0.2] 上有 3.4% 的点差 1 ulp，
            # 搬进内核就不是逐位了。故本段的增益更新仍是每段恰好一次（`SEG|seg` 时等价）。
            if state.get("f_i") is not None:
                f_i = torch.from_numpy(np.ascontiguousarray(state["f_i"], np.float32))
            # **v19**：增益已经在内核里每 4 步更新一次（与 `run_spont` 同式同序，
            # 两边共用 `expf_poly`），Python 这里只镜像，**不再参与计算**。
            # 这正是 `SEG` 可以拉长的原因：动力学不依赖段长。
            state["z"] = snaps[-1].copy()
            outlist.append(snaps)
            t_local += seg
            s0 += seg
    # 收尾：末态以内核为准
    q = proc.query()
    _merge_state(state, q)
    # 段是按时间顺序收集的 (seg, bn) 块；拼起来再转置，内容与逐 step 堆叠相同
    snaps_in_a = (
        np.ascontiguousarray(np.concatenate(snaps_in, 0).T)
        if snaps_in
        else np.zeros((bn, 0), np.uint8)
    )
    snaps_sp_a = (
        np.ascontiguousarray(np.concatenate(snaps_sp, 0).T)
        if snaps_sp
        else np.zeros((bn, 0), np.uint8)
    )
    if state.get("f_i") is not None:
        f_i = torch.from_numpy(np.ascontiguousarray(state["f_i"], np.float32))
    return {"snaps_in": snaps_in_a, "snaps_sp": snaps_sp_a, "state": state, "f_i": f_i}


#: 噪声序列缓存：`(seed, b, n, steps) -> (steps, b*n) 的 f32`。
#: **必须按 `(b, n)` 逐步抽**——一次抽 `(steps, b, n)` 会走 torch 另一条向量化路径、值不一样
#: （`run_spont` 就是这么逐步抽的，对拍靠它）。
#: 序列只由这四个量决定，所以同一次生命周期里每个纪元都是同一份，直接复用。
_NOISE_CACHE: dict = {}


def _noise_seq(seed: int, b: int, n: int, steps: int):
    key = (int(seed), int(b), int(n), int(steps))
    v = _NOISE_CACHE.get(key)
    if v is not None:
        # **命中就把格子挪到队尾（LRU）**（2026-11-30）。原来是"满 4 格就 `clear()` 全清"——
        # 只要出现 4 个不同的段长，所有噪声一起作废，包括她那条每纪元都要用的。
        # 一次重建 = 100 MB 重抽（~185 ms）+ 重传（~21 ms）。
        # （注：这不解释纪元 1 那次重建——那次是缓存**已经空了**，见台账 v83。）
        _NOISE_CACHE[key] = _NOISE_CACHE.pop(key)
    if v is None:
        g = torch.Generator().manual_seed(int(seed) + 977)
        v = (
            torch.stack([torch.randn((b, n), generator=g) for _ in range(int(steps))])
            .numpy()
            .astype(np.float32)
            .reshape(int(steps), b * n)
        )
        if len(_NOISE_CACHE) >= 4:  # 一段几 MB；醒/睡两种段长各占一格，留点余量
            _NOISE_CACHE.pop(next(iter(_NOISE_CACHE)))  # 只淘汰最久没用的那一格
        _NOISE_CACHE[key] = v
    return v


def _merge_state(state: dict, src: dict) -> None:
    """把内核回来的状态并回 `state`（缺的键跳过）。

    **`w`（虚部膜电位）是 v20 才随状态带出的**（2026-12-01）：`run_spont` 每纪元用
    `w_out`/`w_start` 结转它，内核不还回来就等于静默丢掉一条结转——20 纪元后 D 跑偏。
    """
    for _k in ("v", "ref", "thr", "f_run", "fat", "g_slow", "f_i", "gain", "w"):
        if src.get(_k) is not None:
            state[_k] = src[_k]


def _fresh_state(n: int, b: int, k_pools: int, cfg: dict) -> dict:
    """新纪元的全零状态（与内核的 `do_reset` 逐项等价）。"""
    bn = b * n
    return {
        "v": np.zeros(bn, np.float32),
        "ref": np.zeros(bn, np.float32),
        "z": np.zeros(bn, np.uint8),
        "thr": np.zeros(bn, np.float32),
        "gain": np.ones(n, np.float32),
        "leak": cfg["leak"],
        "pace": make_pace(cfg["seed"], n, cfg["p_pace"], cfg["i_pace"]),
        "f_run": np.float64(cfg["f_target"]),
        "fat": np.zeros(b * k_pools, np.float32),
        "g_slow": np.zeros(bn, np.float32),
        "w": np.zeros(bn, np.float32),
        "px": np.zeros(bn, np.float32),
        "py": np.zeros(bn, np.float32),
    }


def _seed_v(state: dict, cfg: dict, bn: int, n: int) -> dict:
    """把 `cfg["v_start"]` 接进初始膜电位（2026-12-01 修）。

    `run_spont(v_start=...)` 从上纪元结转的 `v` 起跑；三条 hybrid 路（进程内 /
    子进程 / GPU 通道）此前**全都从 0 起跑**，而 `v_start` 只在 cfg 里躺着没人读。
    后果：纪元 0 逐位相同，纪元 1 起 `v` 8192/8192 全不同（`rates` 432/8192）。
    只在 `state is None`（新纪元、没有结转）时生效。
    """
    vs = cfg.get("v_start")
    if vs is not None:
        a = np.asarray(vs, np.float32).reshape(-1)
        if a.size != bn:
            # **形状不符 ⇒ 重置，不崩**（与 `run_spont` 对 `w_start` 的处置一致）：
            # 换档/结构改写之后 N 会变（种子 2024 的 bn 是 4608，不是 8192），
            # 旧结转对新尺寸没有意义。打一行，别静默。
            print(
                f"  [seed] v_start 尺寸 {a.size} ≠ bn {bn} ⇒ 丢弃结转（从零起）",
                flush=True,
            )
        else:
            state["v"] = a.copy()
    ws = cfg.get("w_start")
    if ws is not None:
        a = np.asarray(ws, np.float32).reshape(-1)
        if a.size != bn:
            print(f"  [seed] w_start 尺寸 {a.size} ≠ bn {bn} ⇒ 丢弃结转", flush=True)
        else:
            state["w"] = a.copy()
    gs = cfg.get("gain_start")
    if gs is not None:
        a = np.asarray(gs, np.float32).reshape(-1)
        if a.size not in (n, bn):
            print(f"  [seed] gain_start 尺寸 {a.size} ≠ n {n} ⇒ 丢弃结转", flush=True)
        else:
            state["gain"] = a.copy()
    return state


def run_epoch(net, hist, cfg: dict, state: dict | None = None, *, kernel=KERNEL) -> dict:
    """跑一个纪元（输入期 + 自发期），返回与 `run_spont` 对齐的读数。

    `cfg` 需要：scale, gf, theta, reset, r, rho, decay, tgain, fat_rho, pown, pfat,
    pcross, f_target, ref_mode, t_spont, seed, p_pace, i_pace, hetero_tau[, n_slow, slow_tau]。
    `net` 是 `(w_in, pre, wrec, pid)`；**`w_in` 在内部乘 `scale`**（与 `run_spont` 同处）。
    """
    # **结转的初值要在分派之前放好**（2026-12-01）：GPU 通道在下面第一段就返回，
    # 看不到后面那段"新纪元全零状态 + 播种"。只有真的给了初值时才建（否则保留
    # `state is None` ⇒ 内核走 `do_reset` 快路径，宿主少 8 次拷贝）。
    if state is None and any(
        cfg.get(_k) is not None for _k in ("v_start", "w_start", "gain_start")
    ):
        _n0 = int(net[3].numel())
        _b0 = int(hist.shape[0]) if getattr(hist, "ndim", 0) == 2 else 1
        if "leak" not in cfg:
            cfg = dict(cfg)
            cfg["leak"] = make_leak(
                cfg["seed"],
                _n0,
                cfg.get("hetero_tau", 0.0),
                round(float(cfg.get("slow_frac", 0.0)) * _n0),
                cfg.get("slow_tau", 500.0),
            )
        state = _fresh_state(_n0, _b0, int(net[3].max().item()) + 1, cfg)
        state = _seed_v(state, cfg, _b0 * _n0, _n0)

    # **GPU 通道**（2026-11-28 接线）：覆盖内的配置走 CUDA 内核，其余原样回落。
    # 覆盖判据只在 `gpu_step._reject()` 一处；`QS_STEP_BACKEND=cpu` 可关掉做对照。
    try:
        from scripts import gpu_step

        if os.environ.get("QS_GPU_DEBUG") and not gpu_step.covered(net, hist, cfg):
            _why = gpu_step._reject(net, hist, cfg)
            if not globals().get("_GPU_WHY_SAID"):
                globals()["_GPU_WHY_SAID"] = True
                print(f"[gpu-debug] 回落 CPU：{_why}", flush=True)
        if gpu_step.covered(net, hist, cfg):
            return gpu_step.run_epoch(net, hist, cfg, state)
    except ImportError:  # pragma: no cover - 没有 CUDA/脚本不在时静默回落
        pass
    except Exception as _e:
        # **不许静默**：以前这里的异常被上层 `except` 吞掉，表现成"GPU 没提速"却查不出原因。
        if os.environ.get("QS_GPU_DEBUG"):
            import traceback

            print(f"[gpu-debug] 钩子抛异常，回落 CPU：{type(_e).__name__}: {_e}", flush=True)
            traceback.print_exc()
    if _MODE == "proc":
        return _run_epoch_proc(net, hist, cfg, state, kernel=kernel)
    w_in, pre, wrec, pid = net
    n = int(pid.numel())
    k_pools = int(pid.max().item()) + 1
    hist_np = hist.detach().cpu().numpy() if torch.is_tensor(hist) else np.asarray(hist)
    b = int(hist_np.shape[0]) if hist_np.ndim == 2 else 1
    bn = b * n
    if "leak" not in cfg:
        cfg = dict(cfg)
        cfg["leak"] = make_leak(
            cfg["seed"],
            n,
            cfg.get("hetero_tau", 0.0),
            round(float(cfg.get("slow_frac", 0.0)) * n),
            cfg.get("slow_tau", 500.0),
        )
    if state is None:
        state = {
            "v": np.zeros(bn, np.float32),
            "ref": np.zeros(bn, np.float32),
            "z": np.zeros(bn, np.uint8),
            "thr": np.zeros(bn, np.float32),
            "gain": np.ones(n, np.float32),
            "leak": cfg["leak"],
            "pace": make_pace(cfg["seed"], n, cfg["p_pace"], cfg["i_pace"]),
            "f_run": np.float64(cfg["f_target"]),
            "fat": np.zeros(b * k_pools, np.float32),
        }
        state = _seed_v(state, cfg, bn, n)
    if cfg.get("near_idx") is not None:
        state["nidx"] = np.ascontiguousarray(cfg["near_idx"], np.uint32)
    f_target = np.float32(cfg["f_target"])
    _eta = float(cfg.get("eta_gain", -1.0))
    eta_hist = 2.0 if _eta < 0.0 else _eta
    # **`exp` 必须用 torch**：`np.exp` 与 `torch.exp` 在 40% 的 f32 输入上位级不同，
    # 而 `run_spont` 用的是 torch.exp ⇒ 这里换成同一实现，否则增益会悄悄分叉。
    f_target_t = torch.tensor(float(f_target), dtype=torch.float32)
    f_i = torch.full((n,), float(f_target), dtype=torch.float32)
    net_s = ((w_in.to(torch.float32) * float(cfg["scale"])).contiguous(), pre, wrec, pid)
    hp = {
        "gf": np.float32(cfg["gf"]),
        "f_target": f_target,
        "theta": np.float32(cfg["theta"]),
        "reset": np.float32(cfg["reset"]),
        "r": np.float32(cfg["r"]),
        "rho": np.float32(cfg["rho"]),
        "decay": np.float32(cfg["decay"]),
        "tgain": np.float32(cfg["tgain"]),
        "fat_rho": np.float32(cfg["fat_rho"]),
        # 规则 2：`1 - fat_rho` 在这里算成 f32，Rust 侧不许自己减
        "om_fat": np.float32(1.0 - cfg["fat_rho"]),
        "pown": np.float32(cfg["pown"]),
        "pfat": np.float32(cfg["pfat"]),
        "pcross": np.float32(cfg["pcross"]),
        "glocal": np.float32(cfg.get("g_local", 0.0)),
        "ref_mode": int(cfg["ref_mode"]),
        # `eta_gain >= 0` ⇒ 自发期 cur 也乘增益；更新率 `eta_hist` 见下（Python 侧）
        "gain_spont": 1 if float(cfg.get("eta_gain", -1.0)) >= 0.0 else 0,
        "steps_sp": 0,
        # **v12 慢层**
        "n_slow": round(float(cfg.get("slow_frac", 0.0)) * n),
        "slow_bias": float(cfg.get("slow_bias", 0.0)),
        "g_inh": float(cfg.get("g_inh", 0.0)),
        # **v16 按池 τ**
        "liquid_kappa": float(cfg.get("pool_tau_kappa", 0.0)),
        "liquid_target": float(cfg.get("pool_tau_target", 0.06)),
        # **她的更新律**（2026-11-30）：空 dict ⇒ 内核整段不跑律
        "law": dict(cfg.get("law") or {}),
        "law_prog": cfg.get("law_prog"),
    }
    scope_pool = str(cfg.get("field_scope", "all")) == "pool"
    snaps_in: list[np.ndarray] = []
    snaps_sp: list[np.ndarray] = []
    for phase, nsteps, outlist in (
        ("in", int(hist_np.shape[-1]), snaps_in),
        ("sp", int(cfg["t_spont"]), snaps_sp),
    ):
        # **增益时钟每个循环各自从 0 起**（run_spont 两个 for 各自 `t % 4 == 3`）
        t_local = 0
        s0 = 0
        while s0 < nsteps:
            seg = min(SEG, nsteps - s0)
            scal = dict(hp)
            scal["steps_sp"] = seg if phase == "sp" else 0
            hseg = (
                hist_np[..., s0 : s0 + seg].reshape(-1).astype(np.uint32)
                if phase == "in"
                else np.zeros(0, np.uint32)
            )
            out = run_segment(net_s, hseg, state, scal, scope_pool=scope_pool, kernel=kernel)
            state.update(
                v=out["v"], ref=out["ref"], thr=out["thr"], f_run=out["f_run"], fat=out["fat"]
            )
            for j in range(seg):
                zj = out["snaps"][j]
                state["z"] = zj.copy()
                # 增益更新必须在 Python（torch.exp 与 Rust f32::exp 位级不同）
                # `f_i = 0.9*f_i + 0.1*z.mean(0)`：对 B 取均值，仍是逐神经元的 (N,)
                zj2 = zj.reshape(b, n).astype(np.float32)
                f_i = 0.9 * f_i + 0.1 * torch.from_numpy(zj2.mean(0))
                if (t_local + j) % SEG == SEG - 1:
                    state["gain"] = torch.clamp(
                        torch.as_tensor(state["gain"], dtype=torch.float32)
                        * torch.exp(eta_hist * (f_target_t - f_i)),
                        0.2,
                        5.0,
                    )
                outlist.append(zj.copy())
            t_local += seg
            s0 += seg
    snaps_in_a = np.stack(snaps_in, 1) if snaps_in else np.zeros((n, 0), np.uint8)
    snaps_sp_a = np.stack(snaps_sp, 1) if snaps_sp else np.zeros((n, 0), np.uint8)
    return {
        "snaps_in": snaps_in_a,
        "snaps_sp": snaps_sp_a,
        "state": state,
        "f_i": f_i,
    }


if __name__ == "__main__":
    # 冒烟：自带极小配置（不碰 life_run 的语义守卫）
    from scripts.m6_pools import build_pools

    K, seed = 4, 1234
    net = build_pools(seed, "cpu", K)
    hist = torch.randint(0, net[0].shape[0], (1, 8), generator=torch.Generator().manual_seed(7))
    cfg = {
        "scale": 0.5,
        "gf": 1.0,
        "theta": 0.5,
        "reset": 0.5,
        "r": 2.0,
        "rho": 1.0,
        "decay": 0.9,
        "tgain": 0.3,
        "fat_rho": 0.9,
        "pown": 0.0,
        "pfat": 0.0,
        "pcross": 0.0,
        "f_target": 0.08,
        "ref_mode": 1,
        "t_spont": 8,
        "seed": seed,
        "p_pace": 0.02,
        "i_pace": 0.5,
        "hetero_tau": 0.0,
    }
    out = run_epoch(net, hist, cfg)
    print(
        "[hybrid_engine] 输入期",
        out["snaps_in"].shape,
        "| 自发期",
        out["snaps_sp"].shape,
        "| 发放",
        round(float(out["snaps_sp"].mean()), 4),
    )
