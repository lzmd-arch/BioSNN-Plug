"""Rust 步进内核的打包/解包（spec §8.1 的实现件，2026-11-24）。

只做**字节**：把 (v, ref, z, drive, 参数) 打成内核认识的二进制，再解回数组。
自检：往返一致（pack→unpack 逐位相同）。
"""

from __future__ import annotations

import struct

import numpy as np

MAGIC_P35 = 0x5153_5435

#: 字典式律的五个项 → 内核编码（与 `rust/step_kernel` 的 `law_ty` 同序，
#: 也与 `run_spont` 那条 `if/elif` 链同序）
LAW_TERM_ID = {"tanh": 0, "sq": 1, "cub": 2, "drive2": 3, "bias": 4}


def pack_p35(v, ref, z, drive, gf, nslow, slowb, thr=None) -> bytes:
    v = np.ascontiguousarray(v, dtype=np.float32)
    ref = np.ascontiguousarray(ref, dtype=np.float32)
    z = np.ascontiguousarray(z, dtype=np.uint8)
    drive = np.ascontiguousarray(drive, dtype=np.float32)
    n, steps = v.shape[0], drive.shape[0]
    thr = np.zeros(n, np.float32) if thr is None else np.ascontiguousarray(thr, dtype=np.float32)
    assert drive.shape == (steps, n)
    return (
        struct.pack("<III", MAGIC_P35, n, steps)
        + struct.pack("<f", float(gf))
        + struct.pack("<If", int(nslow), float(slowb))
        + v.tobytes()
        + ref.tobytes()
        + z.tobytes()
        + thr.tobytes()
        + drive.tobytes()
    )


def unpack_p35(blob: bytes):
    magic, n, steps = struct.unpack("<III", blob[:12])
    assert magic == MAGIC_P35, "magic 不符：跑错内核"
    gf = struct.unpack("<f", blob[12:16])[0]
    nslow = struct.unpack("<I", blob[16:20])[0]
    slowb = struct.unpack("<f", blob[20:24])[0]
    o = 24
    v = np.frombuffer(blob[o : o + n * 4], np.float32).copy()
    o += n * 4
    ref = np.frombuffer(blob[o : o + n * 4], np.float32).copy()
    o += n * 4
    z = np.frombuffer(blob[o : o + n], np.uint8).copy()
    o += n
    thr = np.frombuffer(blob[o : o + n * 4], np.float32).copy()
    o += n * 4
    drive = np.frombuffer(blob[o : o + steps * n * 4], np.float32).copy().reshape(steps, n)
    return {
        "v": v,
        "ref": ref,
        "z": z,
        "thr": thr,
        "drive": drive,
        "gf": gf,
        "nslow": nslow,
        "slowb": slowb,
    }


def unpack_out(blob: bytes, n: int, steps: int, with_state: bool = False):
    """解出 (snaps, v[, ref, thr])。内核尾部带 ref/thr（各 N 个 f32）；with_state 时一并返回。"""
    ln = struct.unpack("<I", blob[:4])[0]
    snaps = np.frombuffer(blob[4 : 4 + ln], np.uint8).copy().reshape(steps, n)
    v = np.frombuffer(blob[4 + ln : 4 + ln + n * 4], np.float32).copy()
    if not with_state:
        return snaps, v
    o = 4 + ln + n * 4
    ref = np.frombuffer(blob[o : o + n * 4], np.float32).copy()
    thr = np.frombuffer(blob[o + n * 4 : o + n * 8], np.float32).copy()
    return snaps, v, ref, thr


if __name__ == "__main__":
    rng = np.random.default_rng(5)
    n, steps = 32, 8
    v = (rng.random(n, dtype=np.float32)).astype(np.float32)
    ref = (rng.random(n, dtype=np.float32)).astype(np.float32)
    z = (rng.random(n) < 0.2).astype(np.uint8)
    drive = (rng.random((steps, n), dtype=np.float32)).astype(np.float32)
    blob = pack_p35(v, ref, z, drive, 0.3, 8, 0.05)
    d = unpack_p35(blob)
    ok = (
        np.array_equal(v, d["v"])
        and np.array_equal(ref, d["ref"])
        and np.array_equal(z, d["z"])
        and np.array_equal(drive, d["drive"])
        and d["gf"] == np.float32(0.3)
        and d["nslow"] == 8
    )
    print(
        f"[rust_step_io] 往返一致: {ok}  长度 {len(blob)}（期望 {24 + n * 4 * 3 + n + steps * n * 4}）"
    )
    assert ok


MAGIC_P335 = 0x5153_3335


def pack_p335(v, ref, z, thr, gain, w_in, hist, pre, wrec, pid, gf, nslow, slowb) -> bytes:
    """并集内核 v3 的输入：token + rec + 场 + 慢层 + ref_mode + 池项。"""
    v = np.ascontiguousarray(v, np.float32)
    ref = np.ascontiguousarray(ref, np.float32)
    thr = np.ascontiguousarray(thr, np.float32)
    gain = np.ascontiguousarray(gain, np.float32)
    z = np.ascontiguousarray(z, np.uint8)
    w_in = np.ascontiguousarray(w_in, np.float32)
    hist = np.ascontiguousarray(hist, np.uint32)
    pre = np.ascontiguousarray(pre, np.uint32)
    wrec = np.ascontiguousarray(wrec, np.float32)
    pid = np.ascontiguousarray(pid, np.uint32)
    n = v.shape[0]
    vocab = w_in.shape[0]
    steps = hist.shape[0]
    return (
        struct.pack("<IIIII", MAGIC_P335, n, steps, vocab, pre.shape[1])
        + struct.pack("<f", float(gf))
        + struct.pack("<If", int(nslow), float(slowb))
        + v.tobytes()
        + ref.tobytes()
        + z.tobytes()
        + thr.tobytes()
        + gain.tobytes()
        + w_in.tobytes()
        + hist.tobytes()
        + pre.tobytes()
        + wrec.tobytes()
        + pid.tobytes()
    )


def unpack_p335_out(blob: bytes, n: int, steps: int):
    ln = struct.unpack("<I", blob[:4])[0]
    snaps = np.frombuffer(blob[4 : 4 + ln], np.uint8).copy().reshape(steps, n)
    o = 4 + ln
    v = np.frombuffer(blob[o : o + n * 4], np.float32).copy()
    o += n * 4
    ref = np.frombuffer(blob[o : o + n * 4], np.float32).copy()
    o += n * 4
    thr = np.frombuffer(blob[o : o + n * 4], np.float32).copy()
    return snaps, v, ref, thr


# ============================================================
# v4（步进内核 `rust/step_kernel`）：run_spont 的前向子集
# ============================================================
MAGIC_P337 = 0x5153_3338


def pack_p337(
    net,
    hist,
    state,
    scal,
    *,
    scope_pool: bool = False,
    glia: tuple[float, float, float, int] | None = None,
    noise_sigma: float = 0.0,
    noise=None,
    conv: tuple[float, int, np.ndarray] | None = None,
    basin: tuple[float, float] | None = None,
    cur_add=None,
    complex_cfg=None,
) -> bytes:
    """打包一段（4 步或更短）。`net=(w_in, pre, wrec, pid)`，`state` 见 hybrid_engine。

    **v5 扩展（2026-11-28）**：`glia` 与 `noise` 进内核。

    - `glia=(gain, target, tau, mode)`：内核里逐神经元维护慢发放 EMA (`g_slow`)，
      按 `mode` 把因子乘到 `rec`（3）/ 输入（1）/ `leak`（2）上；
    - `noise_sigma` + `noise`：**噪声由 Python 生成**（`torch.Generator(seed+977)`，
      与 `run_spont` 同序同形），内核只做 `nv += sigma * noise[t]` ⇒ 逐位可保
      （内核里没有 RNG，也不需要）。
    - `g_slow` 在 `state` 里跨段结转；输出里带回。
    """
    w_in, pre, wrec, pid = net
    n = int(pid.numel())
    hist = np.ascontiguousarray(hist, np.uint32)
    # **B 由状态决定**，不由 hist 决定：自发期的 hist 是空的（B 照样是 8）
    b = int(np.asarray(state["v"]).size) // max(n, 1)
    steps_in = int(hist.size) // max(b, 1)
    blob = struct.pack(
        "<IIIIIII",
        MAGIC_P337,
        n,
        b,
        steps_in,
        int(scal["steps_sp"]),
        int(w_in.shape[0]),
        int(pre.shape[1]),
    )
    # **f64 的三项**：Python 侧它们是 float（f64），比值与乘积都在 f64 里算完再降型
    blob += struct.pack("<ddd", float(scal["gf"]), float(scal["f_target"]), float(scal["glocal"]))
    blob += struct.pack(
        "<ffff",
        scal["theta"],
        scal["reset"],
        scal["r"],
        scal["rho"],
    )
    blob += struct.pack("<ffff", scal["decay"], scal["tgain"], scal["fat_rho"], scal["om_fat"])
    blob += struct.pack("<fff", scal["pown"], scal["pfat"], scal["pcross"])
    blob += struct.pack("<d", float(state["f_run"]))
    nidx = np.ascontiguousarray(state.get("nidx", np.zeros(0, np.int64)), np.uint32)
    nidx_k = int(nidx.size // n) if n else 0
    blob += struct.pack(
        "<IIII",
        1 if scope_pool else 0,
        int(scal["ref_mode"]),
        1 if scal.get("gain_spont", 0) else 0,
        nidx_k,
    )
    # **v5**：胶质参数（内核头部固定位置）+ 噪声强度
    _g_gain, _g_target, _g_tau, _g_mode = (
        (0.0, 0.0, 100.0, 1)
        if glia is None
        else (float(glia[0]), float(glia[1]), float(glia[2]), int(glia[3]))
    )
    # 顺序：glia_gain / glia_target / glia_tau / noise_sigma（四个 f32）+ glia_mode（u32）
    # 每个都先降到 f32 再打包 —— 内核里是 f32 算术，提前降型才可能与 torch 逐位相同。
    blob += struct.pack(
        "<ffffI",
        float(np.float32(_g_gain)),
        float(np.float32(_g_target)),
        float(np.float32(_g_tau)),
        float(np.float32(noise_sigma)),
        int(_g_mode),
    )
    # **v6：卷积场**（2026-11-28）——核在 Python 里用 torch 算好（逐位），内核只做乘加
    # 注意：`conv_r=0` 时内核仍按 `(2r+1)²=1` 个核值算偏移 ⇒ 这里必须给 1 个占位
    _c_gain, _c_r, _c_k = (
        (0.0, 0, np.zeros(1, np.float32))
        if conv is None
        else (float(conv[0]), int(conv[1]), conv[2])
    )
    _c_k = np.ascontiguousarray(_c_k, np.float32)
    blob += struct.pack("<fI", float(np.float32(_c_gain)), int(_c_r))
    blob += _c_k.tobytes()
    # **v7：多井**（2026-11-28）：`cur -= depth·sin(π·basins·v)`
    _b_depth, _b_pi = (
        (0.0, 0.0) if basin is None else (float(np.float32(basin[0])), float(np.float32(basin[1])))
    )
    blob += struct.pack("<ff", _b_depth, _b_pi)
    # **v9：外置驱动 `cur_add`**（sleeve）：每步加到 cur 上的常数电流（bn 个 f32）
    _ca = (
        np.zeros(0, np.float32)
        if cur_add is None
        else np.ascontiguousarray(cur_add, np.float32).reshape(-1)
    )
    blob += struct.pack("<I", int(_ca.size))
    blob += _ca.tobytes()
    # **v10：复值引擎**（cos/sin 由 torch 预计算，逐位）
    # **v12：慢层**（2026-11-28）：前 n_slow 个神经元的 τ 已在 leak 里，这里只传计数与偏置
    # v13：外加 `g_inh`（全局抑制强度）
    blob += struct.pack(
        "<Iffff",
        int(scal.get("n_slow", 0)),
        float(np.float32(scal.get("slow_bias", 0.0))),
        float(np.float32(scal.get("g_inh", 0.0))),
        # **v16：按池 τ（liquid_mode=3）**：κ 与目标；κ=0 ⇒ 整段不生效
        float(np.float32(scal.get("liquid_kappa", 0.0))),
        float(np.float32(scal.get("liquid_target", 0.06))),
    )
    # **她的更新律**（2026-11-30）：五个固定项，**按 dict 插入顺序**逐个传
    # （累加是浮点加法，不满足结合律，顺序不同末位就可能不同）。
    _terms = []
    for _k, _v in (scal.get("law") or {}).items():
        _ty = LAW_TERM_ID.get(_k)
        if _ty is None or len(_terms) >= 8:
            continue
        _terms.append((_ty, float(np.float32(_v))))
    blob += struct.pack("<I", len(_terms))
    for _ty, _co in _terms:
        blob += struct.pack("<If", _ty, _co)
    # **表达式律**（2026-11-30）：定长字节码 + 常量池。只放行**不依赖 `t`** 的式子
    # （Rust 内核分段跑，`t` 每段从 0 起）；依赖 `t` 的由上层回落 py。
    _lp = scal.get("law_prog")
    _lp_ok = _lp is not None and _lp.rust_ready()[0]
    _code = list(_lp.code) if _lp_ok else []
    _consts = list(_lp.consts) if _lp_ok else []
    blob += struct.pack("<I", len(_code))
    for _w in _code:
        blob += struct.pack("<I", int(_w))
    blob += struct.pack("<I", len(_consts))
    for _f in _consts:
        blob += struct.pack("<f", float(_f))
    blob += struct.pack("<I", 1 if complex_cfg is not None else 0)
    if complex_cfg is not None:
        _cwx, _swx = complex_cfg
        blob += np.ascontiguousarray(_cwx, np.float32).tobytes()
        blob += np.ascontiguousarray(_swx, np.float32).tobytes()
        for key in ("w", "px", "py"):
            blob += np.ascontiguousarray(state[key], np.float32).tobytes()
    for key, dt in (
        ("leak", np.float32),
        ("v", np.float32),
        ("ref", np.float32),
        ("z", np.uint8),
        ("thr", np.float32),
        ("gain", np.float32),
        # **胶质慢状态**：跨段结转（内核里按 bn 存）
        ("g_slow", np.float32),
    ):
        blob += np.ascontiguousarray(state[key], dt).tobytes()
    # **v19**：增益更新内率 `eta_hist`（内核里每 4 步更新一次增益）
    blob += struct.pack("<f", float(np.float32(scal.get("eta_hist", 0.0))))
    blob += np.ascontiguousarray(w_in, np.float32).tobytes()
    blob += hist.reshape(-1).tobytes()  # 批次主序：hist[b*steps_in + t]
    blob += np.ascontiguousarray(state["pace"], np.float32).tobytes()
    blob += np.ascontiguousarray(pre, np.uint32).tobytes()
    blob += np.ascontiguousarray(wrec, np.float32).tobytes()
    blob += np.ascontiguousarray(pid, np.uint32).tobytes()
    fat = np.ascontiguousarray(state["fat"], np.float32)
    nk = int(fat.size) // max(b, 1)  # fat 是 (B, K)；头部要的是 K
    blob += struct.pack("<I", nk)
    blob += fat.tobytes()
    blob += nidx.reshape(-1).tobytes()
    # **噪声块**：本段的每一步 bn 个 f32（没有噪声时空）
    if noise is not None and float(noise_sigma) != 0.0:
        blob += np.ascontiguousarray(noise, np.float32).tobytes()
    return blob


def unpack_p337_out(blob: bytes, n: int, steps: int, b: int = 1):
    bn = b * n
    ln = struct.unpack("<I", blob[:4])[0]
    o = 4
    snaps = np.frombuffer(blob[o : o + ln], np.uint8).copy().reshape(steps, bn)
    o += ln
    v = np.frombuffer(blob[o : o + bn * 4], np.float32).copy()
    o += bn * 4
    ref = np.frombuffer(blob[o : o + bn * 4], np.float32).copy()
    o += bn * 4
    thr = np.frombuffer(blob[o : o + bn * 4], np.float32).copy()
    o += bn * 4
    f_run = struct.unpack("<d", blob[o : o + 8])[0]
    o += 8
    nk = struct.unpack("<I", blob[o : o + 4])[0]
    o += 4
    fat = np.frombuffer(blob[o : o + nk * 4], np.float32).copy()
    o += nk * 4
    g_slow = np.frombuffer(blob[o : o + bn * 4], np.float32).copy()
    o += bn * 4
    # **v18**：逐神经元发放慢 EMA（老内核没有这一段 ⇒ 返回 None）
    f_i = np.frombuffer(blob[o : o + n * 4], np.float32).copy() if len(blob) >= o + n * 4 else None
    o += n * 4
    # **v19**：增益本身（内核里每 4 步更新；Python 只镜像）
    gain = np.frombuffer(blob[o : o + n * 4], np.float32).copy() if len(blob) >= o + n * 4 else None
    o += n * 4
    # **v20**（2026-12-01）：虚部膜电位（老内核没有这一段 ⇒ 返回 None）
    wn = np.frombuffer(blob[o : o + bn * 4], np.float32).copy() if len(blob) >= o + bn * 4 else None
    return {
        "snaps": snaps,
        "v": v,
        "ref": ref,
        "thr": thr,
        "f_run": f_run,
        "fat": fat,
        "g_slow": g_slow,
        "f_i": f_i,
        "gain": gain,
        "w": wn,
    }
