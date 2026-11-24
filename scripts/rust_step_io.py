"""Rust 步进内核的打包/解包（spec §8.1 的实现件，2026-11-24）。

只做**字节**：把 (v, ref, z, drive, 参数) 打成内核认识的二进制，再解回数组。
自检：往返一致（pack→unpack 逐位相同）。
"""

from __future__ import annotations

import struct

import numpy as np

MAGIC_P35 = 0x5153_5435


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
    return {"v": v, "ref": ref, "z": z, "thr": thr, "drive": drive, "gf": gf, "nslow": nslow, "slowb": slowb}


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
