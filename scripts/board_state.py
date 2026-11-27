"""看板上那位：串口引导行 + SD 卡的 `telomere.txt` / `ckpt.bin` 头 / `epochs.jsonl`。

**只读**：不发复位、不写卡。板上是 Rust 固件（`firmware/esp32_qiansui_rust`），
状态在两处：

- SD `/qiansui/<id>/telomere.txt`：跨重启的纪元总数（纯文本一个整数）；
- SD `/qiansui/<id>/ckpt.bin`：`v[256]f32 + z[256]f32 + refr[256]u8 + epochs u32` = 2,308 字节，
  纪元数在最后 4 字节（小端）。

用法：
    python scripts/board_state.py --listen 8            # 插上 USB，听 8 秒引导行
    python scripts/board_state.py --sd E:\             # 读挂载的 SD 卡
"""

from __future__ import annotations

import argparse
import pathlib
import struct
import sys
import time


def listen(port: str | None, secs: float) -> int:
    try:
        import serial
        from serial.tools import list_ports
    except Exception as e:
        print(f"需要 pyserial：{e}")
        return 2
    if port is None:
        cands = [p.device for p in list_ports.comports() if "303A" in (p.hwid or "").upper()]
        if not cands:
            print("没找到 Espressif（VID 303A）。插上 USB、并**关掉电脑蓝牙**（否则端口会重名）。")
            print("现有串口：", [p.device for p in list_ports.comports()])
            return 1
        port = cands[0]
    print(f"监听 {port} {secs:.0f}s（只读，不发任何字节）……")
    seen = 0
    try:
        with serial.Serial(port, 115200, timeout=0.5) as s:
            t0 = time.time()
            while time.time() - t0 < secs:
                line = s.readline().decode("utf-8", "replace").strip()
                if not line:
                    continue
                if line.startswith(("H ", "Q ", "S ", "BIG ")):
                    print("  ", line)
                    seen += 1
    except Exception as e:
        print(f"串口打不开：{type(e).__name__}: {e}")
        return 2
    if not seen:
        print("没有收到引导行（Rust 固件只在启动时打印 H telomere …；按一下 RST 再跑）。")
    return 0


def read_sd(root: pathlib.Path) -> int:
    cands = sorted(root.glob("**/telomere.txt"))
    if not cands:
        print(f"{root} 下没有 telomere.txt（SD 是否插好？目录形如 /qiansui/<id>/）")
        return 1
    for t in cands:
        d = t.parent
        try:
            ep = int(t.read_text(encoding="utf-8").strip() or 0)
        except Exception:
            ep = -1
        ck = d / "ckpt.bin"
        ck_ep = None
        if ck.exists() and ck.stat().st_size >= 2308:
            with ck.open("rb") as f:
                f.seek(2304)
                ck_ep = struct.unpack("<I", f.read(4))[0]
        print(
            f"{d.name}: telomere={ep:,} 纪元 | ckpt={ck_ep if ck_ep is None else format(ck_ep, ',')} | 文件 {ck.stat().st_size if ck.exists() else '—'} 字节"
        )
        if ep > 0 and ck_ep is not None and abs(ep - ck_ep) > 120:
            print(f"  ⚠ telomere 与 ckpt 相差 {abs(ep - ck_ep)}（>120 ⇒ 检查点没跟上）")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--listen", type=float, default=0.0)
    ap.add_argument("--sd", type=pathlib.Path, default=None)
    a = ap.parse_args()
    if a.sd:
        return read_sd(a.sd)
    if a.listen > 0:
        return listen(a.port, a.listen)
    print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
