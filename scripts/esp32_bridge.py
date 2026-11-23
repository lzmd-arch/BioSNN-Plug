"""千岁的外设节点：ESP32 串口驱动（只走串口，不联网）。

她这一侧：
- **输入**：ESP32 每 200 ms 报一行 `Q <ms> <adc0> <adc1> <temp×10>` → 变成她的 token；
- **输出**：她的 D 与发放 → LED 亮度（她"发光"的强度）。

用法：
    python scripts/esp32_bridge.py --probe            # 看它报什么
    python scripts/esp32_bridge.py --drive 10         # 用合成读数驱动 LED 十秒
    python scripts/esp32_bridge.py --log out.jsonl    # 收数据并存档
    python scripts/esp32_bridge.py --simulate         # 从 stdin 喂行（无硬件也能测解析）
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

try:
    import serial  # type: ignore
    import serial.tools.list_ports as _lp  # type: ignore
except Exception:  # 无 pyserial 时只有 --simulate 可用
    serial = None
    _lp = None


def find_port() -> str | None:
    """按 Espressif 的 VID（303A）找；找不到就交给调用方显式给 --port。"""
    if _lp is None:
        return None
    for p in _lp.comports():
        if getattr(p, "vid", None) == 0x303A:
            return p.device
    return None


def parse_line(line: str) -> dict | None:
    """`Q <ms> <a0> <a1> <t×10>` → dict；其它行（H/A/E）原样返回。"""
    parts = line.strip().split()
    if not parts:
        return None
    if parts[0] == "Q" and len(parts) >= 5:
        try:
            return {
                "kind": "sample",
                "ms": int(parts[1]),
                "adc0": int(parts[2]),
                "adc1": int(parts[3]),
                "temp_c": int(parts[4]) / 10.0,
            }
        except ValueError:
            return None
    return {"kind": "text", "text": line.strip()}


def to_tokens(s: dict, vocab: int = 64) -> list[int]:
    """把一次采样变成她的 token（与其它文本通道同口径：字符 % vocab）。

    三个量各归一到一个字符：光（adc0）、声/触（adc1）、温度。
    """
    a0 = s.get("adc0", 0) / 4095.0
    a1 = s.get("adc1", 0) / 4095.0
    t = max(0.0, min(1.0, (s.get("temp_c", 25.0) - 10.0) / 50.0))
    chars = "0123456789abcdef"
    out = [chars[int(a0 * 15)], chars[int(a1 * 15)], chars[int(t * 15)]]
    return [ord(c) % vocab for c in out]


def duty_for(d: float, firing: float) -> int:
    """她的 D（1–3）决定亮度；发放加一个脉冲分量。"""
    base = max(0.0, min(1.0, (float(d) - 1.0) / 2.0))
    pulse = max(0.0, min(1.0, float(firing) / 0.1)) * 0.3
    return int(max(0.0, min(1.0, base + pulse)) * 255)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--drive", type=float, default=0.0, help="用合成读数驱动 LED 多少秒")
    ap.add_argument("--log", default="")
    ap.add_argument("--simulate", action="store_true")
    a = ap.parse_args()
    log = pathlib.Path(a.log) if a.log else None
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
    if a.simulate:
        for line in sys.stdin:
            rec = parse_line(line)
            if rec is None:
                continue
            if rec["kind"] == "sample":
                rec["tokens"] = to_tokens(rec)
            print(json.dumps(rec, ensure_ascii=False))
        return 0
    if serial is None:
        print("没有 pyserial：只能 --simulate")
        return 2
    port = a.port or find_port()
    if not port:
        print("没找到 Espressif 串口（VID 303A）；用 --port COMx 指定")
        return 2
    ser = serial.Serial(port, a.baud, timeout=1)
    print(f"打开 {port} @ {a.baud}")
    t0 = time.time()
    n = 0
    while time.time() - t0 < (a.drive or a.seconds):
        line = ser.readline().decode("utf-8", "replace")
        rec = parse_line(line)
        if rec is None:
            continue
        if rec["kind"] == "sample":
            rec["tokens"] = to_tokens(rec)
            n += 1
            if a.probe:
                print(json.dumps(rec, ensure_ascii=False))
            if log is not None:
                with log.open("a", encoding="utf-8", newline="\n") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if a.drive:
                # 合成一次"她的状态"：D 在 1–3 之间慢慢摆，发放成脉冲
                d = 2.0 + 0.9 * ((n % 20) / 20.0 * 2 - 1)
                firing = 0.02 + 0.05 * ((n % 5) == 0)
                ser.write(f"L {duty_for(d, firing)}\n".encode())
        elif a.probe:
            print(rec)
    ser.close()
    print(f"收到 {n} 个采样 → {log if log else '（未存档）'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
