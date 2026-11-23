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
    """`Q <ms> <a0> <a1> <t×10> [batt%]` → dict；其它行（H/A/E）原样返回。"""
    parts = line.strip().split()
    if not parts:
        return None
    if parts[0] == "Q" and len(parts) >= 5:
        try:
            rec = {
                "kind": "sample",
                "ms": int(parts[1]),
                "adc0": int(parts[2]),
                "adc1": int(parts[3]),
                "temp_c": int(parts[4]) / 10.0,
            }
            if len(parts) >= 6:
                rec["battery"] = int(parts[5])
            return rec
        except ValueError:
            return None
    return {"kind": "text", "text": line.strip()}


def state_id(d: float, firing: float, energy: float = 1.0, valence: float = 0.0) -> int:
    """她的状态 → 颜文字编号（与 `cardputer_ui.py` 的 FACES 对应）。"""
    if firing < 0.002:
        return 5  # 睡眠/几乎不发
    if energy < 0.35 or valence < -0.45:
        return 3  # 难受 / 低能量
    if d >= 2.2:
        return 4  # 高维活跃
    if d >= 1.6:
        return 1  # 漂移
    if firing < 0.01:
        return 2  # 冻结/低活动
    return 0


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
    ap.add_argument("--ui", action="store_true", help="给她屏幕推状态（S 行）+ 收电量")
    ap.add_argument(
        "--listen",
        action="store_true",
        help="**板子是她**：只收板子发来的 S 行（状态/D/发放），本机显示与存档",
    )
    ap.add_argument("--from", dest="src", default="", help="从 result.json 的末纪元取她的状态")
    ap.add_argument("--interval", type=float, default=2.0, help="--ui 的推送间隔（秒）")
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
    # **--ui**：从她的日志里取末纪元状态，隔一会儿推一次 S 行
    ui_state = None
    if a.ui:
        if a.src:
            rr = json.loads(pathlib.Path(a.src).read_text(encoding="utf-8"))
            lg = [x for x in rr.get("log", []) if isinstance(x, dict)]
            if lg:
                last = lg[-1]
                ui_state = (
                    last.get("D", 1.0),
                    last.get("firing", 0.0),
                    last.get("E", 1.0),
                    last.get("valence", 0.0),
                )
        if ui_state is None:
            print("（--ui 没有可用的状态源：给 --from result.json）")
            ui_state = (1.4, 0.02, 1.0, 0.0)
        sid = state_id(*ui_state)
        _s_line = f"S {sid} {int(ui_state[0] * 100)} {int(ui_state[1] * 1000)}" + chr(10)
        ser.write(_s_line.encode())
        print(f"推送状态 {sid} D={ui_state[0]:.2f} 发放={ui_state[1]:.3f}")
    if a.listen:
        # 方向反过来：板子跑个体，本机只旁观
        faces = {
            0: "(^_^)",
            1: "(o_o)",
            2: "(-_-)",
            3: "(T_T)",
            4: "(*_*)",
            5: "(z_z)",
            6: "(o_O)?",
        }
        t0 = time.time()
        n = 0
        while time.time() - t0 < a.seconds:
            line = ser.readline().decode("utf-8", "replace").strip()
            if not line:
                continue
            if line.startswith("S "):
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        st, d, fr = int(parts[1]), int(parts[2]) / 100.0, int(parts[3]) / 1000.0
                    except ValueError:
                        continue
                    n += 1
                    print(f"{faces.get(st, '(o_o)')}  D={d:.2f}  发放={fr:.3f}")
                    if log is not None:
                        rec = {
                            "kind": "state",
                            "state": st,
                            "d": d,
                            "firing": fr,
                            "ms": int(time.time() * 1000),
                        }
                        _rec_line = json.dumps(rec, ensure_ascii=False) + chr(10)
                        with log.open("a", encoding="utf-8", newline=chr(10)) as fh:
                            fh.write(_rec_line)
            elif a.probe:
                print(line)
        ser.close()
        print(f"收到 {n} 行状态 → {log if log else '（未存档）'}")
        return 0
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
