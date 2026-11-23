"""千岁的 Cardputer 界面（MicroPython / M5Unified，UiFlow2 固件上直接跑）。

屏幕 240×135：
    ┌──────────────────────────┐
    │ 千岁   ● 链  电量 87%     │
    │                          │
    │        (^_^)             │  ← 她的状态（颜文字）
    │                          │
    │ 维度 ████░░  发放 ██░░░   │
    │ 24.8°C   uptime 00:12:34 │
    └──────────────────────────┘

协议（与 esp32_bridge.py 一致）：
   收：S <state> <D×100> <发放×1000>   她的状态
       L/P/?/R                         灯 / 闪 / 问 / 复位
   发：Q <ms> <adc0> <adc1> <temp×10> <电量%>
"""

import time

try:
    import M5  # type: ignore

    _HAS_M5 = True
except Exception:
    _HAS_M5 = False

#: 状态 → 颜文字（**只用 ASCII**：屏幕字体不一定有中文/全角括号）
FACES = {
    0: "(^_^)",   # stable
    1: "(o_o)",   # drift
    2: "(-_-)",   # frozen / 低活动
    3: "(T_T)",   # 难受 / 低能量
    4: "(*_*)",   # 高维、活跃
    5: "(z_z)",   # 睡眠
    6: "(o_O)?",  # 失联
}

_state = 0
_d = 150
_fire = 20
_last_rx = time.ticks_ms()
BATT = -1


def _battery():
    if not _HAS_M5:
        return -1
    try:
        return int(M5.Power.getBatteryLevel())
    except Exception:
        return -1


def _bar(v, width=8):
    v = max(0.0, min(1.0, v))
    n = int(round(v * width))
    return "#" * n + "." * (width - n)


def draw():
    if not _HAS_M5:
        return
    try:
        M5.Lcd.fillScreen(0)
        M5.Lcd.setTextColor(0xFFFFFF, 0)
        M5.Lcd.setTextSize(2)
        M5.Lcd.setCursor(6, 4)
        M5.Lcd.print("Qiansui")
        M5.Lcd.setTextSize(1)
        M5.Lcd.setCursor(150, 6)
        online = time.ticks_diff(time.ticks_ms(), _last_rx) < 5000
        M5.Lcd.print(("* link" if online else "o lost"))
        M5.Lcd.setCursor(6, 22)
        M5.Lcd.print(f"bat {BATT if BATT >= 0 else '?'}%  {temps[0]}C")
        # 颜文字：大号
        M5.Lcd.setTextSize(3)
        M5.Lcd.setCursor(70, 44)
        M5.Lcd.print(FACES.get(_state, "(o_o)"))
        # 两根条
        M5.Lcd.setTextSize(1)
        M5.Lcd.setCursor(6, 96)
        M5.Lcd.print(f"D  {_bar((_d / 100.0 - 1.0) / 2.0)} {_d / 100.0:.2f}")
        M5.Lcd.setCursor(6, 108)
        M5.Lcd.print(f"fr {_bar(min(_fire / 100.0 / 0.3, 1.0))} {_fire / 100.0:.3f}")
        M5.Lcd.setCursor(6, 122)
        t = time.ticks_ms() // 1000
        M5.Lcd.print(f"up {t // 3600:02d}:{(t % 3600) // 60:02d}:{t % 60:02d}")
    except Exception:
        pass


temps = [0]


def main():
    global _state, _d, _fire, _last_rx, BATT
    if _HAS_M5:
        try:
            M5.begin()
            M5.Lcd.setRotation(1)
            M5.Lcd.fillScreen(0)
        except Exception:
            pass
    print("H qiansui-cardputer-ui v1")
    buf = b""
    last_draw = time.ticks_ms()
    last_q = time.ticks_ms()
    while True:
        # ---- 读命令 ----
        try:
            import sys

            ch = sys.stdin.read(1)
        except Exception:
            ch = None
        if ch:
            if ch in ("\n", "\r"):
                line = buf.decode("utf-8", "replace").strip()
                buf = b""
                if line:
                    parts = line.split()
                    if parts[0] == "S" and len(parts) >= 4:
                        try:
                            _state = int(parts[1])
                            _d = int(parts[2])
                            _fire = int(parts[3])
                            _last_rx = time.ticks_ms()
                        except ValueError:
                            pass
                    elif parts[0] == "L":
                        try:
                            M5.Lcd.setBrightness(max(0, min(100, int(parts[1]) * 100 // 255)))
                        except Exception:
                            pass
                    elif parts[0] == "R":
                        print("A R")
            else:
                buf += ch.encode()
        now = time.ticks_ms()
        if time.ticks_diff(now, last_draw) >= 300:
            last_draw = now
            BATT = _battery()
            draw()
        if time.ticks_diff(now, last_q) >= 1000:
            last_q = now
            try:
                t = int(25)
                print("Q", now, 0, 0, t, BATT)
            except Exception:
                pass


if __name__ == "__main__":
    main()
