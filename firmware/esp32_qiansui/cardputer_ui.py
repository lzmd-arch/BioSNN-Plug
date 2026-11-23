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


def _card(x, y, w, h, color):
    """圆角卡片：官方 UI 的样子是"深底 + 卡片"，不用满屏白字。"""
    M5.Lcd.fillRoundRect(x, y, w, h, 6, color)


def draw():
    if not _HAS_M5:
        return
    try:
        online = time.ticks_diff(time.ticks_ms(), _last_rx) < 5000
        M5.Lcd.fillScreen(0x1082)  # 深底
        # 顶栏：名字 + 状态点
        _card(4, 4, 232, 22, 0x2104)
        M5.Lcd.setTextColor(0xFFFF, 0x2104)
        M5.Lcd.setTextSize(2)
        M5.Lcd.setCursor(12, 8)
        M5.Lcd.print("Qiansui")
        M5.Lcd.fillCircle(196, 15, 4, 0x07E0 if online else 0xF800)
        M5.Lcd.setTextSize(1)
        M5.Lcd.setCursor(206, 11)
        M5.Lcd.print("link" if online else "lost")
        # 电量卡（左）与温度卡（右）
        _card(4, 30, 112, 26, 0x2104)
        _card(124, 30, 112, 26, 0x2104)
        M5.Lcd.setTextColor(0xFFFF, 0x2104)
        b = BATT if BATT >= 0 else 0
        M5.Lcd.setCursor(10, 33)
        M5.Lcd.print("BAT")
        M5.Lcd.drawRect(34, 34, 40, 10, 0xFFFF)
        M5.Lcd.fillRect(35, 35, max(0, min(38, b * 38 // 100)), 8, 0x07E0 if b > 25 else 0xF800)
        M5.Lcd.setCursor(80, 33)
        M5.Lcd.print(f"{BATT if BATT >= 0 else '?'}%")
        M5.Lcd.setCursor(130, 33)
        M5.Lcd.print(f"TEMP {temps[0]}C")
        # 颜文字卡（大）
        _card(4, 60, 232, 46, 0x2104)
        M5.Lcd.setTextSize(4)
        M5.Lcd.setCursor(76, 66)
        M5.Lcd.print(FACES.get(_state, "(o_o)"))
        # 两根细条
        M5.Lcd.setTextSize(1)
        M5.Lcd.setTextColor(0xBDF7, 0x1082)
        M5.Lcd.setCursor(6, 112)
        M5.Lcd.print("D ")
        M5.Lcd.drawRect(20, 112, 120, 8, 0x4208)
        M5.Lcd.fillRect(21, 113, int(max(0.0, min(1.0, (_d / 100.0 - 1.0) / 2.0)) * 118), 6, 0x07FF)
        M5.Lcd.setCursor(146, 112)
        M5.Lcd.print(f"{_d / 100.0:.2f}")
        M5.Lcd.setCursor(6, 124)
        M5.Lcd.print("f ")
        M5.Lcd.drawRect(20, 124, 120, 8, 0x4208)
        M5.Lcd.fillRect(21, 125, int(min(1.0, _fire / 100.0 / 0.3) * 118), 6, 0xFD20)
        M5.Lcd.setCursor(146, 124)
        M5.Lcd.print(f"{_fire / 100.0:.3f}")
        t = time.ticks_ms() // 1000
        M5.Lcd.setCursor(196, 124)
        M5.Lcd.print(f"{t // 60:02d}:{t % 60:02d}")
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
