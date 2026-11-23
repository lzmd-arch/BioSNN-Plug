"""M5Stack Cardputer-ADV（ESP32-S3，UiFlow2/MicroPython）上的节点脚本。

**为什么另写一份**：这块板子实测是 `M5Stack Cardputer-ADV(UiFlow2)`（USB VID 303A:PID 8120），
跑的是 MicroPython 固件——不需要编译 Arduino，把本文件拷进去用 REPL 运行即可
（UiFlow2 桌面端、"文件"页，或用 `mpremote`）。

协议与 Arduino 版一致（`scripts/esp32_bridge.py` 两边通用）：
    输出：Q <ms> <adc0> <adc1> <temp×10>
    输入：L <0-255> / P <ms> / ? / R
Cardputer 的"灯"用屏幕亮度替代（它有屏、没有用户 LED 可依赖）。
"""

import time

try:  # UiFlow2 自带
    import M5  # type: ignore

    _HAS_M5 = True
except Exception:
    _HAS_M5 = False

try:
    from machine import ADC, Pin  # type: ignore
except Exception:
    ADC = None  # type: ignore
    Pin = None  # type: ignore


def _read_adc(pin):
    if ADC is None:
        return 0
    try:
        a = ADC(Pin(pin))
        try:
            a.atten(ADC.ATTN_11DB)
        except Exception:  # noqa: SIM105  # MicroPython 没有 contextlib.suppress
            pass
        return int(a.read())
    except Exception:
        return 0


def _temp():
    try:
        import esp32  # type: ignore

        return int(esp32.raw_temperature())
    except Exception:  # noqa: SIM105
        return 250


def _brightness(v):
    """0-255 → 屏幕亮度（0-100）。没有屏就什么都不做。"""
    if not _HAS_M5:
        return
    try:
        M5.Lcd.setBrightness(max(0, min(100, int(v) * 100 // 255)))
    except Exception:
        pass


def main():
    if _HAS_M5:
        try:
            M5.begin()
            M5.Lcd.fillScreen(0)
            M5.Lcd.setTextColor(0xFFFFFF, 0)
            M5.Lcd.setTextSize(2)
        except Exception:
            pass
    buf = b""
    t_last = time.ticks_ms()
    print("H qiansui-cardputer v1")
    while True:
        # ---- 命令（按行） ----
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
                    c = line[0]
                    if c == "L":
                        v = int("".join(x for x in line[1:] if x.isdigit()) or 0)
                        _brightness(v)
                        print("A L", max(0, min(255, v)))
                    elif c == "P":
                        ms = int("".join(x for x in line[1:] if x.isdigit()) or 100)
                        _brightness(255)
                        time.sleep_ms(ms)
                        _brightness(0)
                        print("A P", ms)
                    elif c == "?":
                        print("H cardputer-led=brightness")
                    elif c == "R":
                        print("A R")
                        time.sleep_ms(50)
                        try:
                            import machine

                            machine.reset()
                        except Exception:
                            pass
                    else:
                        print("E unknown", c)
            else:
                buf += ch.encode()
        # ---- 采样 ----
        now = time.ticks_ms()
        if time.ticks_diff(now, t_last) >= 200:
            t_last = now
            print("Q", now, _read_adc(1), _read_adc(2), _temp())


if __name__ == "__main__":
    main()
