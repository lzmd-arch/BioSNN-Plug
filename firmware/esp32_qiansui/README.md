# 千岁的外设节点（M5Stack Cardputer-ADV，ESP32-S3）

**这台机器**：ESP32-S3 QFN56 rev0.2、240 MHz、**8 MB 内置 flash（GD）**、Wi-Fi/BT5、
USB `VID 303A`（出厂固件时 `PID 8120`；下载模式 `PID 1001`）、MAC `3c:0f:02:ea:14:84`。

## 目录

| 文件 | 语言 | 用途 |
| :--- | :--- | :--- |
| `cardputer_ui.py` | MicroPython | **完整界面**：电量/温度/颜文字/D 与发放双条/失联提示 |
| `cardputer_node.py` | MicroPython | 最小节点（无界面）：ADC + 屏幕亮度 + 协议 |
| `esp32_qiansui.ino` | Arduino | 通用节点（若刷 Arduino 核心） |
| `../esp32_qiansui_rust/` | Rust (esp-hal) | 同一个协议；显示待工具链与引脚确认 |

## 协议（宿主：`scripts/esp32_bridge.py`）

```
她 → 板：  S <state> <D×100> <发放×1000>          状态（颜文字）
           L <0-255>  /  P <ms>  /  ?  /  R        灯 / 闪 / 问 / 复位
板 → 她：  Q <ms> <adc0> <adc1> <温度×10> <电量%>
```

颜文字：0 `(^_^)` / 1 `(o_o)` / 2 `(-_-)` / 3 `(T_T)` / 4 `(*_*)` / 5 `(z_z)` / 6 `(o_O)?`（失联）

## 刷写（实测路径）

1. **进下载模式**：按住 BOOT/G0 → 按一下 RST → 松开 BOOT。设备变 `PID 1001`；
2. **关掉电脑蓝牙**（否则它的 COM 端口会和板子重名，出现"幽灵端口" `FileNotFoundError`）；
3. `esptool --port COMx --chip esp32s3 flash-id` 确认连得上；
4. 刷：MicroPython 用 `esptool write_flash 0x0 <fw.bin>`；Rust 用 `espflash flash --chip esp32s3`。
