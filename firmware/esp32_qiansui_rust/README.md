# 千岁外设节点（Rust / esp-hal，ESP32-S3）

协议与 `firmware/esp32_qiansui/` 两版一致：`scripts/esp32_bridge.py` 通用。

## 为什么选 Rust

- 任务极小（ADC / PWM / 几行串口），`no_std` 二进制约 200 KB，启动毫秒级、无解释器；
- **将来若要把她的脉冲动力学放到板子上**（板载推理），C/CUDA/Rust 才是那条路——现在先把最小节点用同一语言立住。

## 工具链（Xtensa 需要 Espressif 的 Rust 分支）

```bash
# 一次性：装 espup 与 esp32s3 工具链（约 1–2 GB）
cargo install espup espflash
espup install            # 装 xtensa-esp32s3-none-elf
# Windows 上要 source 环境变量脚本（espup 会在 %USERPROFILE%\.espressif 生成）
```

## 构建与刷写

```bash
cd firmware/esp32_qiansui_rust
cargo build --release
espflash flash --chip esp32s3 --monitor target/xtensa-esp32s3-none-elf/release/qiansui-node
```

**刷写前提**：板子要能进 ROM 下载模式——**按住 BOOT/G0，再按 RST，然后松开 G0**。
目前这块 Cardputer 的 USB CDC 不响应（出厂固件在跑自己的界面），
所以刷机前必须先做这个物理动作；这一步与用哪种语言无关。

## 已知待接的线

- **ADC**：本机没有接传感器，代码里先报 0；接好光敏/麦克风后再换成 `esp_hal::adc::Adc`；
- **PWM**：现在按数字高低电平驱动；要连续亮度就用 `esp_hal::ledc`；
- **温度**：`esp_hal` 的内部温度传感器 API 随版本变化，暂报固定值。
