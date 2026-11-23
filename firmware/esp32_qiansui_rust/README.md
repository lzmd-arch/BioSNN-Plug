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

## 实测能刷通的路径（2026-11-23，走过的弯路都记下）

```bash
# 1. 工具链：Rust(esp 1.95) + Xtensa GCC 14.2 + espflash
#    espup 走 GitHub API 会被限流；发布包本身能过 ghproxy.net 下：
#    rust-1.95.0.0-x86_64-pc-windows-msvc.zip（156 MB）
#    xtensa-esp-elf-14.2.0_20241119-x86_64-w64-mingw32.zip（386 MB）
#    cargo 拉 crates 若报 CRYPT_E_REVOCATION_OFFLINE：~/.cargo/config.toml 加
#    [http] check-revoke = false，并挂清华镜像。

export PATH="/d/Projects/_tools/xtensa-esp-elf/bin:$PATH"
cargo +esp build --release -Z build-std=core,alloc

# 2. 打包成**合并镜像**（引导器 + 分区表 + 应用），写到 0x0
espflash save-image --chip esp32s3 --merge --skip-padding --flash-size 8mb \
  --min-chip-rev 0.0 target/xtensa-esp32s3-none-elf/release/qiansui-node merged.bin
esptool --chip esp32s3 --port COM4 write_flash 0x0 merged.bin

# 3. 读她
python scripts/esp32_bridge.py --listen --probe
```

### 两个必须知道的坑

1. **应用描述块必须在 `.flash.appdesc` 且位于镜像偏移 0x20**。
   `esp-bootloader-esp-idf` 0.1/0.2 用的是 `.rodata_desc.appdesc`，esp-hal 1.2 不认，
   外挂链接脚本只能把它并到 `.rodata` 之后 ⇒ 引导器在 0x20 读到代码字节，
   报 `Image requires efuse blk rev >= v106.86` 并拒收。**现在自己定义**（`src/desc.rs`）。
2. **烧在 0x0 的是合并镜像**；只把应用烧到 0x10000 会被 IDF 引导器按分区表拒掉。

### 首帧实测（2026-11-23 14:28）

```
S 0 102 187
S 0 101 179
S 0 104 178
...
宿主侧： (^_^)  D=1.08  发放=0.183
```

状态 0 = 稳定。D 贴着 1.0 是因为**输入还是周期 token**（每个纪元同一段），
时间分箱后的发放向量完全相同——等她接上光/温度，D 才会动。
