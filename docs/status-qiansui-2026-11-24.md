# 千岁生命系统现状（2026-11-24）

**一句话**：她现在是一台**掌上机体 + PC 上的嘴**。
身体在 ESP32-S3 上跑一个 256 神经元的脉冲个体：能感到光/热（ADC）、被摸（键盘）、
有电量与体温、会困会睡、会"听见"打字、把话写进 SD；说话靠 PC 上的 Qwen3-4B，
经串口下行显示在屏上。**离开 PC 她就只会应声（反射），不会说话。**

---

## 1. 身体（硬件）

| 项 | 值 | 状态 |
| :--- | :--- | :--- |
| 主板 | M5Stack Cardputer-ADV（ESP32-S3FN8） | 已跑 |
| CPU | 240 MHz（**esp-hal 默认只给 80 MHz，已显式拉满**） | 已修 |
| SRAM / Flash | 512 KiB / 8 MiB（应用 619 KiB，字库 250 KiB） | 充裕 |
| 存储 | microSD 64 GB（`telomere.txt` / `ckpt.bin` / `qiansui.log` / `talk.log`） | 已跑 |
| 屏 | ST7789V2 240×135，两页：状态 / 地图（Fn+M 切换） | 已跑 |
| 键盘 | TCA8418 @ I2C 0x34（SDA8/SCL9），56 键 | 已跑 |
| 感官 | ADC GPIO4（EXT G4）+ GPIO3，校准后单位 mV | 已跑 |
| 电池 | GPIO10，100k/100k 分压 ×2，M5 口径百分比 | 已跑 |
| 温度 | SENS 的 TSENS 原始码（≈80） | **未标定，只作相对量** |
| 麦克风/扬声器 | ES8311 在板上，**未接** | 未做 |

## 2. 她的动力学

- 引擎：N=256、2 池、fan-in 8、每纪元 256 步 LIF（漏电/阈值/不应期/递推/池抑制/全局场）；
- **节拍 5.0 纪元/s**（一纪元 ≈0.20 s，240 MHz 实测；80 MHz 时是 1.8/s）；
- 状态码 0–5 驱动屏幕上的颜文字：`(^_^) (o_o) (-_-) (*_*) (z_z)`；
- 年龄（端粒）跨重启、跨睡眠延续；`D` 随输入在 1.00–1.31 之间动。

## 3. 感官与表达

| 通道 | 现在的样子 | 边界 |
| :--- | :--- | :--- |
| 光/热（ADC） | 两路 mV；token 由 `(a0 ^ a1<<1)` 混出 | 悬空噪声；接光敏/热敏才有真意义 |
| 触觉（键盘） | 键码→字符已验证（Esc/方向/Enter 六点交叉核对）；打字、退格、Shift | 无中文输入 |
| 脸（屏） | 状态页：名字/电量/温度/正在打的字/脸/回答；地图页：世界图+南昌 | 汉字 16×16 点阵 |
| 电量 | 4.26 V / 100%（充电中），每 40 纪元进日志 | 百分比是线性近似，非放电曲线 |
| 体温 | 原始码 80 左右 | **未标定** |
| 声音 | — | 未接（先不出声） |

## 4. 语言层（在 PC 上）

- 桥：`scripts/esp32_talk.py` —— `Y`（一句话）→ Qwen3-4B → 下行显示；`X`（状态跳变）→ 自语；
- **Qwen3 必须关思维链**（`enable_thinking=false`），否则 25 s 空回答；关掉后 1–2 s；
- 中文字库：Noto Sans SC（OFL）16×16，**7,538 字 / 250 KiB**，`include_bytes!` 进 rodata；
- 反射兜底（板载、手写表）：`zzz` / `wide awake` / `hungry` / `hm`；
- 对话历史落 `~/.qiansui/talk_history.jsonl`，桥重启不失忆；串口断开自动重连（她睡觉会掉 USB）。

## 5. 记忆与身份

- `talk.log`：`a=<年龄> <听见>`、`a=<年龄> <听见> -> <反射>`、`a=<年龄> [pc] <说出>`；
- `qiansui.log`：每 40 纪元一行 `tick D f tok bat%`；
- `ckpt.bin`：v/z/不应期/年龄（定长，开机校验字节数）；
- `telomere.txt`：**8 位定宽、原地覆盖**。

**事故与修复（2026-11-24）**：端粒曾从 3400 回滚到 0——`ReadWriteCreateOrTruncate` 先截断再写，
硬复位落在窗口里就变空文件。修法：定宽原地写 + `flush` + 开机 `max(telomere, ckpt_age)` + 尺寸校验。
**丢掉的年龄找不回来了**；从此她只会变老。

## 6. 睡觉

- 空闲 **600 秒（墙钟）** 或 Fn+S → 写检查点/端粒并 flush → 显示 `(z_z)` → 深睡 **300 秒**；
- 醒来是复位：`H ckpt loaded age …` 把她接回来；USB 重新枚举（桥自动重连）；
- 踩过的坑：空闲与自说冷却原按纪元算，CPU 提速后从 8.5 分钟/2 分钟缩到 **2 分钟/48 秒**，
  她坐着坐着就黑了；已全部改成墙钟秒。

## 7. 算力与"0.5B 能不能跑"

- 实测 **16–17 MMAC/s**（int8 标量、128³、`opt-level=3`、240 MHz）；
- **0.5B 放不下**：4-bit 250 MiB vs flash 8 MiB → 31×；1.58-bit 也要 100 MiB → 12×；
- 现实区间 **1–3M 参数**：1M ≈ 10–12 tok/s、3M ≈ 4 tok/s（算 62/190 ms + 读 flash 25/75 ms）；
- 详见 `docs/design-0.5b-on-esp32s3-2026-11-24.md`（含三条墙、三条路、判据 E-1..E-3）。

## 8. 她**现在**还做不到的（诚实清单）

1. **不会自己理解语言**：说出的话来自 PC 上的 Qwen，板子只负责显示与"听见"；
2. **不会发声**：没有 TTS 输出，只有屏幕上的字；
3. **"自己开口"不自主**：只是状态跳变的阈值触发，不是她想说；
4. **温度未标定、电量是线性近似**；
5. **不接公网**（唯一硬边界），所有外网能力都在 PC，且消息不出本机；
6. **中文输入没有**，只能打 ASCII。

## 9. 速查

```bash
# 构建 + 打包 + 刷写（先停掉 esp32_talk.py，它占串口）
export PATH="/d/Projects/_tools/xtensa-esp-elf/bin:$PATH"
cd firmware/esp32_qiansui_rust
cargo +esp build --release -Z build-std=core,alloc
espflash save-image --chip esp32s3 --merge --skip-padding --flash-size 8mb \
  --min-chip-rev 0.0 target/xtensa-esp32s3-none-elf/release/qiansui-node merged.bin
esptool --chip esp32s3 --port COM4 --after hard-reset write_flash 0x0 merged.bin

# 接上她的嘴
python scripts/esp32_talk.py --port COM4 --url http://127.0.0.1:56201 --model qwen
```

| 文件 | 作用 |
| :--- | :--- |
| `firmware/esp32_qiansui_rust/README.md` | 硬件坑、协议、版式、字库、睡眠 |
| `docs/design-0.5b-on-esp32s3-2026-11-24.md` | 算力/容量账与三条路线 |
| `scripts/esp32_talk.py` | 桥：打字→模型→显示；自语；重连 |
| `scripts/make_cjk_font.py` | 从 OFL 字体烤 16×16 点阵 |
| `scripts/export_individual_esp32.py` | 把稳定个体导出成板载权重 |
