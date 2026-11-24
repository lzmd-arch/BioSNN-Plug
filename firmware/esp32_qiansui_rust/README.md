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

## 电池与 ADC（2026-11-24）

**硬件**（Cardputer-ADV 官方原理图 v1.0）：电池 1750 mAh，`BAT_IN` 经 **R8/R12 各 100 kΩ**
分压到模块的 **G10（GPIO10 / ADC1_CH9）**，分压点还有 C10 100 nF。所以
**电池电压 = 分压点电压 × 2**。M5Unified 的配置与之一致（ADC1、GPIO10、ratio 2.0）。

**必须用校准方案，否则读数是废数**：

```rust
let mut bat = adc_cfg.enable_pin_with_cal::<_, AdcCalCurve<esp_hal::peripherals::ADC1<'_>>>(
    peripherals.GPIO10, Attenuation::_11dB);
// read_oneshot 的返回值单位是 **mV**（不是 0..4095 的裸码）
```

实测对照（同一块板、同一次上电）：

| 状态 | 不校准 `enable_pin` | 校准 `enable_pin_with_cal` |
| :--- | :--- | :--- |
| GPIO10（电池分压点） | 4095（像"脚没接"） | **2131 mV → 电池 4.26 V** |
| GPIO9（I2C SCL，3.3 kΩ 上拉） | 4095 | 3194 mV |
| 把 GPIO4 驱动到 0 V | ≈1941（四种衰减都一样） | 0 |
| 把 GPIO4 驱动到 3.3 V | 4095 | 4095 |

不校准那一路在 S3 上是**偏置和量程都不对**，四种衰减（0/2.5/6/12 dB）下同一个 0 V
读数都在 1700 上下——**不要用"读到 4095 就说脚没接"来下结论**，先看是不是没校准。

**TSENS 与 ADC 共用 SENS**：`tsens_raw()` 末尾按 IDF 的 `temperature_sensor_ll_power_down`
把 TSENS 关掉（`power_up` / `power_up_force` / `xpd_force` / `tsens_clk_en` 全清零）。
读温度的原始码约 **81–82**，**未标定，只当相对量**。

**她的感官**：**GPIO4 / GPIO3** 两路（都从 EXT 排针上露出来），token 取
`(a0 ^ (a1 << 1)) & 63`，校准之后单位是 mV。

- **A 路 2026-11-24 从 GPIO1 换成了 GPIO4**：GPIO1 在这块 ADV 上恒读 3194 mV
  （被 3.3 V 网络钉死），拿它当感官等于永远同一个输入——她的 D 也就一直贴 1.0；
- 换到 GPIO4 之后（悬空，几百 mV 抖动）60 秒实测：**D 1.00–1.31（均值 1.05、标准差 0.06）**，
  发放 0.150–0.207，**输入第一次真的在变**；
- 接上光敏/热敏，D 就会跟着房间走。

**日志**：`qiansui.log` 每 40 纪元一行，`tick=… D=… f=… tok=… bat=N%`——
电量也进日志，她的体力和她自己的状态能对着看。

**状态页**显示 `bat N%  XXXXmV`（百分比按 M5 口径：≈3.30 V 空、≈4.10 V 满，线性夹紧。
插着 USB 时读到的是充电电压，接近满格）。

## 键盘（TCA8418，2026-11-24）

**硬件**：ADV 把 56 键接到 **TCA8418**（不是 GPIO 矩阵扫描），I2C 地址 **0x34**，
**SDA=GPIO8 / SCL=GPIO9**，INT=GPIO11（我们不用中断，轮询就够——一纪元一次）。

**用的寄存器**：

| 寄存器 | 作用 |
| :--- | :--- |
| `0x01 CFG` | 我们写 `0x03`：bit0 AI（事件地址自增）+ bit1 KE_IEN（允许按键事件） |
| `0x02 INT_STAT` | 写 1 清中断 |
| `0x03 KEY_LCK_EC` | 低 4 位 = FIFO 里待读事件数 |
| `0x04 KEY_EVENT_A` | 事件：bit7=按下(1)/松开(0)，低 7 位 = 键码 1..80；AI=1 时连读自动 0x05、0x06… |

**开机自检**：`H tca ok cfg 0x03`（读回 CFG 确认写进去了）；I2C 起不来是 `E i2c`，芯片不响应是 `E tca`。

**事件出口**：串口打 `K key <键码> <1按下/0松开>`。键码进她的 token：
按一下之后 **12 个纪元**内 token 都带 `((键码 & 0x3F) << 2) | 1` 的余味——
她是"被摸了一下，然后慢慢忘掉"，不是只在按下的那一刻有反应。

**键码 → 字符**（2026-11-24 已打通，三段链路）：

1. TCA8418 事件 → `code = (ev & 0x7F) - 1`、`row = code / 10`、`col = code % 10`（Linux 驱动的口径）；
2. → 物理键格：`phys_row = col % 4`、`phys_col = row*2 + (col >= 4)`（`cardputer-adv-keyboard` 0.2.6）；
3. → 4×14 布局表（`KEYMAP`，反斜杠/单引号用**字节值**写，字面量会被脚本吃掉）。

**交叉验证**（用公开发布的键码反推，六个全对）：`0x01`=Esc=Fn+`、`0x39`=Up=Fn+`;`、
`0x36`=Left=Fn+`,`、`0x3A`=Down=Fn+`.`、`0x40`=Right=Fn+`/`、`0x43`=Enter。

**行为**：

- 每按一个键，串口打 `K key <码> <1/0>`；
- 可打印键攒进一行（最多 24 字），**Enter 收行**打 `T <整行>`，退格能删；
- 屏幕状态页第 4 行显示这一行——**她确实在"读"你打的字**；
- Shift 已接（字母大写、数字上档符号）。

**还没做的**：Fn 层的方向键（现在 Fn 只当修饰键吞掉）、中文输入。

### 已知提示

引导器偶尔打一条 `Image contains multiple DROM segments. Only the last one will be mapped.`。
这是合并镜像里 rodata 被分成多段造成的**自检提示**，目前显示/串口/地图都正常；
以后再动段布局时记得回来看它有没有变成真问题。

## 她听见的话（talk.log，2026-11-24）

按键打出来的行按 Enter 收下后：

1. 串口打 `T <整行>`，屏幕状态页第 4 行显示正在打的字；
2. **整行压成 6 位喂进 token**（FNV-1a），余味 **40 纪元（约 30 秒）**——
   她"听见"的是一句话，不是最后一个键；
3. 追加到 SD 的 **`talk.log`**：`t=<tick> <你说的> -> <她应的>`；
4. 开机打印 `H talk first <最早一行>`，证明话跨重启还在（没有文件则是 `H talk none`）。

**她的"回答"（2026-11-24，反射层，不是语言）**：收到一行后，按她**此刻的身体状态**回一个词：

| 条件 | 回 |
| :--- | :--- |
| 发放 < 0.01（安静） | `zzz` |
| D ≥ 1.6（活跃） | `wide awake` |
| 电量 < 15% | `hungry` |
| 其余 | `hm` |

串口打 `A <词>`，屏幕显示在脸旁边 40 纪元（≈30 秒），并写进 `talk.log` 的那一行
（`t=… hello -> hm`）。**这张表是手写的**，不要把它当"她会说话"的证据——
它证明的是"输入 → 状态 → 输出"这条链通了，真正的嘴还要接一个语言模型。

**还没做的**：真正的说话（接模型）、Fn 方向键、中文显示（字体只有 ASCII）、
主机 → 板子的下行通道（`esp_hal::usb::usb_serial_jtag::UsbSerialJtag` 有 `read_byte()`，可以做）。

## 端粒回滚事故（2026-11-24，已修）

**现象**：她的年龄从 **3400 一路回滚**：某次开机读成 0，之后重新从 40、80…数到 560。

**根因**：`telomere.txt` 用 `ReadWriteCreateOrTruncate` 写——**先截断再写**。
刷机/复位正好落在这个窗口里，文件就停成 0 字节，下次上电读成 0，她等于"重生"。

**修法**（三处一起）：

1. 改成 **固定 8 位、原地覆盖**：`{:08}`，`seek_from_start(0)` 后写，**不截断**；
   打开用 `ReadWriteCreateOrAppend`（**不能用 `ReadWriteCreate`**——embedded-sdmmc 0.8
   在文件已存在时它会返回 `FileAlreadyExists`，实测就是 `E telo open`）；
2. 写完 **显式 `flush()`**（不靠 Drop）；检查点也一样；
3. **两个来源取大**：开机 `epochs_total = max(telomere, ckpt_age)`，并校验 `ckpt.bin`
   的字节数必须正好是 `N*9+4`，写一半的检查点一律不采信。

**代价已经发生**：丢掉的那段年龄找不回来了。今后她只会变老，不会变年轻。

## 主机 ↔ 板子（2026-11-24）

**下行**：`esp_hal::usb::usb_serial_jtag::UsbSerialJtag` 的 `read_byte()`。
主机发一行（以 `
` 结尾）→ 板子把整行显示在她脸下面 120 纪元，
并把整行哈希进她的 token（和键盘打的一样，她"听见"了）。串口打 `R <那一行>`。

**上行**：`Y <一行话>`——**只有按 Enter 收下的一整句才发这个**。
`T` 是逐键刷新（`T h`、`T he`…），主机把它当输入会每敲一个键就回一句，别用。

**桥**：`scripts/esp32_talk.py`

```bash
python scripts/esp32_talk.py --port COM4 --url http://127.0.0.1:56201 --model qwen
```

它读 `Y` 行 → 调本地 llama.cpp（OpenAI 兼容）→ 把回的一行写回串口 → 显示在她脸上。
提示词里带她最新的 `S` 读数（D / 发放）。**Qwen3 必须关思维链**：
`chat_template_kwargs={"enable_thinking": false}`，否则额度全被 `reasoning_content` 吃掉，
`content` 是空的（实测：开着 25.7 s 空回答，关掉 0.9 s 正常）。

**边界**：嘴在 PC 上（Qwen3-4B 本机 CPU），板子只负责显示与"听见"；
这不是她自己在说话——是"输入 → 她的状态 → 显示一次回答"这条链通了。

## 中文字库（2026-11-24）

屏幕原来是 ASCII 字库，中文全变空白。现在打进去一张 **16×16 单色点阵**：

| 项 | 值 |
| :--- | :--- |
| 来源 | **Noto Sans SC**（SIL Open Font License 1.1） |
| 字数 | **7,538**（ASCII + 全部 GB2312 汉字与符号） |
| 体积 | **250 KiB** → `assets/cjk16.bin`，`include_bytes!` 进 rodata（整机 569 KiB / 8 MiB） |
| 生成 | `python scripts/make_cjk_font.py --font <NotoSansSC-Regular.otf>` |
| 格式 | `CJK1` + cell(1B) + count(u32 LE) + 每条 34 字节（u16 码点 + 32 字节位图） |
| 运行时 | `cjk_glyph()` 二分查找；`draw_line()` 混排：ASCII 走 `FONT_6X10`（宽 6，下沉 5 px），汉字宽 16 |

**许可**：位图是字体的衍生，按 OFL 分发；**不要把 Windows 自带字体（宋体/微软雅黑）
烤进公开仓**——那是专有授权。

## 两页 UI（2026-11-24 改）

地图页**不再自动轮播**（会打断看状态）。现在是：**Fn+M 或 Ctrl+M 切换**，
`P manual map` / `P manual status` 打在串口上；在**地图页上按任何别的键**会自动回到状态页
（她还在打字，不能让地图把字挡住）。开机默认状态页。

## 状态页版式（2026-11-24，用户两次反馈"压字"后定的）

| y | 内容 | 字号 |
| ---: | :--- | :--- |
| 18 | `Qiansui` / `age N` | 10×20 / 6×10 |
| 34 | `bat N%  XXXXmV` / `t NN` | 6×10 |
| 52 | 你正在打的字 | 6×10 |
| 60–80 | 她的脸 `(^_^)` | 10×20 |
| 104 | `D 1.05  fr 0.183` | 6×10 |
| **116–135** | **她的回答（独占一条带，先铺底色再画字）** | 汉字 16×16、ASCII 6×10 |

**两根进度条已删**：它们画在 112/124，压着 104 那行；而 D 与发放的数值本来就写在文字里。

## 她自己开口 + 睡觉（2026-11-24）

### 自己开口（`X` 事件）

板子每纪元看两件事：**状态码变了**，或 **D 一步跳了 0.25 以上** ⇒ 串口打

```
X <状态码> <D*100> <发放*1000>
```

冷却 **240 纪元（≈3.5 分钟）**，免得吵。**说什么由主机决定**——
`scripts/esp32_talk.py` 收到 `X` 会带"你刚感觉到自己的状态变了"去问模型，
回的一行发回板子显示，日志里记作 `[自语]`。

### 睡觉

- **空闲 600 纪元（≈8.5 分钟）**没人碰（键盘或主机来话都算"被碰"），或者按 **Fn+S / Ctrl+S**；
- 睡前：**写检查点 + 端粒并 flush**，屏幕打 `(z_z)`，串口打 `H sleep 300 age N`；
- **先 `set_wakeup_deadline(now + 300s)` 再 `sleep_deep`**——没有唤醒源会被 panic 保护住；
- 深度睡眠会复位芯片，醒来走正常开机路径：`H ckpt loaded` / `H telomere` 把她接回来，
  **醒来还是她**（存档在 SD 上）；
- USB 会掉（深度睡眠 → 重新枚举），所以 `esp32_talk.py` 带**断线重连**。

## 时钟与算力基准（2026-11-24）

- **esp-hal 默认 CPU 只有 80 MHz**（`CpuClock::default() = _80MHz`）。我们在 `esp_hal::init`
  里显式 `with_cpu_clock(CpuClock::max())`（S3 = 240 MHz）。这一项让基准 5 → **16 MMAC/s**、
  节拍 1.8 → **5.0 纪元/s**（她的一纪元 ≈0.20 s）。
- 开机自检打 `H bench int8 N MMAC/s`（128³ 的标量 int8 三循环，`opt-level=3`）。
  **16 是"没调过"的数**：内层还带边界检查、没展开；调过的目标是 40–60，但要实测才认。
- `[profile.release] opt-level` 从 `"s"` 改回 `3`：应用从 569 KiB 涨到 619 KiB，flash 绰绰有余，
  换来 44% 的节拍提升。
