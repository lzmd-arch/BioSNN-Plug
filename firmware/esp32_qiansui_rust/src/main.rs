//! 千岁的外设节点 + **板载个体**（esp-hal，ESP32-S3，Cardputer-ADV）。
//!
//! 个体：`scripts/export_individual_esp32.py` 导出的缩小版（N=256、2 池、fan-in 8），
//! 先在 PC 上验过稳定（D 1.48、发放 0.19）再嵌进来。
//!
//! 每纪元 `STEPS` 步 LIF：漏电、阈值、不应期、递推、池间抑制、全局场。
//! D 用**时间维度的核秩**（把纪元切成 4 段，每段求每个神经元的均值，再对 4 个样本求参与比），
//! 与台架上用的口径一致；发放取全纪元均值。
//!
//! 方向：**板子是她，宿主只是旁观**——串口发 `S <state> <D×100> <发放×1000>`，
//! 宿主用 `scripts/esp32_bridge.py --listen` 显示/存档。

#![no_std]
#![no_main]



mod desc;
use esp_backtrace as _;
use esp_hal::{
    analog::adc::{Adc, AdcCalCurve, AdcConfig, Attenuation},
    i2c::master::{Config as I2cConfig, I2c},
    rtc_cntl::sleep::{LowPower, RtcSleepConfig},
    time::Duration,
    usb::usb_serial_jtag::UsbSerialJtag,
    delay::Delay,
    gpio::{Level, Output, OutputConfig},
    main,
    spi::master::{Config as SpiConfig, Spi},
    spi::Mode,
    time::{Instant, Rate},
};

use embedded_graphics::{
    mono_font::{ascii::FONT_6X10, ascii::FONT_10X20, MonoTextStyle},
    pixelcolor::Rgb565,
    prelude::*,
    primitives::{PrimitiveStyle, Rectangle},
    text::Text,
};
use embedded_sdmmc::{Mode as FileMode, SdCard, TimeSource, Timestamp, VolumeIdx, VolumeManager};
use mipidsi::{
    models::ST7789,
    options::{ColorInversion, Orientation, Rotation},
    Builder,
};

const N: usize = 256;
const FAN_IN: usize = 8;
const VOCAB: usize = 64;
const STEPS: usize = 256;
const BINS: usize = 4;
const LEAK: f32 = 0.95;
const THETA: f32 = 0.5;
const RESET: f32 = 0.5;
const REFRAC: u8 = 2;
const G_LOCAL: f32 = 0.3083;
const G_FIELD: f32 = 0.2524;

static W_IN: &[u8] = include_bytes!("../individual/w_in.f32");
static W_REC: &[u8] = include_bytes!("../individual/w_rec.f32");
static PRE: &[u8] = include_bytes!("../individual/pre_index.i32");
static POOL: &[u8] = include_bytes!("../individual/pool.i32");
static WORLD: &[u8] = include_bytes!("../assets/world.bin");

fn f32_at(buf: &[u8], i: usize) -> f32 {
    let b = &buf[i * 4..i * 4 + 4];
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn i32_at(buf: &[u8], i: usize) -> i32 {
    let b = &buf[i * 4..i * 4 + 4];
    i32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

struct Engine {
    v: [f32; N],
    z: [f32; N],
    refr: [u8; N],
    pool: [i32; N],
    bins: [[f32; N]; BINS],
}

impl Engine {
    fn new() -> Self {
        let mut pool = [0i32; N];
        for i in 0..N {
            pool[i] = i32_at(POOL, i);
        }
        Self {
            v: [0.0; N],
            z: [0.0; N],
            refr: [0; N],
            pool,
            bins: [[0.0; N]; BINS],
        }
    }

    fn epoch(&mut self, token: usize) -> (f32, f32) {
        self.bins = [[0.0; N]; BINS];
        let mut fire_sum = 0.0f32;
        let sub = STEPS / BINS;
        for t in 0..STEPS {
            // 全局场与池均值（用上一步的 z）
            let mut global = 0.0f32;
            let mut pm = [0.0f32; 2];
            let mut pc = [0.0f32; 2];
            for i in 0..N {
                global += self.z[i];
                let p = self.pool[i] as usize;
                pm[p] += self.z[i];
                pc[p] += 1.0;
            }
            global /= N as f32;
            // 递推
            let mut new_v = [0f32; N];
            for i in 0..N {
                let mut rec = 0.0f32;
                for k in 0..FAN_IN {
                    let j = i32_at(PRE, i * FAN_IN + k) as usize;
                    rec += self.z[j] * f32_at(W_REC, i * FAN_IN + k);
                }
                let p = self.pool[i] as usize;
                let local = pm[p] / pc[p].max(1.0);
                let cur = f32_at(W_IN, token * N + i);
                new_v[i] = LEAK * self.v[i] + cur + rec - self.z[i] * RESET
                    - G_LOCAL * local
                    - G_FIELD * global;
            }
            // 阈值 + 不应期
            for i in 0..N {
                let fire = new_v[i] > THETA && self.refr[i] == 0;
                self.z[i] = if fire { 1.0 } else { 0.0 };
                if fire {
                    self.refr[i] = REFRAC;
                } else if self.refr[i] > 0 {
                    self.refr[i] -= 1;
                }
                self.v[i] = new_v[i];
                fire_sum += self.z[i];
                let b = t / sub;
                self.bins[b][i] += self.z[i];
            }
        }
        let fire = fire_sum / (STEPS * N) as f32;
        // 时间维度核秩：4 个样本的 Gram 参与比
        let inv = 1.0 / sub as f32;
        let mut g = [[0f32; BINS]; BINS];
        for a in 0..BINS {
            for b in 0..BINS {
                let mut s = 0.0f32;
                for i in 0..N {
                    s += self.bins[a][i] * self.bins[b][i] * inv * inv;
                }
                g[a][b] = s / N as f32;
            }
        }
        let (mut s1, mut s2) = (0.0f32, 0.0f32);
        for a in 0..BINS {
            s1 += g[a][a];
            for b in 0..BINS {
                s2 += g[a][b] * g[b][a];
            }
        }
        let d = if s2 > 1e-12 { (s1 * s1) / s2 } else { 1.0 };
        (d.min(4.0), fire)
    }
}




struct DummyTime;
impl TimeSource for DummyTime {
    fn get_timestamp(&self) -> Timestamp {
        Timestamp {
            year_since_1970: 56,
            zero_indexed_month: 0,
            zero_indexed_day: 0,
            hours: 0,
            minutes: 0,
            seconds: 0,
        }
    }
}

/// 构造 SD 的卷管理器；卡不在/格式不对返回 None（她照样活着）。
macro_rules! make_sd {
    ($spi:expr, $cs:expr, $delay:expr) => {{
        let card = SdCard::new($spi, $delay);
        match card.num_bytes() {
            Ok(n) => {
                esp_println::println!("H sd {} MB", n / 1024 / 1024);
                Some(VolumeManager::new(card, DummyTime))
            }
            Err(_) => {
                esp_println::println!("E sd card");
                None
            }
        }
    }};
}

macro_rules! rd_adc {
    ($adc:expr, $pin:expr) => {{
        let mut v = 0u16;
        for _ in 0..200 {
            match $adc.read_oneshot(&mut $pin) {
                Ok(x) => {
                    v = x;
                    break;
                }
                Err(nb::Error::WouldBlock) => {}
                Err(_) => break,
            }
        }
        v
    }};
}


/// **直接读 SENS 的 TSENS 寄存器**（esp-hal 1.2 不把 S3 的 tsens 开放出来）。
/// 返回原始码；温度换算需要 efuse 校准，**未经标定的数值要当作相对量看**。
fn tsens_raw(delay: &mut Delay) -> u16 {
    // 照 IDF v5.0 的 temperature_sensor_ll（esp32s3）逐句搬：
    //   clk_enable → power_up_force → xpd_force → power_up → dump_out → 等 ready → 读 out
    let sens = unsafe { &*esp32s3::SENS::ptr() };
    unsafe {
        sens.sar_peri_clk_gate_conf()
            .modify(|_, w| w.tsens_clk_en().set_bit());
    }
    sens.sar_tsens_ctrl()
        .modify(|_, w| w.sar_tsens_power_up_force().set_bit());
    unsafe {
        sens.sar_tsens_ctrl2()
            .modify(|_, w| w.sar_tsens_xpd_force().bits(1));
    }
    sens.sar_tsens_ctrl()
        .modify(|_, w| w.sar_tsens_power_up().set_bit());
    delay.delay_millis(5);
    sens.sar_tsens_ctrl()
        .modify(|_, w| w.sar_tsens_dump_out().set_bit());
    let mut ready = false;
    for _ in 0..100_000 {
        if sens.sar_tsens_ctrl().read().sar_tsens_ready().bit_is_set() {
            ready = true;
            break;
        }
    }
    let raw = if ready {
        sens.sar_tsens_ctrl().read().sar_tsens_out().bits() as u16
    } else {
        0xFFFF
    };
    sens.sar_tsens_ctrl()
        .modify(|_, w| w.sar_tsens_dump_out().clear_bit());
    // **必须把 TSENS 关掉再走**（照 IDF 的 temperature_sensor_ll_power_down）：
    // S3 的 ADC oneshot 走的就是同一个 SENS/SAR 块（esp-hal 用 sar_meas1_*），
    // TSENS 电源与 dump 留着不放，ADC 读到的就不是焊盘——**2026-11-24 实测：
    // 不关 TSENS，GPIO10 恒 4095、驱动焊盘也不动**；关掉之后再读才是真电池分压。
    sens.sar_tsens_ctrl()
        .modify(|_, w| w.sar_tsens_power_up().clear_bit());
    sens.sar_tsens_ctrl()
        .modify(|_, w| w.sar_tsens_power_up_force().clear_bit());
    unsafe {
        sens.sar_tsens_ctrl2()
            .modify(|_, w| w.sar_tsens_xpd_force().bits(0));
        sens.sar_peri_clk_gate_conf()
            .modify(|_, w| w.tsens_clk_en().clear_bit());
    }
    raw
}

/// **键盘**：Cardputer-ADV 用 TCA8418（I2C 0x34，SDA=GPIO8 / SCL=GPIO9 / INT=GPIO11）。
/// 56 键接在它的行列矩阵上；按一下就在 FIFO 里留一条事件（bit7=按下，低 7 位=键码 1..80）。
/// 我们现在只轮询 FIFO，不用 INT 脚——一纪元一次，够她"感觉到被摸"。
const TCA_ADDR: u8 = 0x34;

fn tca_write<I: embedded_hal::i2c::I2c>(i2c: &mut I, reg: u8, val: u8) -> bool {
    i2c.write(TCA_ADDR, &[reg, val]).is_ok()
}

fn tca_read<I: embedded_hal::i2c::I2c>(i2c: &mut I, reg: u8) -> Option<u8> {
    let mut b = [0u8; 1];
    i2c.write_read(TCA_ADDR, &[reg], &mut b).ok()?;
    Some(b[0])
}

/// 把按键 FIFO 一次读空，返回事件条数（事件写进 `buf`：bit7=按下，低 7 位=键码 1..80）。
/// CFG.AI=1 时读 KEY_EVENT_A 会自动 0x05、0x06…，所以一次突发读就能拿全。
/// **2026-11-24 实测**：只取"最后一条"会把同一批里的按下事件吞掉（日志里只剩松开），
/// 所以这里必须全取、逐条上报。
fn tca_poll<I: embedded_hal::i2c::I2c>(i2c: &mut I, buf: &mut [u8; 10]) -> Option<usize> {
    let ec = tca_read(i2c, 0x03)?; // KEY_LCK_EC：低 4 位 = 待读事件数
    let n = (ec & 0x0F) as usize;
    if n == 0 {
        return None;
    }
    let n = n.min(buf.len());
    i2c.write_read(TCA_ADDR, &[0x04], &mut buf[..n]).ok()?;
    // INT_STAT 写 1 清
    let _ = tca_write(i2c, 0x02, 0xFF);
    Some(n)
}

/// **键码 → 字符**（2026-11-24 用四把钥匙交叉验证过这条链）：
/// TCA8418 事件 → `code=(ev&0x7f)-1`、`row=code/10`、`col=code%10`（Linux 驱动的口径）
/// → 物理键 `(phys_row=col%4, phys_col=row*2+(col>=4))`（cardputer-adv-keyboard 0.2.6）
/// → 4×14 布局表。
///
/// 自检：Fn+` = Esc (0x01)、Fn+; = Up (0x39)、Fn+, = Left (0x36)、Fn+. = Down (0x3A)、
/// Fn+/ = Right (0x40)、Enter (0x43)——六个码全部对得上，链路才敢用。
const KEYMAP: [[u8; 14]; 4] = [
    // ` 1 2 3 4 5 6 7 8 9 0 - =  BS
    [96, 49, 50, 51, 52, 53, 54, 55, 56, 57, 48, 45, 61, 0],
    // TAB q w e r t y u i o p [ ] backslash
    [0, 113, 119, 101, 114, 116, 121, 117, 105, 111, 112, 91, 93, 92],
    // FN SH a s d f g h j k l ; apostrophe ENT
    [0, 0, 97, 115, 100, 102, 103, 104, 106, 107, 108, 59, 39, 0],
    // CTRL OPT ALT z x c v b n m , . / SPACE
    [0, 0, 0, 122, 120, 99, 118, 98, 110, 109, 44, 46, 47, 32],
];

/// 事件键码 → 物理键格 `(phys_row, phys_col)`。
fn key_phys(ev: u8) -> Option<(usize, usize)> {
    let code = (ev & 0x7F).wrapping_sub(1) as usize;
    if code >= 80 {
        return None;
    }
    let (row, col) = (code / 10, code % 10);
    if col > 7 {
        return None;
    }
    let pr = col % 4;
    let pc = row * 2 + usize::from(col >= 4);
    if pc >= 14 {
        return None;
    }
    Some((pr, pc))
}

fn shift_char(b: u8) -> u8 {
    // 全部用字节值写：这张表里有两个字符（反斜杠、单引号）用字面量很容易被脚本吃掉
    match b {
        97..=122 => b - 32,
        49 => 33,
        50 => 64,
        51 => 35,
        52 => 36,
        53 => 37,
        54 => 94,
        55 => 38,
        56 => 42,
        57 => 40,
        48 => 41,
        96 => 126,
        45 => 95,
        61 => 43,
        91 => 123,
        93 => 125,
        92 => 124,
        59 => 58,
        39 => 34,
        44 => 60,
        46 => 62,
        47 => 63,
        other => other,
    }
}

/// **中文字库**：`scripts/make_cjk_font.py` 从 Noto Sans SC（OFL 1.1）烤出来的
/// 16×16 单色点阵（ASCII + GB2312 共 7,538 字，250 KiB），打进 rodata，二分查找。
/// 格式：`CJK1` + cell(1B) + count(u32 LE) + 每条 34 字节（u16 码点 + 32 字节位图）。
const CJK_BIN: &[u8] = include_bytes!("../assets/cjk16.bin");
const CJK_REC: usize = 34;

fn cjk_glyph(ch: char) -> Option<&'static [u8]> {
    if CJK_BIN.len() < 9 || &CJK_BIN[0..4] != b"CJK1" {
        return None;
    }
    let count = u32::from_le_bytes([CJK_BIN[5], CJK_BIN[6], CJK_BIN[7], CJK_BIN[8]]) as usize;
    let cp = ch as u32;
    if cp > 0xFFFF {
        return None;
    }
    let (mut lo, mut hi) = (0usize, count);
    while lo < hi {
        let mid = (lo + hi) / 2;
        let off = 9 + mid * CJK_REC;
        let m = u16::from_le_bytes([CJK_BIN[off], CJK_BIN[off + 1]]) as u32;
        if m == cp {
            return Some(&CJK_BIN[off + 2..off + 2 + 32]);
        }
        if m < cp {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    None
}

/// 画一行字：ASCII 走原来的 `FONT_6X10`（宽 6），汉字走 16×16 点阵（宽 16）。
/// 混排时 ASCII 下沉 5 像素对齐汉字的下沿。
fn draw_line(dsp: &mut impl DrawTarget<Color = Rgb565>, x0: i32, y: i32, text: &str, color: Rgb565) {
    use embedded_graphics::Pixel;
    let ascii = MonoTextStyle::new(&FONT_6X10, color);
    let mut x = x0;
    for ch in text.chars() {
        if x > 232 {
            break;
        }
        if (ch as u32) < 0x80 {
            let mut b = [0u8; 4];
            let _ = Text::new(ch.encode_utf8(&mut b), Point::new(x, y + 5), ascii).draw(dsp);
            x += 6;
        } else {
            if let Some(g) = cjk_glyph(ch) {
                for row in 0..16 {
                    let bits = u16::from_be_bytes([g[row * 2], g[row * 2 + 1]]);
                    for col in 0..16 {
                        if bits & (0x8000 >> col) != 0 {
                            let _ = Pixel(
                                Point::new(x + col as i32, y + row as i32),
                                color,
                            )
                            .draw(dsp);
                        }
                    }
                }
            }
            // 字与字之间留 1 px：16 px 的点阵紧挨着读起来像"压在一起"
            x += 17;
        }
    }
}


/// **int8 GEMM 微基准**（2026-11-24 加，用来给"能不能在板上跑小模型"提供实测数）。
/// 128×128×128 的标量三循环，4 路展开留给下一步；这里先量**现状**。
/// 返回 MMAC/s。缓冲区放 .bss（16K+16K+64K = 96 KiB）。
fn bench_int8() -> u32 {
    const N: usize = 128;
    static mut A: [i8; N * N] = [0; N * N];
    static mut B: [i8; N * N] = [0; N * N];
    static mut C: [i32; N * N] = [0; N * N];
    unsafe {
        let a = &mut *core::ptr::addr_of_mut!(A);
        let b = &mut *core::ptr::addr_of_mut!(B);
        let c = &mut *core::ptr::addr_of_mut!(C);
        for i in 0..a.len() {
            a[i] = (i % 7) as i8 - 3;
            b[i] = (i % 5) as i8 - 2;
            c[i] = 0;
        }
        let t0 = Instant::now();
        for _ in 0..3 {
            for i in 0..N {
                for k in 0..N {
                    let av = a[i * N + k] as i32;
                    let brow = &b[k * N..k * N + N];
                    let crow = &mut c[i * N..i * N + N];
                    for j in 0..N {
                        crow[j] += av * brow[j] as i32;
                    }
                }
            }
        }
        let us = t0.elapsed().as_micros().max(1);
        core::hint::black_box(&c[0]);
        let macs = 3u64 * (N as u64) * (N as u64) * (N as u64);
        (macs * 1_000_000 / us / 1_000_000) as u32
    }
}

/// 电量百分比：M5Unified 的口径（约 3.30 V 空、4.10 V 满），线性夹紧。
/// **只用来显示**；真要更准得按放电曲线做表，现在没那个数据。
fn batt_percent(mv: u16) -> u32 {
    if mv <= 3300 {
        0
    } else if mv >= 4100 {
        100
    } else {
        (mv as u32 - 3300) * 100 / 800
    }
}

/// 世界地图页：240×135 单色位图（Natural Earth）+ 她的家（南昌，像素 197,45）
fn draw_map(dsp: &mut impl DrawTarget<Color = Rgb565>) {
    use embedded_graphics::Pixel;
    let land = Rgb565::new(6, 20, 8);
    let sea = Rgb565::new(0, 2, 6);
    let _ = dsp.draw_iter((0..135).flat_map(|py| {
        (0..240).map(move |px| {
            let idx = py * 240 + px;
            let on = WORLD[idx >> 3] & (0x80 >> (idx & 7)) != 0;
            Pixel(Point::new(px as i32, py as i32), if on { land } else { sea })
        })
    }));
    // 十字标记（南昌）
    let (hx, hy) = (197_i32, 45_i32);
    let red = Rgb565::RED;
    for d in -4..=4 {
        let _ = embedded_graphics::Pixel(Point::new(hx + d, hy), red).draw(dsp);
        let _ = embedded_graphics::Pixel(Point::new(hx, hy + d), red).draw(dsp);
    }
}

/// 无堆的格式化缓冲（`Text::new` 只吃 `&str`）
struct FmtBuf<'a> {
    b: &'a mut [u8],
    n: usize,
}
impl core::fmt::Write for FmtBuf<'_> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let bytes = s.as_bytes();
        let space = self.b.len().saturating_sub(self.n);
        let k = core::cmp::min(space, bytes.len());
        self.b[self.n..self.n + k].copy_from_slice(&bytes[..k]);
        self.n += k;
        Ok(())
    }
}


impl Engine {
    /// 打包状态：v[256]f32 + z[256]f32 + refr[256]u8 + epochs u32 = 2,308 字节
    fn pack(&self, epochs: u32, out: &mut [u8]) {
        let mut o = 0;
        for i in 0..N {
            out[o..o + 4].copy_from_slice(&self.v[i].to_le_bytes());
            o += 4;
        }
        for i in 0..N {
            out[o..o + 4].copy_from_slice(&self.z[i].to_le_bytes());
            o += 4;
        }
        for i in 0..N {
            out[o] = self.refr[i];
            o += 1;
        }
        out[o..o + 4].copy_from_slice(&epochs.to_le_bytes());
    }

    fn unpack(&mut self, buf: &[u8]) -> u32 {
        if buf.len() < N * 9 + 4 {
            return 0;
        }
        let mut o = 0;
        for i in 0..N {
            let mut b = [0u8; 4];
            b.copy_from_slice(&buf[o..o + 4]);
            self.v[i] = f32::from_le_bytes(b);
            o += 4;
        }
        for i in 0..N {
            let mut b = [0u8; 4];
            b.copy_from_slice(&buf[o..o + 4]);
            self.z[i] = f32::from_le_bytes(b);
            o += 4;
        }
        for i in 0..N {
            self.refr[i] = buf[o];
            o += 1;
        }
        let mut b = [0u8; 4];
        b.copy_from_slice(&buf[o..o + 4]);
        u32::from_le_bytes(b)
    }
}

#[main]
fn main() -> ! {
    // **CPU 默认只有 80 MHz**（esp-hal 的 `CpuClock::default()`），她一直跑在 1/3 速度上。
    // 显式拉到 240 MHz：同一段代码快约 3 倍，她的时间也因此变快（纪元=她的时钟，不是墙钟）。
    let peripherals = esp_hal::init(
        esp_hal::Config::default().with_cpu_clock(esp_hal::clock::CpuClock::max()),
    );
    let delay = Delay::new();
    let mut led = Output::new(peripherals.GPIO2, Level::Low, OutputConfig::default());
    let mut engine = Engine::new();
    // **她的感官**：两路 ADC。接不接传感器都能跑——悬空时读数是噪声，噪声也是世界；
    // 接上光敏/热敏之后，token 就随房间变。
    //
    // **A 路从 GPIO1 换到 GPIO4**（2026-11-24 实测）：ADV 上的 GPIO1 恒读 3194 mV，
    // 它是被钉在 3.3 V 网络上的死脚——拿它当感官等于永远一个输入（她的 D 也因此贴着 1.0）。
    // GPIO4 是 EXT 排针上露出来的（G4），悬空时在几百 mV 上抖，能真的把房间带进来。
    let mut ts_boot = 0u16;
    {
        // TSENS 先用 SENS，再初始化 ADC；`tsens_raw` 末尾会把 TSENS 关掉
        let mut d0 = Delay::new();
        ts_boot = tsens_raw(&mut d0);
    }
    let mut adc_cfg = AdcConfig::new();
    let mut pin_a = adc_cfg.enable_pin_with_cal::<_, AdcCalCurve<esp_hal::peripherals::ADC1<'_>>>(peripherals.GPIO4, Attenuation::_11dB);
    let mut pin_b = adc_cfg.enable_pin_with_cal::<_, AdcCalCurve<esp_hal::peripherals::ADC1<'_>>>(peripherals.GPIO3, Attenuation::_11dB);
    // 只留三路：她的两路感官（GPIO4 / GPIO3）+ 电池分压（GPIO10）。
    // EXT 排针上的 GPIO5-9 以后要接更多传感器，加回来时照这三行的写法即可。
    let mut pin_b10 = adc_cfg.enable_pin_with_cal::<_, AdcCalCurve<esp_hal::peripherals::ADC1<'_>>>(peripherals.GPIO10, Attenuation::_11dB);
    let mut adc = Adc::new(peripherals.ADC1, adc_cfg);

    // **她的触觉**：TCA8418 键盘（I2C0，SDA=GPIO8 / SCL=GPIO9，地址 0x34）。
    // 没有键盘也照样活——只是"被摸"这一路输入为零。
    let mut keypad = {
        let cfg = I2cConfig::default().with_frequency(Rate::from_khz(100));
        match I2c::new(peripherals.I2C0, cfg) {
            Ok(bus) => {
                let mut bus = bus.with_sda(peripherals.GPIO8).with_scl(peripherals.GPIO9);
                // **先把矩阵打开**（2026-11-24 实测：不写这三条，按键一条事件都不进 FIFO）。
                // 0x1D KP_GPIO1 = ROW0..7 都当键盘脚；0x1E KP_GPIO2 = COL0..7；0x1F KP_GPIO3 = COL8..9。
                let ok = tca_write(&mut bus, 0x1D, 0xFF)
                    && tca_write(&mut bus, 0x1E, 0xFF)
                    && tca_write(&mut bus, 0x1F, 0x03);
                // CFG：AI(bit0)=1 事件地址自增；KE_IEN(bit1)=1 允许按键事件
                let ok = ok && tca_write(&mut bus, 0x01, 0x03) && tca_write(&mut bus, 0x02, 0xFF);
                // 解锁键盘（KEY_LCK_EC bit7 = K_LCK，写 0）
                let _ = tca_write(&mut bus, 0x03, 0x00);
                let kp1 = tca_read(&mut bus, 0x1D);
                let kp2 = tca_read(&mut bus, 0x1E);
                let kp3 = tca_read(&mut bus, 0x1F);
                let cfg = tca_read(&mut bus, 0x01);
                match (cfg, kp1, kp2, kp3) {
                    (Some(c), Some(a), Some(b), Some(d)) if ok => esp_println::println!(
                        "H tca ok cfg {:#04x} kp {:02x} {:02x} {:02x}",
                        c,
                        a,
                        b,
                        d
                    ),
                    _ => esp_println::println!("E tca"),
                }
                Some(bus)
            }
            Err(_) => {
                esp_println::println!("E i2c");
                None
            }
        }
    };
    // **主机下行通道**：USB-Serial-JTAG 读（esp-println 只管发，没管收）。
    // Axo 那边把她要说的话按行发过来，就显示在她脸上——板子只负责"说"。
    let mut usb = UsbSerialJtag::new(peripherals.USB_DEVICE);
    // 最近一次按键（键码）与它的"余味"计数：按一下之后的若干纪元里都影响 token
    let mut key_code: u32 = 0;
    let mut touch: u32 = 0;
    // 她正在"读"的一行字（Enter 收行，退格能改），最多 24 个字符
    let mut typed = [0u8; 24];
    let mut tn = 0usize;
    let mut shift = false;
    // 地图页：不再自动轮播（会打断看状态），改成 **Fn+M / Ctrl+M 切换**，
    // 而且在地图页上按任何别的键就自动回到状态页。
    let mut show_map = false;
    let mut fn_down = false;
    let mut ctrl_down = false;
    // 她的"回答"（不是语言模型，是身体状态的反射），以及它能显示多久
    let mut say_back = [0u8; 40];
    let mut say_back_n = 0usize;
    let mut reply_ttl = 0u32;
    let mut pending_reply = false;
    let mut host_line = [0u8; 40];
    let mut host_n = 0usize;
    // **她自己开口**与**睡觉**用的状态
    let mut prev_d = 1.0f32;
    let mut prev_state: u32 = 0;
    // 主动说话的冷却**也按墙钟秒**：240 纪元在 1.8 纪元/s 时是 2 分钟，现在 5 纪元/s 只剩 48 秒，
    // 会让她每 48 秒说一次同一句话（2026-11-24 实测踩到）。
    let mut last_voice: Option<Instant> = None;
    // **空闲按"墙钟秒"算，不按纪元**：2026-11-24 把 CPU 从 80→240 MHz 后节拍从 1.8 涨到 5.0 纪元/s，
    // 600 纪元从 8.5 分钟变成 2 分钟——她坐着坐着就黑了。这里改成 600 秒。
    let mut last_touch = Instant::now();
    let mut sleep_now = false;
    let mut lp = LowPower::new(peripherals.LPWR);
    let mut tick = 0u32;

    // **她的脸**：Cardputer 的 ST7789（240×135，横屏）。引脚按 M5Stack 资料：
    // MOSI 35 / SCLK 36 / CS 37 / DC 34 / RST 33 / BL 38。不亮就改这几条。
    let spi = Spi::new(
        peripherals.SPI2,
        SpiConfig::default()
            .with_frequency(Rate::from_mhz(40))
            .with_mode(Mode::_0),
    )
    .unwrap()
    .with_sck(peripherals.GPIO36)
    .with_mosi(peripherals.GPIO35);
    let dc = Output::new(peripherals.GPIO34, Level::Low, OutputConfig::default());
    let rst = Output::new(peripherals.GPIO33, Level::Low, OutputConfig::default());
    let mut bl = Output::new(peripherals.GPIO38, Level::Low, OutputConfig::default());
    let mut delay = Delay::new();
    let cs = Output::new(peripherals.GPIO37, Level::High, OutputConfig::default());
    let spi_dev =
        embedded_hal_bus::spi::ExclusiveDevice::new(spi, cs, Delay::new()).unwrap();
    let mut lcd_buf = [0u8; 512];
    let di = mipidsi::interface::SpiInterface::new(spi_dev, dc, &mut lcd_buf);
    let mut display = Builder::new(ST7789, di)
        .invert_colors(ColorInversion::Inverted)
        .display_size(135, 240)
        .display_offset(52, 40)
        .orientation(Orientation::new().rotate(Rotation::Deg90))
        .reset_pin(rst)
        .init(&mut delay)
        .ok();
    bl.set_high();
    // **SD 卡**（Cardputer microSD：SCK 40 / MOSI 14 / MISO 39 / CS 12）
    let sd_spi = Spi::new(
        peripherals.SPI3,
        SpiConfig::default().with_frequency(Rate::from_khz(400)).with_mode(Mode::_0),
    )
    .unwrap()
    .with_sck(peripherals.GPIO40)
    .with_mosi(peripherals.GPIO14)
    .with_miso(peripherals.GPIO39);
    let sd_cs = Output::new(peripherals.GPIO12, Level::High, OutputConfig::default());
    let sd_dev = embedded_hal_bus::spi::ExclusiveDevice::new(sd_spi, sd_cs, Delay::new()).unwrap();
    let mut sd_delay = Delay::new();
    let mut sd = make_sd!(sd_dev, (), &mut sd_delay);
    let mut t_last = Instant::now();
    // **端粒**：跨重启的纪元计数存在 SD 上（`telomere.txt`）。
    // 起一次 = 接上次，不是从零开始——衰老第一次是真的。
    let mut epochs_total: u32 = 0;
    if let Some(vg) = sd.as_mut() {
        let opened = vg.open_volume(VolumeIdx(0));
        if let Ok(mut vol) = opened {
            if let Ok(mut root) = vol.open_root_dir() {
                if let Ok(mut f) = root.open_file_in_dir("telomere.txt", FileMode::ReadOnly) {
                    let mut buf = [0u8; 16];
                    if let Ok(n) = f.read(&mut buf) {
                        let txt = core::str::from_utf8(&buf[..n]).unwrap_or("");
                        epochs_total = txt.trim().parse().unwrap_or(0);
                        // 原始字节也打出来：回滚时要能分清"文件内容变了"还是"解析错了"
                        esp_println::println!("H telomere raw n={} [{}]", n, txt.trim());
                    }
                }
            }
        }
    }
    let mut ckpt_age: u32 = 0;
    if let Some(vg) = sd.as_mut() {
        let opened = vg.open_volume(VolumeIdx(0));
        if let Ok(mut vol) = opened {
            if let Ok(mut root) = vol.open_root_dir() {
                if let Ok(mut f) = root.open_file_in_dir("ckpt.bin", FileMode::ReadOnly) {
                    let mut buf = [0u8; N * 9 + 4];
                    if let Ok(n) = f.read(&mut buf) {
                        // **尺寸校验**：写一半的检查点不能当真，否则 unpack 会读出垃圾年龄
                        if n == N * 9 + 4 {
                            let age = engine.unpack(&buf[..n]);
                            ckpt_age = age;
                            esp_println::println!("H ckpt loaded age {}", age);
                        } else {
                            esp_println::println!("E ckpt size {}", n);
                        }
                    }
                }
            }
        }
    }
    // **不许往回走**：2026-11-24 实测端粒从 3400 回滚到 560（SD 的目录项在硬复位时
    // 可能退回旧版本）。两个来源各存了一份年龄，取大的那个——她只会变老，不会变年轻。
    if ckpt_age > epochs_total {
        epochs_total = ckpt_age;
    }
    esp_println::println!("H telomere {} epochs (ckpt {})", epochs_total, ckpt_age);
    // **说过的话还在不在**：开机把 talk.log 的第一行读出来（最早的记录），
    // 证明"听到的字"跨重启是真的落盘了，不是只活在串口里。
    if let Some(vg) = sd.as_mut() {
        let opened = vg.open_volume(VolumeIdx(0));
        if let Ok(mut vol) = opened {
            if let Ok(mut root) = vol.open_root_dir() {
                match root.open_file_in_dir("talk.log", FileMode::ReadOnly) {
                    Ok(mut f) => {
                        let mut buf = [0u8; 48];
                        if let Ok(n) = f.read(&mut buf) {
                            let txt = core::str::from_utf8(&buf[..n]).unwrap_or("");
                            let first = txt.lines().next().unwrap_or("");
                            esp_println::println!("H talk first {}", first);
                            // 再读**文件尾**：最后一句（一问一答）
                            let len = f.length();
                            if f.seek_from_start(len.saturating_sub(64)).is_ok() {
                                let mut tb = [0u8; 64];
                                if let Ok(m) = f.read(&mut tb) {
                                    let t = core::str::from_utf8(&tb[..m]).unwrap_or("");
                                    let last = t.lines().last().unwrap_or("");
                                    esp_println::println!("H talk last {}", last);
                                }
                            }
                        }
                    }
                    Err(_) => esp_println::println!("H talk none"),
                }
            }
        }
    }
    // **电池**：Cardputer-ADV 原理图 R9/R8 各 100kΩ，G10 = BAT_IN/2（×2 还原）。
    //
    // **2026-11-24 实测的根本坑**：S3 上**不校准**的 oneshot 读出来是废数——
    // 同一个 0 V 在 0/2.5/6/12 dB 四种衰减下都在 1700 上下，3.3 V 恒 4095，
    // 电池分压点恒 4095（看起来像"电池脚没接"）。换成
    // `enable_pin_with_cal::<_, AdcCalCurve<ADC1>>` 之后：GPIO10 = 2131 mV = 4.26 V 电池，
    // 3.3 V 的 I2C 脚 = 3194 mV，驱动到 0 V 的脚读 0。**读数单位是 mV**。
    let mut bat_sum = 0u32;
    for _ in 0..8 {
        bat_sum += rd_adc!(adc, pin_b10) as u32;
    }
    let bat_pin_mv = (bat_sum / 8) as u16;
    let bat_mv = bat_pin_mv.saturating_mul(2);
    let bat_pct = batt_percent(bat_mv);
    esp_println::println!(
        "H batt pin {} mV -> bat {} mV, {}%",
        bat_pin_mv,
        bat_mv,
        bat_pct
    );
    // 她的两路感官（校准后是真电压）：token 就从这两个数来
    let mut sa0 = 0u32;
    let mut sa1 = 0u32;
    for _ in 0..4 {
        sa0 += rd_adc!(adc, pin_a) as u32;
        sa1 += rd_adc!(adc, pin_b) as u32;
    }
    esp_println::println!("H sense a0 {} a1 {} mV", sa0 / 4, sa1 / 4);
    // 算力基准：每次开机量一次，给"板上跑小模型"提供实测数（不是估算）
    esp_println::println!("H bench int8 {} MMAC/s", bench_int8());
    esp_println::println!("H tsens boot {}", ts_boot);
    esp_println::println!("H qiansui-rust-engine v1");

    loop {
        if t_last.elapsed().as_millis() >= 50 {
            t_last = Instant::now();
            let mut a0 = 0u16;
            let mut a1 = 0u16;
            for _ in 0..200 {
                match adc.read_oneshot(&mut pin_a) {
                    Ok(v) => {
                        a0 = v;
                        break;
                    }
                    Err(nb::Error::WouldBlock) => {}
                    Err(_) => break,
                }
            }
            for _ in 0..200 {
                match adc.read_oneshot(&mut pin_b) {
                    Ok(v) => {
                        a1 = v;
                        break;
                    }
                    Err(nb::Error::WouldBlock) => {}
                    Err(_) => break,
                }
            }
            let mut say = [0u8; 24];
            let mut say_n = 0usize;
            // **主机说话**：一行一行读；收满一行就当她"开口"（屏幕显示 + 回音进 token）
            loop {
                match usb.read_byte() {
                    Ok(b) => {
                        if b == 10 || b == 13 {
                            if host_n > 0 {
                                last_touch = Instant::now();
                                say_back[..host_n].copy_from_slice(&host_line[..host_n]);
                                say_back_n = host_n;
                                reply_ttl = 120;
                                if let Ok(txt) = core::str::from_utf8(&host_line[..host_n]) {
                                    esp_println::println!("R {}", txt);
                                    // **把生命史吐出来**（2026-11-27）：`D` ⇒ 逐行打印 qiansui.log，
                                    // 前缀 "D "，结尾 "D END <行数>"。只读文件；不写卡。
                                    if txt.trim() == "D" {
                                        if let Some(vg) = sd.as_mut() {
                                            if let Ok(mut vol) = vg.open_volume(VolumeIdx(0)) {
                                                if let Ok(mut root) = vol.open_root_dir() {
                                                    match root.open_file_in_dir(
                                                        "qiansui.log",
                                                        FileMode::ReadOnly,
                                                    ) {
                                                        Ok(mut f) => {
                                                            let mut buf = [0u8; 64];
                                                            let mut acc = [0u8; 96];
                                                            let mut an = 0usize;
                                                            let mut total: u32 = 0;
                                                            loop {
                                                                match f.read(&mut buf) {
                                                                    Ok(0) => break,
                                                                    Ok(n) => {
                                                                        for &bb in &buf[..n] {
                                                                            if bb == b'\n' {
                                                                                if an > 0 {
                                                                                    if let Ok(s) = core::str::from_utf8(&acc[..an]) {
                                                                                        esp_println::println!("D {}", s);
                                                                                        total += 1;
                                                                                    }
                                                                                    an = 0;
                                                                                }
                                                                            } else if an < acc.len() {
                                                                                acc[an] = bb;
                                                                                an += 1;
                                                                            }
                                                                        }
                                                                    }
                                                                    Err(_) => break,
                                                                }
                                                            }
                                                            if an > 0 {
                                                                if let Ok(s) = core::str::from_utf8(&acc[..an]) {
                                                                    esp_println::println!("D {}", s);
                                                                    total += 1;
                                                                }
                                                            }
                                                            esp_println::println!("D END {}", total);
                                                        }
                                                        Err(_) => esp_println::println!("D NONE"),
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    // **她真正说出口的是这句**（不是反射那个词），一并落盘
                                    if let Some(vg) = sd.as_mut() {
                                        let opened = vg.open_volume(VolumeIdx(0));
                                        if let Ok(mut vol) = opened {
                                            if let Ok(mut root) = vol.open_root_dir() {
                                                if let Ok(mut f) = root.open_file_in_dir(
                                                    "talk.log",
                                                    FileMode::ReadWriteCreateOrAppend,
                                                ) {
                                                    use core::fmt::Write as _;
                                                    let mut tmp = [0u8; 24];
                                                    let mut fb = FmtBuf { b: &mut tmp, n: 0 };
                                                    let _ = write!(fb, "a={} [pc] ", epochs_total);
                                                    let _ = f.write(&fb.b[..fb.n]);
                                                    let _ = f.write(txt.as_bytes());
                                                    let _ = f.write(b"
");
                                                }
                                            }
                                        }
                                    }
                                }
                                let mut h: u32 = 2_166_136_261;
                                for &c in &host_line[..host_n] {
                                    h ^= c as u32;
                                    h = h.wrapping_mul(16_777_619);
                                }
                                key_code = h & 0x3F;
                                touch = 40;
                                host_n = 0;
                            }
                        } else if host_n < host_line.len() {
                            host_line[host_n] = b;
                            host_n += 1;
                        }
                    }
                    Err(_) => break,
                }
            }
            // **被摸**：把键盘 FIFO 读空，逐条上报；只有"按下"才算被摸
            // （松开不刷新余味，否则按一下会变成按两下的效果）
            if let Some(bus) = keypad.as_mut() {
                let mut evs = [0u8; 10];
                let mut line_changed = false;
                while let Some(n) = tca_poll(bus, &mut evs) {
                    for e in &evs[..n] {
                        let code = e & 0x7F;
                        let pressed = e & 0x80 != 0;
                        if pressed {
                            last_touch = Instant::now();
                        }
                        esp_println::println!("K key {} {}", code, if pressed { 1 } else { 0 });
                        let Some((pr, pc)) = key_phys(code) else { continue };
                        match (pr, pc) {
                            (2, 0) => fn_down = pressed,           // Fn
                            (3, 0) => ctrl_down = pressed,         // Ctrl
                            (2, 1) => shift = pressed,             // Shift
                            (0, 13) => {                            // Backspace
                                if pressed {
                                    tn = tn.saturating_sub(1);
                                    line_changed = true;
                                }
                            }
                            (2, 13) => {                            // Enter：一行读完了
                                if pressed {
                                    if let Ok(txt) = core::str::from_utf8(&typed[..tn]) {
                                        esp_println::println!("T {}", txt);
                                        // **Y 才是"一句完整的话"**（T 是逐键刷新，主机别拿它当输入）
                                        esp_println::println!("Y {}", txt);
                                    }
                                    // **一整行字的回声**：用 FNV-1a 把整行压成 6 位喂给 token，
                                    // 余味 40 纪元（约 30 秒）——她"听见"的是一句话，不是最后一个键。
                                    let mut h: u32 = 2_166_136_261;
                                    for &b in &typed[..tn] {
                                        h ^= b as u32;
                                        h = h.wrapping_mul(16_777_619);
                                    }
                                    key_code = h & 0x3F;
                                    touch = 40;
                                    // 这行字要落到 SD 上（她说过的话不能只活在串口里）
                                    say[..tn].copy_from_slice(&typed[..tn]);
                                    say_n = tn;
                                    pending_reply = true;
                                    tn = 0;
                                    line_changed = true;
                                }
                            }
                            (1, 0) => {                             // Tab 当空格
                                if pressed && tn < typed.len() {
                                    typed[tn] = b' ';
                                    tn += 1;
                                    line_changed = true;
                                }
                            }
                            _ => {
                                // 修饰键（Opt/Alt）不产生字符
                                let ch = KEYMAP[pr][pc];
                                if pressed && ch != 0 && (fn_down || ctrl_down) && ch == b's' {
                                    // Fn+S / Ctrl+S：立刻睡一觉（测试用）
                                    sleep_now = true;
                                } else if pressed && ch != 0 && (fn_down || ctrl_down) && ch == b'm' {
                                    // Fn+M / Ctrl+M：地图页开关
                                    show_map = !show_map;
                                    esp_println::println!(
                                        "P manual {}",
                                        if show_map { "map" } else { "status" }
                                    );
                                } else if pressed && ch != 0 {
                                    // 在地图页上按任何别的键 → 回状态页（她还在打字，别看不见）
                                    if show_map {
                                        show_map = false;
                                    }
                                    if let Some(ch2) = Some(if shift { shift_char(ch) } else { ch })
                                    {
                                        if tn < typed.len() {
                                            typed[tn] = ch2;
                                            tn += 1;
                                        }
                                        key_code = code as u32;
                                        touch = 12;
                                        line_changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
                if line_changed {
                    if let Ok(txt) = core::str::from_utf8(&typed[..tn]) {
                        esp_println::println!("T {}", txt);
                    }
                }
            }
            touch = touch.saturating_sub(1);
            let key_bits = if touch > 0 {
                ((key_code & 0x3F) << 2) | 1
            } else {
                0
            };
            // token 由两路 ADC（+ 按键余味）混合而来（低 6 位）；换传感器只换这里
            let token = (((a0 as u32) ^ ((a1 as u32) << 1) ^ key_bits) & (VOCAB as u32 - 1))
                as usize;
            let (d, fire) = engine.epoch(token);
            let state: u32 = if fire < 0.002 {
                5
            } else if d >= 2.6 {
                4
            } else if d >= 1.6 {
                1
            } else if fire < 0.01 {
                2
            } else {
                0
            };
            // **她自己开口的触发**：状态码变了，或者 D 一步跳了 0.25 以上。
            // 只发事件（`X`），说什么由主机上的模型决定；冷却 240 纪元（≈3.5 分钟）免得吵。
            let voice_ready = last_voice.map_or(true, |t| t.elapsed().as_secs() >= 180);
            if voice_ready && (state != prev_state || (d - prev_d).abs() > 0.25) {
                esp_println::println!(
                    "X {} {} {}",
                    state,
                    (d * 100.0) as u32,
                    (fire * 1000.0) as u32
                );
                last_voice = Some(Instant::now());
            }
            prev_state = state;
            prev_d = d;
            // **她的回答（反射，不是语言）**：只看她此刻的身体状态——
            // 安静的"zzz"、活跃的"wide awake"、电量见底的"hungry"，其余一律"hm"。
            // 这条映射是**手写的**，不要把它当"她会说话"的证据。
            if pending_reply {
                let reply: &str = if fire < 0.01 {
                    "zzz"
                } else if d >= 1.6 {
                    "wide awake"
                } else if batt_percent(rd_adc!(adc, pin_b10).saturating_mul(2)) < 15 {
                    "hungry"
                } else {
                    "hm"
                };
                say_back_n = reply.len().min(say_back.len());
                say_back[..say_back_n].copy_from_slice(&reply.as_bytes()[..say_back_n]);
                reply_ttl = 40;
                esp_println::println!("A {}", reply);
                pending_reply = false;
            }
            reply_ttl = reply_ttl.saturating_sub(1);
            // **一句话的交待落到 SD**：听见什么、她怎么应
            if say_n > 0 {
                if let Some(vg) = sd.as_mut() {
                    let opened = vg.open_volume(VolumeIdx(0));
                    if let Ok(mut vol) = opened {
                        if let Ok(mut root) = vol.open_root_dir() {
                            if let Ok(mut f) = root
                                .open_file_in_dir("talk.log", FileMode::ReadWriteCreateOrAppend)
                            {
                                use core::fmt::Write as _;
                                let mut tmp = [0u8; 48];
                                let mut fb = FmtBuf { b: &mut tmp, n: 0 };
                                let _ = write!(fb, "a={} ", epochs_total);
                                let _ = f.write(&fb.b[..fb.n]);
                                let _ = f.write(&say[..say_n]);
                                let _ = f.write(b" -> ");
                                let _ = f.write(&say_back[..say_back_n]);
                                let _ = f.write(b"
");
                                esp_println::println!("W ok {}", say_n);
                            }
                        }
                    }
                }
            }
            tick += 1;
            if tick % 20 == 0 {
                esp_println::println!("Q {} {} {} {}", tick, a0, a1, token);
            }
            // **检查点**：每 120 个纪元把 v/z/refr/年龄 存成 ckpt.bin（醒来还是她）
            if tick % 120 == 0 && tick > 0 {
                if let Some(vg) = sd.as_mut() {
                    let opened = vg.open_volume(VolumeIdx(0));
                    if let Ok(mut vol) = opened {
                        if let Ok(mut root) = vol.open_root_dir() {
                            if let Ok(mut cf) = root
                                .open_file_in_dir("ckpt.bin", FileMode::ReadWriteCreateOrAppend)
                            {
                                let mut buf = [0u8; N * 9 + 4];
                                engine.pack(epochs_total, &mut buf);
                                let _ = cf.seek_from_start(0);
                                match cf.write(&buf) {
                                    Ok(_) => {
                                        let _ = cf.flush();
                                        esp_println::println!("K ok age {}", epochs_total)
                                    }
                                    Err(_) => esp_println::println!("K err"),
                                }
                            }
                        }
                    }
                }
            }
            // **板上的记事**：每 40 个纪元往 SD 追加一行（只追加，不改写）
            if tick % 40 == 0 {
                if let Some(vg) = sd.as_mut() {
                    let opened = vg.open_volume(VolumeIdx(0));
                    if let Ok(mut vol) = opened {
                        if let Ok(mut root) = vol.open_root_dir() {
                            if let Ok(mut f) =
                                root.open_file_in_dir("qiansui.log", FileMode::ReadWriteCreateOrAppend)
                            {
                                let mut tmp = [0u8; 96];
                                let mut fb = FmtBuf { b: &mut tmp, n: 0 };
                                use core::fmt::Write as _;
                                // 电量也进日志：她的体力是身体状态的一部分，跨重启能对着看
                                let bat_pct_now =
                                    batt_percent(rd_adc!(adc, pin_b10).saturating_mul(2));
                                let _ = write!(fb, "tick={} D={:.3} f={:.4} tok={} bat={}%\n", tick, d, fire, token, bat_pct_now);
                                match f.write(&fb.b[..fb.n]) {
                                    Ok(_) => esp_println::println!("L ok"),
                                    Err(_) => esp_println::println!("L err"),
                                }
                            }
                            // 端粒：把累计纪元写回。**固定 8 位、原地覆盖，不截断**——
                            // 先截断再写时，若硬复位正好落在中间，文件就空了，下次上电读成 0，
                            // 她会被"重生"。**2026-11-24 实测发生过：3400 → 0 → 重新数到 560。**
                            epochs_total = epochs_total.saturating_add(40);
                            // embedded-sdmmc 的 ReadWriteCreate 在文件已存在时返回 FileAlreadyExists，
                                // 所以用 CreateOrAppend（存在就打开），随后 seek 回 0 覆盖。
                                match root
                                    .open_file_in_dir("telomere.txt", FileMode::ReadWriteCreateOrAppend)
                                {
                                Ok(mut tf) => {
                                    let mut tb = [0u8; 16];
                                    let mut tfb = FmtBuf { b: &mut tb, n: 0 };
                                    use core::fmt::Write as _;
                                    let _ = write!(tfb, "{:08}", epochs_total);
                                    let sk = tf.seek_from_start(0);
                                    let wr = tf.write(&tfb.b[..tfb.n]);
                                    let _ = tf.flush();
                                    // 成功不吭声（每 40 纪元一次，别刷屏）；失败必须喊
                                    if !sk.is_ok() || !wr.is_ok() {
                                        esp_println::println!(
                                            "E telo {} seek={} write={}",
                                            epochs_total,
                                            sk.is_ok(),
                                            wr.is_ok()
                                        );
                                    }
                                }
                                Err(_) => esp_println::println!("E telo open"),
                            }
                        }
                    }
                }
            }
            // 画脸（每 10 个纪元一次，SPI 别太频繁）；每 40 个纪元切到地图页
            if tick % 10 == 0 {
                if let Some(dsp) = display.as_mut() {
                    let _ = dsp.clear(Rgb565::new(1, 2, 4));
                    let page = usize::from(show_map);
                    if page == 1 {
                        draw_map(dsp);
                        esp_println::println!("P map {}", tick);
                    } else {
                        esp_println::println!("P status {}", tick);
                    let white = MonoTextStyle::new(&FONT_10X20, Rgb565::WHITE);
                    let small = MonoTextStyle::new(&FONT_6X10, Rgb565::new(24, 48, 56));
                    let _ = Text::new("Qiansui", Point::new(6, 18), white).draw(dsp);
                    let face = match state {
                        5 => "(z_z)",
                        4 => "(*_*)",
                        3 => "(T_T)",
                        2 => "(-_-)",
                        1 => "(o_o)",
                        _ => "(^_^)",
                    };
                    let big = MonoTextStyle::new(&FONT_10X20, Rgb565::WHITE);
                    let _ = Text::new(face, Point::new(70, 60), big).draw(dsp);
                    // 她的回答（120 或 40 纪元后消失）——中文走点阵字库
                    if reply_ttl > 0 && say_back_n > 0 {
                        if let Ok(said) = core::str::from_utf8(&say_back[..say_back_n]) {
                            // **底部独占一条**（116..135）：屏上别的东西一律不画到这里，
                            // 先铺底色再画字，保证不会出现"压字"。
                            let _ = Rectangle::new(Point::new(0, 116), Size::new(240, 19))
                                .into_styled(PrimitiveStyle::with_fill(Rgb565::new(1, 2, 4)))
                                .draw(dsp);
                            draw_line(dsp, 6, 118, said, Rgb565::CYAN);
                        }
                    }
                    let mut tmp = [0u8; 40];
                    let mut fb = FmtBuf { b: &mut tmp, n: 0 };
                    use core::fmt::Write as _;
                    let _ = write!(fb, "D {:.2}  fr {:.3}", d, fire);
                    let txt = core::str::from_utf8(&fb.b[..fb.n]).unwrap_or("");
                    let _ = Text::new(txt, Point::new(6, 104), small).draw(dsp);
                    // 端粒：她活了多久（跨重启累计）
                    let mut tb2 = [0u8; 24];
                    let mut tfb2 = FmtBuf { b: &mut tb2, n: 0 };
                    let _ = write!(tfb2, "age {}", epochs_total);
                    let age = core::str::from_utf8(&tfb2.b[..tfb2.n]).unwrap_or("");
                    let _ = Text::new(age, Point::new(170, 18), small).draw(dsp);
                    // 电池候选脚（USB 插着/拔掉对比，哪个掉得多哪个是电池）
                    let mut bb = [0u8; 48];
                    let mut bfb = FmtBuf { b: &mut bb, n: 0 };
                    let mut bsum = 0u32;
                    for _ in 0..4 {
                        bsum += rd_adc!(adc, pin_b10) as u32;
                    }
                    let bmv = ((bsum / 4) as u16).saturating_mul(2);
                    let _ = write!(bfb, "bat {}%  {}mV", batt_percent(bmv), bmv);
                    let bline = core::str::from_utf8(&bfb.b[..bfb.n]).unwrap_or("");
                    let _ = Text::new(bline, Point::new(6, 34), small).draw(dsp);
                    // 她正在读的字（按键打出来的，Enter 才收行）
                    if let Ok(txt) = core::str::from_utf8(&typed[..tn]) {
                        let _ = Text::new(txt, Point::new(6, 52), small).draw(dsp);
                    }
                    // 温度原始码（未标定，只作相对量看）
                    let mut tb3 = [0u8; 24];
                    let mut tfb3 = FmtBuf { b: &mut tb3, n: 0 };
                    let _ = write!(tfb3, "t {}", ts_boot);
                    let tline = core::str::from_utf8(&tfb3.b[..tfb3.n]).unwrap_or("");
                    let _ = Text::new(tline, Point::new(170, 34), small).draw(dsp);
                    // **两根条已去掉**（2026-11-24 用户反馈"压字"）：它们画在 112/124，
                    // 压着 104 那行 D/fr，而且 D 和发放的数值本身就写在文字里。
                    }
                }
            }
            if d > 1.5 {
                led.set_high();
            } else {
                led.set_low();
            }
            // **睡觉**：600 纪元（≈8.5 分钟）没人碰，或 Fn+S。
            // 先把检查点与端粒写盘并 flush，再定 5 分钟的定时唤醒——**没有唤醒源 sleep_deep 会 panic**。
            // 醒来是复位，走正常开机路径；因为存档在 SD 上，醒来还是她。
            if sleep_now || last_touch.elapsed().as_secs() >= 600 {
                if let Some(vg) = sd.as_mut() {
                    let opened = vg.open_volume(VolumeIdx(0));
                    if let Ok(mut vol) = opened {
                        if let Ok(mut root) = vol.open_root_dir() {
                            if let Ok(mut cf) = root
                                .open_file_in_dir("ckpt.bin", FileMode::ReadWriteCreateOrAppend)
                            {
                                let mut buf = [0u8; N * 9 + 4];
                                engine.pack(epochs_total, &mut buf);
                                let _ = cf.seek_from_start(0);
                                let _ = cf.write(&buf);
                                let _ = cf.flush();
                            }
                            if let Ok(mut tf) = root
                                .open_file_in_dir("telomere.txt", FileMode::ReadWriteCreateOrAppend)
                            {
                                use core::fmt::Write as _;
                                let mut tb = [0u8; 16];
                                let mut tfb = FmtBuf { b: &mut tb, n: 0 };
                                let _ = write!(tfb, "{:08}", epochs_total);
                                let _ = tf.seek_from_start(0);
                                let _ = tf.write(&tfb.b[..tfb.n]);
                                let _ = tf.flush();
                            }
                        }
                    }
                }
                if let Some(dsp) = display.as_mut() {
                    let _ = dsp.clear(Rgb565::new(1, 2, 4));
                    let big = MonoTextStyle::new(&FONT_10X20, Rgb565::WHITE);
                    let _ = Text::new("(z_z)", Point::new(80, 56), big).draw(dsp);
                }
                esp_println::println!(
                    "H sleep 300 age {} idle_s {}",
                    epochs_total,
                    last_touch.elapsed().as_secs()
                );
                delay.delay_millis(400);
                lp.set_wakeup_deadline(Instant::now() + Duration::from_secs(300));
                lp.sleep_deep(RtcSleepConfig::deep());
            }
            esp_println::println!("S {} {} {}", state, (d * 100.0) as u32, (fire * 1000.0) as u32);
            delay.delay_millis(20);
        }
    }
}
