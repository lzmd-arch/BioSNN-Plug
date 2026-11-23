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
    analog::adc::{Adc, AdcConfig, Attenuation},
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
    raw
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
    let peripherals = esp_hal::init(esp_hal::Config::default());
    let delay = Delay::new();
    let mut led = Output::new(peripherals.GPIO2, Level::Low, OutputConfig::default());
    let mut engine = Engine::new();
    // **她的感官**：两路 ADC（GPIO1/2）。接不接传感器都能跑——悬空时读数是噪声，
    // 噪声也是世界；接上光敏/热敏之后，token 就随房间变。
    let mut ts_boot = 0u16;
    {
        let mut d0 = Delay::new();
        ts_boot = tsens_raw(&mut d0);
    }
    let mut adc_cfg = AdcConfig::new();
    let mut pin_a = adc_cfg.enable_pin(peripherals.GPIO1, Attenuation::_11dB);
    let mut pin_b = adc_cfg.enable_pin(peripherals.GPIO3, Attenuation::_11dB);
    let mut pin_b4 = adc_cfg.enable_pin(peripherals.GPIO4, Attenuation::_11dB);
    let mut pin_b5 = adc_cfg.enable_pin(peripherals.GPIO5, Attenuation::_11dB);
    let mut pin_b6 = adc_cfg.enable_pin(peripherals.GPIO6, Attenuation::_11dB);
    let mut pin_b7 = adc_cfg.enable_pin(peripherals.GPIO7, Attenuation::_11dB);
    let mut pin_b8 = adc_cfg.enable_pin(peripherals.GPIO8, Attenuation::_11dB);
    let mut pin_b9 = adc_cfg.enable_pin(peripherals.GPIO9, Attenuation::_11dB);
    let mut pin_b10 = adc_cfg.enable_pin(peripherals.GPIO10, Attenuation::_11dB);
    let mut adc = Adc::new(peripherals.ADC1, adc_cfg);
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
                    }
                }
            }
        }
    }
    if let Some(vg) = sd.as_mut() {
        let opened = vg.open_volume(VolumeIdx(0));
        if let Ok(mut vol) = opened {
            if let Ok(mut root) = vol.open_root_dir() {
                if let Ok(mut f) = root.open_file_in_dir("ckpt.bin", FileMode::ReadOnly) {
                    let mut buf = [0u8; N * 9 + 4];
                    if let Ok(n) = f.read(&mut buf) {
                        let age = engine.unpack(&buf[..n]);
                        esp_println::println!("H ckpt loaded age {}", age);
                    }
                }
            }
        }
    }
    esp_println::println!("H telomere {} epochs", epochs_total);
    let cands = [
        rd_adc!(adc, pin_b4),
        rd_adc!(adc, pin_b5),
        rd_adc!(adc, pin_b6),
        rd_adc!(adc, pin_b7),
        rd_adc!(adc, pin_b8),
        rd_adc!(adc, pin_b9),
        rd_adc!(adc, pin_b10),
    ];
    esp_println::println!("H adc 4..10 {:?}", cands);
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
            // token 由两路 ADC 混合而来（低 6 位）；换传感器只换这里
            let token = (((a0 as u32) ^ ((a1 as u32) << 1)) & (VOCAB as u32 - 1)) as usize;
            let (d, fire) = engine.epoch(token);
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
                                .open_file_in_dir("ckpt.bin", FileMode::ReadWriteCreateOrTruncate)
                            {
                                let mut buf = [0u8; N * 9 + 4];
                                engine.pack(epochs_total, &mut buf);
                                match cf.write(&buf) {
                                    Ok(_) => esp_println::println!("K ok age {}", epochs_total),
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
                                let _ = write!(fb, "tick={} D={:.3} f={:.4} tok={}
", tick, d, fire, token);
                                match f.write(&fb.b[..fb.n]) {
                                    Ok(_) => esp_println::println!("L ok"),
                                    Err(_) => esp_println::println!("L err"),
                                }
                            }
                            // 端粒：把累计纪元写回（小文件，整写）
                            epochs_total = epochs_total.saturating_add(40);
                            if let Ok(mut tf) = root.open_file_in_dir(
                                "telomere.txt",
                                FileMode::ReadWriteCreateOrTruncate,
                            ) {
                                let mut tb = [0u8; 16];
                                let mut tfb = FmtBuf { b: &mut tb, n: 0 };
                                use core::fmt::Write as _;
                                let _ = write!(tfb, "{}", epochs_total);
                                let _ = tf.write(&tfb.b[..tfb.n]);
                            }
                        }
                    }
                }
            }
            let state = if fire < 0.002 {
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
            // 画脸（每 10 个纪元一次，SPI 别太频繁）；每 40 个纪元切到地图页
            if tick % 10 == 0 {
                if let Some(dsp) = display.as_mut() {
                    let _ = dsp.clear(Rgb565::new(1, 2, 4));
                    let page = (tick / 15) % 2;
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
                    let _ = Text::new(face, Point::new(70, 70), big).draw(dsp);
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
                    let _ = write!(bfb, "a4 {} a5 {} a7 {}", cands[0], cands[1], cands[3]);
                    let bline = core::str::from_utf8(&bfb.b[..bfb.n]).unwrap_or("");
                    let _ = Text::new(bline, Point::new(6, 34), small).draw(dsp);
                    // 温度原始码（未标定，只作相对量看）
                    let mut tb3 = [0u8; 24];
                    let mut tfb3 = FmtBuf { b: &mut tb3, n: 0 };
                    let _ = write!(tfb3, "t {}", ts_boot);
                    let tline = core::str::from_utf8(&tfb3.b[..tfb3.n]).unwrap_or("");
                    let _ = Text::new(tline, Point::new(170, 34), small).draw(dsp);
                    // 两根条
                    let bar = |dsp: &mut _, y: i32, v: f32, c: Rgb565| {
                        let w = (v.clamp(0.0, 1.0) * 200.0) as u32;
                        let _ = Rectangle::new(Point::new(6, y), Size::new(200, 6))
                            .into_styled(PrimitiveStyle::with_stroke(c, 1))
                            .draw(dsp);
                        let _ = Rectangle::new(Point::new(7, y + 1), Size::new(w, 4))
                            .into_styled(PrimitiveStyle::with_fill(c))
                            .draw(dsp);
                    };
                    bar(dsp, 112, ((d - 1.0) / 2.0).clamp(0.0, 1.0), Rgb565::CYAN);
                    bar(dsp, 124, (fire / 0.3).clamp(0.0, 1.0), Rgb565::new(31, 40, 0));
                    }
                }
            }
            if d > 1.5 {
                led.set_high();
            } else {
                led.set_low();
            }
            esp_println::println!("S {} {} {}", state, (d * 100.0) as u32, (fire * 1000.0) as u32);
            delay.delay_millis(20);
        }
    }
}
