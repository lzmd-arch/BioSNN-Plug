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
    time::Instant,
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

#[main]
fn main() -> ! {
    let peripherals = esp_hal::init(esp_hal::Config::default());
    let delay = Delay::new();
    let mut led = Output::new(peripherals.GPIO2, Level::Low, OutputConfig::default());
    let mut engine = Engine::new();
    // **她的感官**：两路 ADC（GPIO1/2）。接不接传感器都能跑——悬空时读数是噪声，
    // 噪声也是世界；接上光敏/热敏之后，token 就随房间变。
    let mut adc_cfg = AdcConfig::new();
    let mut pin_a = adc_cfg.enable_pin(peripherals.GPIO1, Attenuation::_11dB);
    let mut pin_b = adc_cfg.enable_pin(peripherals.GPIO3, Attenuation::_11dB);
    let mut adc = Adc::new(peripherals.ADC1, adc_cfg);
    let mut tick = 0u32;
    let mut t_last = Instant::now();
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
