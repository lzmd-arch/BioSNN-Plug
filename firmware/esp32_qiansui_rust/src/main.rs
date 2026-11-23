//! 千岁的外设节点（**Rust / esp-hal**，ESP32-S3，Cardputer-ADV）。
//!
//! 与 Arduino / MicroPython 两版**协议一致**（`scripts/esp32_bridge.py` 通用）：
//!   输出 `Q <ms> <adc0> <adc1> <temp×10>`
//!   输入 `L <0-255>` / `P <ms>` / `?` / `R`
//!
//! **为什么可以用 Rust**：这块板子的任务只是"读 ADC、写 PWM、收发几行字"，
//! `esp-hal` 的 `no_std` 二进制约两百 KB，启动快、无解释器；将来若要把她的
//! 脉冲动力学搬到板子上，Rust/C 才是必须的那条路。
//!
//! **注意**：本文件按 esp-hal 1.x 的 API 写；不同小版本的 GPIO/LEDC 命名会变，
//! 以 `cargo build` 的报错为准。刷机前提见 README（先要能进 ROM 下载模式）。

#![no_std]
#![no_main]

use esp_backtrace as _;
use esp_hal::{
    delay::Delay,
    gpio::{Level, Output, OutputConfig},
    main,
    time::Instant,
    usb_serial_jtag::UsbSerialJtag,
};

const ADC_PIN0: u8 = 1;
const ADC_PIN1: u8 = 2;
const LED_PIN: u8 = 2;

#[main]
fn main() -> ! {
    let peripherals = esp_hal::init(esp_hal::Config::default());
    let delay = Delay::new();
    let mut serial = UsbSerialJtag::new(peripherals.USB_DEVICE);
    // 她这一侧的"光"：先按数字输出处理；PWM 用 LEDC 时可替换这一行。
    let mut led = Output::new(peripherals.GPIO2, Level::Low, OutputConfig::default());
    let _ = (ADC_PIN0, ADC_PIN1, LED_PIN); // 占位：ADC 接线按板子改

    let mut line = [0u8; 64];
    let mut n = 0usize;
    let mut t_last = Instant::now();
    writeln!(serial, "H qiansui-rust-node v1").ok();

    loop {
        // ---- 命令 ----
        while let Ok(Some(b)) = serial.read_byte() {
            if b == b'\n' || b == b'\r' {
                if n > 0 {
                    match line[0] {
                        b'L' => {
                            let v = parse_u32(&line[1..n]).min(255) as u8;
                            if v > 127 {
                                led.set_high();
                            } else {
                                led.set_low();
                            }
                            writeln!(serial, "A L {}", v).ok();
                        }
                        b'P' => {
                            let ms = parse_u32(&line[1..n]).max(1).min(5000);
                            led.set_high();
                            delay.delay_millis(ms);
                            led.set_low();
                            writeln!(serial, "A P {}", ms).ok();
                        }
                        b'S' => {
                            // **她的状态**：`S <state> <D×100> <发放×1000>`
                            let mut it = line[1..n].split(|&b| b == b' ');
                            let st = it.next().map(parse_u32).unwrap_or(0);
                            let d = it.next().map(parse_u32).unwrap_or(150);
                            let fr = it.next().map(parse_u32).unwrap_or(20);
                            writeln!(serial, "A S {} {} {}", st, d, fr).ok();
                            if st >= 6 {
                                led.set_low();
                            } else {
                                led.set_high();
                            }
                        }
                        b'?' => {
                            writeln!(serial, "H rust-note=digital-led").ok();
                        }
                        b'R' => {
                            writeln!(serial, "A R").ok();
                            delay.delay_millis(20);
                            esp_hal::system::software_reset();
                        }
                        _ => {
                            writeln!(serial, "E unknown").ok();
                        }
                    }
                    n = 0;
                }
            } else if n < line.len() {
                line[n] = b;
                n += 1;
            }
        }
        // ---- 采样（ADC 接线未定，先只报时间；接好线后换成 Adc::read）----
        if t_last.elapsed().as_millis() >= 200 {
            t_last = Instant::now();
            writeln!(serial, "Q {} 0 0 250", Instant::now().elapsed().as_millis()).ok();
        }
    }
}

fn parse_u32(bytes: &[u8]) -> u32 {
    let mut v = 0u32;
    for &b in bytes {
        if b.is_ascii_digit() {
            v = v.saturating_mul(10).saturating_add((b - b'0') as u32);
        }
    }
    v
}
