//! 把 esp-hal 的链接脚本接上。
//!
//! 缺了这一步，链接器会找不到 `CORE0_PIF_PMS_SIZE` / `USB_DEVICE` 这类符号
//! （它们是 esp-hal 的 ROM/外设脚本里定义的）。esp-hal 通过
//! `DEP_ESP_HAL_LINK_SEARCH` 告诉我们脚本在哪，这里把它转成 cargo 的链接参数。
use std::env;

fn main() {
    if let Ok(path) = env::var("DEP_ESP_HAL_LINK_SEARCH") {
        println!("cargo:rustc-link-search={path}");
    }
    println!("cargo:rustc-link-arg=-Tlinkall.x");
    // 把描述块从 `.rodata_desc.appdesc` 并进 esp-hal 1.2 认的 `.flash.appdesc`
    let manifest = env::var("CARGO_MANIFEST_DIR").unwrap();
    println!("cargo:rustc-link-search={manifest}");
    println!("cargo:rustc-link-arg=-Tappdesc.x");
}
