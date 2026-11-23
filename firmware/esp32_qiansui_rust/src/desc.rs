//! ESP-IDF 应用描述块，**自己定义**而不是用 esp-bootloader-esp-idf。
//!
//! 原因（2026-11-23 实测）：那个 crate 把块放在 `.rodata_desc.appdesc`，
//! 而 esp-hal 1.2 的链接脚本只认 `.flash.appdesc`，且要求它在**第一个段的开头**
//! （镜像偏移 0x20）。外挂链接脚本只能把它并到 `.rodata` 之后，于是引导器在 0x20
//! 读到代码字节，报 "Image requires efuse blk rev >= v106.86" 并拒收。
//! 自己定义后，`.flash.appdesc` 就落在 0x3c000020 = 镜像偏移 0x20。

#[repr(C)]
pub struct AppDesc {
    magic_word: u32,
    secure_version: u32,
    reserv1: [u32; 2],
    version: [u8; 32],
    project_name: [u8; 32],
    time: [u8; 16],
    date: [u8; 16],
    idf_ver: [u8; 32],
    app_elf_sha256: [u8; 32],
    reserv2: [u32; 20],
    min_efuse_blk_rev_full: u16,
    max_efuse_blk_rev_full: u16,
}

const fn cstr<const N: usize>(s: &[u8]) -> [u8; N] {
    let mut out = [0u8; N];
    let mut i = 0;
    while i < s.len() && i + 1 < N {
        out[i] = s[i];
        i += 1;
    }
    out
}

#[unsafe(link_section = ".flash.appdesc")]
#[used]
#[unsafe(no_mangle)]
pub static ESP_APP_DESC: AppDesc = AppDesc {
    magic_word: 0xABCD_5432,
    secure_version: 0,
    reserv1: [0; 2],
    version: cstr(b"0.1.0"),
    project_name: cstr(b"qiansui-node"),
    time: cstr(b"00:00:00"),
    date: cstr(b"Nov 23 2026"),
    idf_ver: cstr(b"esp-hal-1.2.2"),
    app_elf_sha256: [0; 32],
    reserv2: [0; 20],
    min_efuse_blk_rev_full: 0,
    max_efuse_blk_rev_full: 0xFFFF,
};
