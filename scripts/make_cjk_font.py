"""把一份 OFL 中文字体裁成板子能直接画的 1-bit 位图表。

板子的字库只有 ASCII（`FONT_6X10`），中文上不了屏。这里生成一张
**16×16 单色点阵表**（ASCII + 全部 GB2312 汉字与符号），固件用
`include_bytes!` 打进 rodata，运行时二分查找。

输出格式（`assets/cjk16.bin`，小端）：

    magic  b"CJK1"        4 字节
    cell   1 字节          每格边长（16）
    count  u32             条目数
    records                每条 34 字节：u16 码点 + 32 字节位图（16 行 × 2 字节，MSB 先行）

用法：

    python scripts/make_cjk_font.py --font _scratch/font/NotoSansSC-Regular.otf

字体是 Noto Sans SC（SIL Open Font License 1.1），位图属于字体的衍生，
同样按 OFL 分发；**不要把 Windows 自带字体（宋体/微软雅黑）烤进公开仓**。
"""

from __future__ import annotations

import argparse
import pathlib
import struct

CELL = 16


def charset() -> list[int]:
    """ASCII + GB2312（汉字与全角符号），按码点排序去重。"""
    cps = set(range(0x20, 0x7F))
    for hi in range(0xA1, 0xF8):
        for lo in range(0xA1, 0xFF):
            try:
                ch = bytes([hi, lo]).decode("gb2312")
            except UnicodeDecodeError:
                continue
            cps.add(ord(ch))
    return sorted(cps)


def render(font, ch: str) -> bytes:
    from PIL import Image, ImageDraw

    img = Image.new("1", (CELL, CELL), 0)
    draw = ImageDraw.Draw(img)
    try:
        bbox = font.getbbox(ch)
    except Exception:
        bbox = (0, 0, CELL, CELL)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    dx = (CELL - w) // 2 - bbox[0]
    dy = (CELL - h) // 2 - bbox[1]
    draw.text((dx, dy), ch, fill=1, font=font)
    out = bytearray()
    px = img.load()
    for y in range(CELL):
        row = 0
        for x in range(CELL):
            if px[x, y]:
                row |= 1 << (15 - x)
        out += struct.pack(">H", row)
    return bytes(out)


def main() -> int:
    from PIL import ImageFont

    ap = argparse.ArgumentParser()
    ap.add_argument("--font", required=True)
    ap.add_argument("--size", type=int, default=16)
    ap.add_argument("--out", default="firmware/esp32_qiansui_rust/assets/cjk16.bin")
    args = ap.parse_args()

    font = ImageFont.truetype(args.font, args.size)
    cps = charset()
    records = bytearray()
    kept = 0
    for cp in cps:
        bits = render(font, chr(cp))
        if not any(bits):  # 空白字（字体里没有）不占空间
            continue
        records += struct.pack("<H", cp) + bits
        kept += 1
        if kept % 1000 == 0:
            print(f"  {kept} …", flush=True)
    blob = b"CJK1" + bytes([CELL]) + struct.pack("<I", kept) + bytes(records)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)
    print(f"{kept} 个字，{len(blob) / 1024:.1f} KiB → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
