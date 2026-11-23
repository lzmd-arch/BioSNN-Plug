/* 兼容层：esp-hal 1.2.2 的链接脚本认 `.flash.appdesc`，
 * 而 esp-bootloader-esp-idf 0.1/0.2 把描述块放在 `.rodata_desc.appdesc`。
 * 这里把后者并进前者——否则引导器在镜像偏移 0x20 处读到的是无关字节
 * （实测被读成 "要求 efuse rev >= v106.86"，然后拒收）。 */
SECTIONS
{
  .flash.appdesc :
  {
    KEEP(*(.rodata_desc.appdesc))
    KEEP(*(.flash.appdesc))
  } > RODATA
}
