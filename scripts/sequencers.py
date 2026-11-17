"""测序仪注册表：**每一代基因组配一台自己的测序仪**

用户 2026-11-17：
「我们需要每一代对应的『测序仪』，**这也是后面的标准**，
SiG 这一代等把机制搭建完。」

## 标准（写死）

1. **一代一机**：每发布一个新版式，必须同时发布能读它的测序仪；
2. **测序仪只读不写**：它不修、不改、不迁移——**读旧一代不是它的职责**；
3. **测序仪必须报四样**：`版式 / 物种 / 字段 / 校验结果`；
4. **没测序仪的版式 = 不可读**，不许猜。

## 现在的登记状态

| 版式 | 测序仪 | 说明 |
| :--- | :--- | :--- |
| `g5` | ✅ 已登记 | 23 常数、280 bp |
| `SiG` | ⏳ **未登记** | **机制未搭完，暂不发布** |
| `g3`/`g4` | ⏳ 历史常数表未入库 | 需要时从 git 历史里取，不重建 |
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import genome_vault as vault
from scripts.genome_codec import (
    decode_genome,
    default_layout,
    species_barcode,
    verify_checksum,
)

INT_CONSTANTS = {"N", "L", "DEG", "RAD", "V", "K_pools", "field_radius", "refractory"}


@dataclass(frozen=True)
class Sequencer:
    """一台测序仪：**只读**，回答四样。"""

    version: str
    constants: dict

    def read(self, plus: str, seed_name: str = "net") -> dict:
        layout = default_layout(self.constants, {seed_name: 0}, int_constants=INT_CONSTANTS)
        fields = decode_genome(plus, layout)
        return {
            "version": self.version,
            "species": species_barcode(plus, layout),
            "length": len(plus),
            "fields": fields,
            "checksum_ok": verify_checksum(plus, layout),
        }


def _g5() -> Sequencer:
    return Sequencer("g5", dict(vault.CONSTANTS))


def _sig_read(plus: str, seed_name: str = "net") -> dict:
    """SiG 的测序仪：读段、程、两条轨、界、读法、基。"""
    from scripts.silicon_genome import basis_of, bound_of, is_decidable, read_mode, split_segment

    info = split_segment(plus)
    return {
        "version": "SiG",
        "species": info["head"]["species"],
        "length": len(plus),
        "organs": len(info["rail_a"]),
        "telomere_units": info["telomere_units"],
        "heterozygous": sum(
            1
            for a, b in zip(info["rail_a"], info["rail_b"], strict=False)
            if a["code"] != b["code"]
        ),
        "bound": bound_of(plus),
        "read_mode": read_mode(plus),
        "decidable": is_decidable(plus),
        "basis": list(basis_of(plus)),
        "checksum_ok": info["checksum_ok"],
    }


REGISTRY: dict[str, Sequencer | None] = {"g5": _g5(), "SiG": None}


def sequence(plus: str, version: str) -> dict:
    """按版式选测序仪。**没有测序仪就不许猜。**"""
    if version == "SiG":
        return _sig_read(plus)
    if version not in REGISTRY:
        raise KeyError(
            f"版式 {version} 没有测序仪。按标准，没测序仪的版式一律不可读——"
            "不许猜、不许按别的代的版式硬解。"
        )
    return REGISTRY[version].read(plus)


def available() -> list[str]:
    return sorted(REGISTRY)
