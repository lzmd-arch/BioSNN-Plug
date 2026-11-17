"""基因组 v2 原型：**核心区定宽 + 附属区自描述**，核心逐位不变

## 这个原型只证明一条性质

> **往附属区插入任何东西，核心区的碱基必须逐位不变。**

其余（接线表 L2、程序带 L3、完整变异语义）不在本原型范围内。

## 版式

```
[ 核心区：定宽、绝对位置、双螺旋、校验和 ]  ← 长度恒定，永不移动
[ 附属区：cassette 串，自描述、可增删   ]
```

cassette：

```
[TAG 8][LEN 8][ADDR 16][PAYLOAD n][CHECK 8]
```

- `TAG`：部件类型，来自码表；**不认识的整段跳过**；
- `LEN`：payload 长度（8 bp base-4 ⇒ 最大 65536）；
- `ADDR`：由 `sha256(TAG|序号)` 派生 —— **不随插入移动**；
- `CHECK`：本条 cassette 自己的校验 —— **坏了只坏这一条**。

## 判据（写死）

- **V2-1 核心不变** ★★：追加任意条 cassette，`core_bytes()` 逐位相同；
- **V2-2 未知跳过**：读者不认识某个 TAG 时，其余 cassette 仍能读出；
- **V2-3 局部损坏**：篡改一条 payload，只有那条 CHECK 失败，核心与其余不受影响；
- **V2-4 地址稳定**：在中间插入一条，前后条目的 `ADDR` 都不变；
- **V2-5 核心仍可判定**：追加之后，核心区仍能按定宽解码并给出常数表。
"""

from __future__ import annotations

import hashlib

from scripts.genome_codec import ALPHABET, decode_int, encode_int

CORE_LEN = 96  # 核心区固定 96 bp（6 个 16 bp 字段）
FIELD_W = 16


def _b36(seq: str) -> int:
    n = 0
    for ch in seq:
        n = n * 4 + ALPHABET.index(ch)
    return n


def _digest_bases(text: str, width: int) -> str:
    """从任意文本派生一段定宽碱基串。"""
    n = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
    return encode_int(n % (4**width), width)


# --------------------------------------------------------------------------- #
# 核心区
# --------------------------------------------------------------------------- #
CORE_NAMES = ("SPECIES", "SENTINEL", "N_KIND", "BASIC_A", "BASIC_B", "CORE_SUM")


def build_core(values: dict[str, int]) -> str:
    """**核心区**：定宽、绝对位置。长度恒为 `CORE_LEN`。"""
    body = "".join(
        encode_int(int(values.get(n, 0)) % (4**FIELD_W), FIELD_W) for n in CORE_NAMES[:-1]
    )
    assert len(body) == CORE_LEN - FIELD_W
    return body + _digest_bases(body, FIELD_W)


def core_bytes(seq: str) -> str:
    return seq[:CORE_LEN]


def decode_core(seq: str) -> dict[str, int]:
    core = core_bytes(seq)
    return {n: decode_int(core[i * FIELD_W : (i + 1) * FIELD_W]) for i, n in enumerate(CORE_NAMES)}


def core_ok(seq: str) -> bool:
    core = core_bytes(seq)
    body, tail = core[:-FIELD_W], core[-FIELD_W:]
    return tail == _digest_bases(body, FIELD_W)


# --------------------------------------------------------------------------- #
# 附属区
# --------------------------------------------------------------------------- #
def _cassette(tag: str, index: int, payload: str) -> str:
    assert len(tag) == 8
    tag_p = tag
    len_p = encode_int(len(payload), 8)
    addr = _digest_bases(f"{tag}|{index}", 16)
    body = tag_p + len_p + addr + payload
    return body + _digest_bases(body, 8)


def append(seq: str, tag: str, payload_bases: str) -> str:
    """往附属区**追加**一条。核心区不动。"""
    index = sum(1 for t, _a, _p in read_cassettes(seq) if t == tag)
    return seq + _cassette(tag, index, payload_bases)


def read_cassettes(seq: str, known: set[str] | None = None) -> list[tuple[str, str, str]]:
    """按 `TAG` 扫描。`known=None` 表示全认；否则**不认识的整段跳过**。"""
    out: list[tuple[str, str, str]] = []
    i = CORE_LEN
    while i + 40 <= len(seq):
        tag = seq[i : i + 8]
        n = _b36(seq[i + 8 : i + 16])
        addr = seq[i + 16 : i + 32]
        pay = seq[i + 32 : i + 32 + n]
        chk = seq[i + 32 + n : i + 40 + n]
        if len(chk) < 8:
            break
        good = chk == _digest_bases(tag + seq[i + 8 : i + 32] + pay, 8)
        if (known is None or tag in known) and good:
            out.append((tag, addr, pay))
        i += 40 + n
    return out


def corrupt_payload(seq: str, which: int) -> str:
    """把第 `which` 条 cassette 的 payload 第一位改掉（局部损坏）。"""
    positions = []
    i = CORE_LEN
    while i + 40 <= len(seq):
        n = _b36(seq[i + 8 : i + 16])
        positions.append(i + 32)
        i += 40 + n
    pos = positions[which]
    old = seq[pos]
    new = ALPHABET[(ALPHABET.index(old) + 1) % 4]
    return seq[:pos] + new + seq[pos + 1 :]
