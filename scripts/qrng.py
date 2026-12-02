"""出生熵：**不可播种 / 不可读出 / 不可复制**的那一份随机性。

## 为什么需要它

基因组（§41）决定**物种、常数、种子**，但它决定不了**这一个个体**。
`m6bf` 会证明：在纯确定性实现里，个体 = (种子, 历史)，因而**可克隆、可重放**。
要打破这一点，出生时必须消费一份**没有被记录下来的**熵。

## 三个性质各自靠什么

| 性质 | 靠什么 | 不靠什么 |
| :--- | :--- | :--- |
| **不可播种** | 熵不来自任何可复现的 PRNG 种子 | 不是"用另一个种子播种" |
| **不可读出** | **消费即擦除**：只留 sha256 承诺，原文立刻丢弃 | 不是"存起来但不给别人看" |
| **不可复制** | 承诺只能**验证**、不能**还原** | 不保证快照不可克隆 |

## 量子源的真实边界（必须写清，不许含糊）

外部量子信标（NIST Randomness Beacon）**是公开的**：它在发布前不可预测，
但**发布后任何人可查**。所以它提供的是

> **出生时不可预测** —— 不能预先算出这个个体是谁；

它**不提供** "事后不可复现"——知道出生时刻的人可以取回那一段。

**保密性来自本机熵源**（`os.urandom`），量子成分负责"不是纯计算产物"。
两者**混在一起**，谁单独被攻破都不足以还原。

⇒ 诚实说法：**这是「不可复现」，不是「不可克隆」。**
拿到运行中的完整状态快照仍然可以克隆。真正的不可克隆需要状态本身不可读出，
那是硬件层面的事，软件模拟做不到。

## 纪律

- **原文绝不落盘、绝不进日志、绝不进基因组**；
- 承诺（`sha256`）可以存、可以公开——它只能验证，不能还原；
- 网络不可用时退回本机熵源，并**如实标注** `source`。
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request

BEACON = "https://beacon.nist.gov/beacon/2.0/pulse/last"
#: 取信标的超时。**10 s → 2 s**（2026-12-02）：网络不通时每次出生都要等满超时
#: （实数实测 5 s），而它是 64 字节的一次性取用——2 s 在正常网络下绰绰有余。
#: 失败照旧回退本机熵，`birth_source` 会如实标注（"os" 而不是 "os+qrng"）。
TIMEOUT = 2.0
#: 出生熵的字节数。32 字节 = 256 bit，足够。
BIRTH_BYTES = 32


def fetch_quantum(nbytes: int = 64, timeout: float = TIMEOUT) -> bytes | None:
    """取一段外部量子信标的输出。失败返回 `None`（由调用方决定退路）。

    NIST 信标每 60 s 一个脉冲，每次 512 bit（64 字节）。
    **同一分钟内多次调用会拿到同一段** —— 它是"随时间变化的外部量"，不是取之不尽的随机流。
    """
    try:
        with urllib.request.urlopen(BEACON, timeout=timeout) as fh:
            pulse = json.loads(fh.read().decode())["pulse"]
        raw = bytes.fromhex(pulse["outputValue"])
    except Exception:
        return None
    return raw[:nbytes]


def mix(local: bytes, quantum: bytes | None) -> bytes:
    """本机熵 ⊕ 量子熵。**量子成分缺失时不算失败**，但会被如实标注。"""
    h = hashlib.sha256(b"birth-v1")
    h.update(local)
    if quantum is not None:
        h.update(b"|q|")
        h.update(quantum)
    return h.digest()


class BirthEntropy:
    """一次性出生熵。**消费后原文即擦除，只留承诺。**

    用法：

    ```
    b = BirthEntropy()
    seed = b.seed  # 用掉它
    b.wipe()  # 立刻擦除原文
    b.commitment  # 之后只能验证，不能还原
    ```
    """

    __slots__ = ("_commitment", "_raw", "_source", "_used")

    def __init__(self, nbytes: int = BIRTH_BYTES, *, allow_network: bool = True) -> None:
        quantum = fetch_quantum() if allow_network else None
        local = os.urandom(nbytes)
        self._raw: bytes | None = mix(local, quantum)
        self._commitment = hashlib.sha256(b"commit|" + self._raw).hexdigest()
        self._source = "os+qrng" if quantum is not None else "os"
        self._used = False

    @property
    def commitment(self) -> str:
        """出生承诺。**可以公开**：它只能验证，不能还原。"""
        return self._commitment

    @property
    def source(self) -> str:
        return self._source

    @property
    def seed(self) -> int:
        """取出种子。**只能取一次。**"""
        if self._used or self._raw is None:
            raise RuntimeError("出生熵只能消费一次；已擦除。")
        self._used = True
        return int.from_bytes(self._raw, "big")

    def wipe(self) -> None:
        """擦除原文。Python 无法保证内存零化，但至少不再持有引用。"""
        self._raw = None

    def verify(self, candidate: bytes) -> bool:
        """验证一段候选熵是不是这一份。**不还原、只比对。**"""
        return hashlib.sha256(b"commit|" + candidate).hexdigest() == self._commitment

    def __repr__(self) -> str:  # 绝不打印原文
        return f"BirthEntropy(source={self._source}, commitment={self._commitment[:16]}…)"
