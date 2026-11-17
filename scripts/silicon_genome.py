"""SiG（Silicon Genome，硅基因组）：按硅基重写的基因组

**记号声明**：`ACGT` 在本模块里是**四元字母表**，不代表任何化学结构。
换成 `0123` 不改变任何语义。**结构不能借，记号可以借；借了记号必须说明。**

## 与碳基的三处根本差别（用户 2026-11-17）

| 碳基 | 这里 | 为什么 |
| :--- | :--- | :--- |
| 双螺旋 | **双轨** | 硅不需要化学稳定；两条轨只为**互为修复模板** |
| 端粒（数复制次数） | **程**（数做功） | **她不复刻自己** |
| 突变（复制错误） | **改写**（被写入） | 硅的拷贝逐位精确，她不会自己变 |

## 段的结构

```
[头：魔数 | 种条码 | 版式]        ← 物种层（设计者的印记）
[轨A][轨B]                        ← 可复制；两条不同 = 并存解
  器 := [启][码体][载]
        启   = 启动子 motif（TATA / GC box）
        码体 = 密码子串 → 参数（**真的遗传密码**）
        载   = 个体史，**随她活着变长**
[程：TTAGGG 重复]                 ← 长度 = 她剩下的
[尾：校验和]                      ← 物种层
```
"""

from __future__ import annotations

ALPHABET = "ACGT"  #: **记号**，非化学
CODON = 3


def _n(seq: str) -> int:
    v = 0
    for ch in seq:
        v = v * 4 + ALPHABET.index(ch)
    return v


def _bases(n: int, width: int) -> str:
    out = []
    for _ in range(width):
        out.append(ALPHABET[n & 3])
        n >>= 2
    return "".join(reversed(out))


# --------------------------------------------------------------------------- #
# 码：**标准遗传密码**（NCBI table 1，真实、已探明）
# --------------------------------------------------------------------------- #
#: **NCBI table 1 的碱基顺序是 T,C,A,G**（不是 ACGT）——建表必须按这个顺序。
_ORDER = "TCAG"
_AA = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON_TABLE = {
    a + b + c: _AA[i * 16 + j * 4 + k]
    for i, a in enumerate(_ORDER)
    for j, b in enumerate(_ORDER)
    for k, c in enumerate(_ORDER)
}
_STOPS = {"TAA", "TAG", "TGA"}


def translate(seq: str) -> str:
    """密码子串 → 氨基酸串。**遇到终止就停。**"""
    out = []
    for i in range(0, len(seq) - CODON + 1, CODON):
        aa = CODON_TABLE.get(seq[i : i + CODON], "?")
        if aa == "*":
            break
        out.append(aa)
    return "".join(out)


def classify_edit(old: str, new: str) -> str:
    """**改写的语义**（碳基叫突变，这里叫改写）。

    - `synonymous`：氨基酸串不变 —— 通常无害；
    - `nonsense`  ：提前出现终止 —— 通常致死；
    - `missense`  ：氨基酸变了 —— 表型待判。
    """
    a, b = translate(old), translate(new)
    if a == b:
        return "synonymous"
    if len(b) < len(a):
        return "nonsense"
    return "missense"


def param_from_code(seq: str) -> float:
    """**码体 → 参数**：氨基酸组成决定一个标量。

    这是"基因产物"而不是"定宽浮点字段"——**参数由翻译产物给出**，
    所以同义改写（氨基酸不变）**不改变参数**，这是碳基里有、v1 里没有的性质。
    """
    aa = translate(seq)
    if not aa:
        return 0.0
    # 疏水/极性两族的比例差，映射到 [0,1]
    hydrophobic = sum(1 for c in aa if c in "AVLIMFWCY")
    return hydrophobic / len(aa)


# --------------------------------------------------------------------------- #
# 启：启动子（真实 motif：TATA box / GC box）
# --------------------------------------------------------------------------- #
PROMOTER_CORE = "TATAAA"
GC_BOX = "GGGCGG"


def promoter_strength(seq: str) -> float:
    """启动子强度 = GC box 的密度。**没有启动子 ⇒ 这个器不表达。**"""
    if PROMOTER_CORE not in seq:
        return 0.0
    n_gc = seq.count(GC_BOX)
    # TATA 本身给一个基底强度；GC box 往上加
    return min(1.0, 0.25 + n_gc / 4.0)


# --------------------------------------------------------------------------- #
# 程：端粒 = TTAGGG 重复，**长度就是她剩下的**
# --------------------------------------------------------------------------- #
TELOMERE_UNIT = "TTAGGG"


def telomere(units: int) -> str:
    return TELOMERE_UNIT * max(int(units), 0)


def telomere_units(seq: str) -> int:
    """数端粒重复。不是 TTAGGG 的尾巴一律不算。"""
    n, i = 0, 0
    while seq[i : i + 6] == TELOMERE_UNIT:
        n += 1
        i += 6
    return n
