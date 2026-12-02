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

import functools

ALPHABET = "ACGT"  #: **记号**，非化学
CODON = 3  # law=instrument 编码格式


def _n(seq: str) -> int:
    v = 0
    for ch in seq:
        v = v * 4 + ALPHABET.index(ch)  # law=instrument 编码格式
    return v


def _bases(n: int, width: int) -> str:
    out = []
    for _ in range(width):
        out.append(ALPHABET[n & 3])  # law=instrument 编码格式
        n >>= 2
    return "".join(reversed(out))


# --------------------------------------------------------------------------- #
# 码：**标准遗传密码**（NCBI table 1，真实、已探明）
# --------------------------------------------------------------------------- #
#: **NCBI table 1 的碱基顺序是 T,C,A,G**（不是 ACGT）——建表必须按这个顺序。
_ORDER = "TCAG"
_AA = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON_TABLE = {
    a + b + c: _AA[i * 16 + j * 4 + k]  # law=instrument 格式/长度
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
# 曾经的 `PROMOTER_CORE`/`GC_BOX`（TATA 盒 / GC 盒）已删除：那套**模体匹配**在
# "全体启动子都是 TATAAA"下退化成常数，见 `promoter_strength` 的说明。
# 启动子现在按**定宽数值**解释，不再按模体解释。
#: **启动子定宽（碱基）**。它同时是"强度 = 6 位数值"的分级依据 ⇒ 4096 级。
PROMOTER_LEN = 6  # law=instrument 编码格式

#: **这一代的规格标记**。2026-11-18 启动子语义从「模体匹配」改成「6 位数值」——
#: 同一段基因组在新解释器下给出**不同的表型** ⇒ 这是格式断裂，代际必须加一。
#: 档案馆按此分格：旧 SiG 一格、新的一代另开一格，互不覆盖。
SIG_SPEC = "SiG3"


def promoter_strength(seq: str) -> float:
    """**启动子强度 = 6 位碱基作为一个数值**（4096 级，0–1）。

    ## 旧实现是一个缺陷，不是设计

    原来只认 TATA 盒（有 ⇒ 0.25，无 ⇒ 0），而 `birth` **把所有启动子都写成 `TATAAA`**
    ⇒ 它对**全体、全器恒为 0.25** ⇒ 它根本不是调控元件，是**"全体 ×0.25 的常数缩放"**。

    后果（全部实测）：
    - 器值被压到 **0.03–0.16**（本体 0.12–0.64）；
    - 温标 `T` 的跨度只有 **1.22×** ⇒ 那一条检验没有分辨力；
    - 效价通道 **0/40 个体**能读到。

    ⇒ 改成数值：**每个器一个不同的乘子**，器值铺到 0–1。
    """
    return _n(seq) / max(4 ** len(seq) - 1, 1)  # law=genome 碱基表大小（ACGT）


# --------------------------------------------------------------------------- #
# 程：端粒 = TTAGGG 重复，**长度就是她剩下的**
# --------------------------------------------------------------------------- #
TELOMERE_UNIT = "TTAGGG"
#: **轨间分隔**：不是 TTAGGG，所以程的计数会在这里停下。
RAIL_SEP = "AAAAAA"


def telomere(units: int) -> str:
    return TELOMERE_UNIT * max(int(units), 0)


def telomere_units(seq: str) -> int:
    """数端粒重复。不是 TTAGGG 的尾巴一律不算。"""
    n, i = 0, 0
    while seq[i : i + 6] == TELOMERE_UNIT:  # law=instrument 编码格式
        n += 1
        i += 6  # law=instrument 编码格式
    return n


# --------------------------------------------------------------------------- #
# 段（segment）：头 + 程 + 双轨（器串）+ 尾
# --------------------------------------------------------------------------- #
#
# [0:8]    魔数            ← 物种层
# [8:24]   种条码          ← 物种层
# [24:32]  版式            ← 物种层
# [32:]    程：TTAGGG×k    ← **变长；长度就是她剩下的**
#          轨A：器串
#          轨B：器串
# [末 8]   校验和          ← 物种层
#
# 器 := [LEN 8][CLEN 8][启 6][码体 3c][载 k]
#        LEN = 本器在 LEN 之后的字节数；CLEN = 载的长度
MAGIC = "ACGTACGT"
#: 一个 SiG 段的最短长度（头 32 + 尾 8）
MIN_SEGMENT = 40  # law=instrument 段格式
MAGIC_LEN = len(MAGIC)  # law=instrument 段格式
LAYER = {
    "MAGIC": "species",
    "SPECIES": "species",
    "LAYOUT": "species",
    "TELOMERE": "biological",
    "RAIL": "biological",
    "CHECKSUM": "species",
}


def _enc(n: int, w: int) -> str:
    return _bases(n, w)


def _dec(seq: str) -> int:
    return _n(seq)


def _checksum(seq: str) -> str:
    import hashlib as _h

    return _bases(
        int.from_bytes(_h.sha256(seq.encode()).digest()[:4], "big"),  # law=instrument 派生
        8,  # law=instrument 编码格式
    )  # law=instrument 切片


def build_organ(promoter: str, code: str, carrier: str = "") -> str:
    """造一个器：启 + 码体 + 载。"""
    if len(promoter) != 6:  # law=instrument 格式/长度
        raise ValueError("启动子必须是 6 个碱基")
    if len(code) % CODON:
        raise ValueError("码体长度必须是密码子的整数倍")
    body = promoter + code + carrier
    return _enc(len(body), 8) + _enc(len(carrier), 8) + body  # law=instrument 格式/长度


def read_organs(seq: str, start: int) -> tuple[list[dict], int]:
    """从 `start` 起读器串，返回 `(器列表, 结束位置)`。"""
    out, i = [], start
    while True:  # 解析到读不出合法器为止
        if i + 16 > len(seq):  # law=instrument 格式/长度
            break
        body_len = _dec(seq[i : i + 8])  # law=instrument 格式/长度
        c_len = _dec(seq[i + 8 : i + 16])  # law=instrument 格式/长度
        if body_len <= 0 or i + 16 + body_len > len(seq):  # law=instrument 格式/长度
            break
        body = seq[i + 16 : i + 16 + body_len]  # law=instrument 段头格式
        code_len = body_len - 6 - c_len  # law=instrument 编码格式
        if code_len < 0 or code_len % CODON:
            break
        out.append(
            {
                "promoter": body[:6],  # law=instrument 切片
                "code": body[6 : 6 + code_len],  # law=instrument 编码格式
                "carrier": body[6 + code_len :],  # law=instrument 编码格式
                "start": i,
            }
        )
        i += 16 + body_len  # law=instrument 段头格式
    return out, i


def organ_param(org: dict) -> float:
    """**器 → 参数**：启动子强度 × 码体产物。没启动子就不表达（= 0）。"""
    return promoter_strength(org["promoter"]) * param_from_code(org["code"])


def build_segment(
    organs_a: list[str],
    organs_b: list[str],
    telomere_repeats: int,
    species: str,
    layout: str = "SIG10000",
) -> str:
    head = MAGIC + species + layout
    body = head + telomere(telomere_repeats) + "".join(organs_a)
    body += RAIL_SEP + "".join(organs_b)
    return body + _checksum(body)


#: **基因组解析缓存的格数**：同时活着的段数（一个个体一条段，最多同时几代）。
_DECODE_CACHE = 8  # law=rate


@functools.lru_cache(maxsize=_DECODE_CACHE)
def _split_parsed(seq: str) -> dict:
    return _split_segment_raw(seq)


def split_segment(seq: str) -> dict:
    """拆开：头、程、两条轨、尾。

    **解析结果缓存**（2026-12-02）：同一条段在 `refresh_derived()` 里会被十六个解码函数
    各解一遍（16k 碱基 × 16 次），一次 `refresh_derived` 比整个纪元步进还贵。
    缓存键是**不可变的字符串**，天然正确；**改返回值的地方必须先拷贝**
    （`set_organ_value` / `nudge_organ` 都这么做了）。
    """
    return _split_parsed(seq)


def _split_segment_raw(seq: str) -> dict:
    """真正的解析。"""
    # **必须校验 MAGIC**：不校验的解析器会接受垃圾。
    # 2026-11-18 实测：一段 73.8% 是 A 的随机输出被"成功解析"了 ⇒ 审计链上的洞。
    if len(seq) < MIN_SEGMENT or seq[0:MAGIC_LEN] != MAGIC:
        raise ValueError(f"不是 SiG 段：MAGIC 应为 {MAGIC}，实为 {seq[0:MAGIC_LEN]!r}")
    head = {"magic": seq[0:8], "species": seq[8:24], "layout": seq[24:32]}  # law=instrument 切片
    rest = seq[32:]  # law=instrument 段头格式
    k = telomere_units(rest)
    rail_start = 32 + 6 * k  # law=instrument 段头格式
    ra, end_a = read_organs(seq, rail_start)
    end_a2 = end_a + len(RAIL_SEP) if seq[end_a : end_a + len(RAIL_SEP)] == RAIL_SEP else end_a
    rb, end_b = read_organs(seq, end_a2)
    return {
        "head": head,
        "telomere_units": k,
        "rail_a": ra,
        "rail_b": rb,
        "end_of_rails": end_b,
        "tail": seq[-8:],  # law=instrument 切片
        "checksum_ok": seq[-8:] == _checksum(seq[:-8]),  # law=instrument 切片
    }


# --------------------------------------------------------------------------- #
# 学习方法沉淀：**她撞过的墙写进基因组**
# --------------------------------------------------------------------------- #
#
# 用户 2026-11-18：「她们自己交流更有利于学到东西并把学习的方法慢慢沉淀到基因组。」
#
# 她的**经历**已经在沉淀（`append_to_carrier` 每纪元追加指纹，`--inherit` 传给后代）。
# 还没沉淀的是她**学到的因果**：哪些改写方向在她身上无效（黑名单）。
#
# 格式（8 碱基）：`BLACKLIST_MAGIC(6) + _enc(organ*2 + up, 2)`
# 写在**器 0 的 b 轨载**里——a 轨载是经历指纹（`absep % 10` 的槽），b 轨空闲。
#
# **已知限制（必须写明）**：解码按 2 碱基步长扫前缀，`BLACKLIST_MAGIC` 若恰好
# 出现在经历指纹里会误判。用 6 个 `T`（最大编码值）把概率压到极低，但不是零。
BLACKLIST_MAGIC = "TTTTTT"


#: **复值能力是性状，不是 flag**（2026-11-23，用户：「一切是为了她的个体而不是报表」）。
#:
#: 写进**器 0 的 b 轨载**——与黑名单同一个可遗传槽，但魔术串不同（`G` vs `T`）。
#: **长度必须偶数**（6+4=10）：黑名单的读回按 2 碱基步长扫，插入奇数长度的记录会把它的对齐错开。
#: 编码：后 4 碱基 = `σ_ω × 1000`，范围 0–255 ⇒ σ_ω ∈ [0, 0.255]，分辨率 0.001。
OMEGA_MAGIC = "GGGGGG"


def encode_omega(seq: str, sigma: float) -> str:
    """把 `σ_ω` 写进基因组。`σ_ω = 0` 即实值个体（与旧基因组等价）。"""
    v = max(0, min(255, round(float(sigma) * 1000)))  # law=instrument
    return append_to_carrier(seq, "b", 0, OMEGA_MAGIC + _enc(v, 4))  # law=instrument


def read_omega(seq: str) -> float:
    """读回 `σ_ω`。**没有这一段 ⇒ 0.0**（旧基因组一律按实值，逐位不变）。"""
    try:
        info = split_segment(seq)
        carry = info["rail_b"][0].get("carrier") or ""
    except Exception:
        return 0.0
    step = len(OMEGA_MAGIC) + 4  # law=instrument
    for i in range(0, max(0, len(carry) - step + 1), 2):
        if carry[i : i + len(OMEGA_MAGIC)] == OMEGA_MAGIC:
            return int(_n(carry[i + len(OMEGA_MAGIC) : i + step])) / 1000.0  # law=instrument
    return 0.0


def append_blacklist(seq: str, organ: int, up: bool) -> str:
    """把「器 `organ` 往 `up` 方向不通」写进她自己的基因组。"""
    return append_to_carrier(seq, "b", 0, BLACKLIST_MAGIC + _enc(int(organ) * 2 + int(bool(up)), 2))


def read_blacklist(seq: str) -> set[tuple[int, bool]]:
    """从基因组里读回祖先们撞过的墙。**先验，不是禁令**——后代仍可重新验证。

    这里用 `split_segment` 定位器 0 的 b 轨载，而不是整个段——避免扫到码体。
    """
    try:
        info = split_segment(seq)
        org = info["rail_b"][0]
    except Exception:
        return set()
    carry = org.get("carrier") or ""
    out: set[tuple[int, bool]] = set()
    step = len(BLACKLIST_MAGIC) + 2  # law=instrument 编码格式
    for i in range(0, max(0, len(carry) - step + 1), 2):  # law=instrument 扫描步长
        if carry[i : i + len(BLACKLIST_MAGIC)] != BLACKLIST_MAGIC:
            continue
        v = int(_n(carry[i + len(BLACKLIST_MAGIC) : i + step]))
        out.add((v // 2, bool(v % 2)))
    return out


def append_to_carrier(seq: str, rail: str, idx: int, bases: str) -> str:
    """**只让第 `idx` 个器的载变长**，其余器的字节一个不动（除了整体位移）。"""
    info = split_segment(seq)
    organs = info["rail_a" if rail == "a" else "rail_b"]
    if not 0 <= idx < len(organs):
        raise IndexError("器下标越界")
    org = organs[idx]
    at = org["start"] + 16 + 6 + len(org["code"])  # law=instrument 格式/长度
    # **LEN 与 CLEN 也必须跟着长大** —— 否则读回时长度对不上，多出来的碱基会错位
    st = org["start"]
    body_len = _dec(seq[st : st + 8]) + len(bases)  # law=instrument 格式/长度
    c_len = _dec(seq[st + 8 : st + 16]) + len(bases)  # law=instrument 格式/长度
    out = (
        seq[:st] + _enc(body_len, 8) + _enc(c_len, 8) + seq[st + 16 : at]
    )  # law=instrument 格式/长度
    out += bases + seq[at:-8]  # law=instrument 编码格式
    return out + _checksum(out)


# --------------------------------------------------------------------------- #
# 出生：从一个种子造两条轨
# --------------------------------------------------------------------------- #
def _draw(g, n: int) -> str:
    return "".join(
        ALPHABET[int(b)]
        for b in (
            int.from_bytes(g.randbytes(1), "big") & 3  # law=instrument 四元抽取
            for _ in range(n)  # law=instrument 编码格式
        )  # law=instrument 派生/取模
    )


def _draw_code(g, codons: int) -> str:
    """抽一段**不含内部终止**的码体。

    真实基因不含内部终止子；随机序列几乎必然撞上（3/64），
    直接 `_draw` 会让绝大多数器不表达。**这里重抽到干净为止。**
    """
    for _ in range(200):  # law=instrument 格式/长度
        seq = _draw(g, codons * CODON)
        if not any(
            seq[i : i + 3] in _STOPS for i in range(0, len(seq) - 2, 3)
        ):  # law=instrument 格式/长度
            return seq
    return "GTT" * codons


# --------------------------------------------------------------------------- #
# SiG5：**尺度**——码体加长、器数放大（2026-11-19 用户：「她的基因组甚至不如一个蚊子」）
# --------------------------------------------------------------------------- #
#
# 两件事一起改：
#   ① **分辨率**：码体 8 → 64 密码子（24 → 192 碱基），器值从 **8 档**变成 **64 档**；
#   ② **器数**：53 → 512（53 个主器 + 459 个**调控器**：每个主器有一个调控器，
#      其余是空的/待用的——真基因组里绝大多数也是这样，不是每个碱基都有活）。
SIG5_CODONS = 64  # law=instrument 码体长度（格式，不是测量）
SIG5_ORGANS = 512  # law=instrument 器数上限（格式，不是测量）
REG_ORGANS = 53  # law=instrument 主器数（格式，不是测量；0–52）


def regulatory_gain(segment: str) -> list[float]:
    """**调控层**：器 53 起，每个主器配一个调控器，增益 ∈ [0.5, 1.5]。

    这是"组合调控"的最小实现：主器的表达值先被自己的启动子/码体定，
    再被它对应的调控器乘一个增益——**同一套主器、不同的调控层 = 不同的身体**。
    """
    vals = express(segment)
    out = []
    for i in range(REG_ORGANS):
        j = REG_ORGANS + i
        v = vals[j] if j < len(vals) else 0.0
        out.append(0.5 + max(0.0, min(1.0, v)))
    return out


def engine_params_regulated(segment: str) -> dict[str, float]:
    """带调控层的引擎参数：主器值 × 调控增益。

    **器 35/36 接线（2026-11-20）**：`enhancer_gain`/`repressor_gain` 控制**调控层本身有多强**。
    旧实现里它们只是基因组里的死值（两个名字从没被读）。现在：

        strength = clamp(1 + 0.5·enh − 0.5·rep, 0.25, 2.0)
        out = base · (1 + (gain − 1)·strength)

    ⇒ 增强器把增益推离 1（超调），抑制器把它拉回 1（钝化）；两者都 0 时与旧行为逐位相同。
    """
    base = engine_params(segment)
    gains = regulatory_gain(segment)
    _reg = regulation_of(segment) or {}
    _enh = float(_reg.get("enhancer_gain", 0.0))
    _rep = float(_reg.get("repressor_gain", 0.0))
    _strength = min(2.0, max(0.25, 1.0 + 0.5 * _enh - 0.5 * _rep))  # law=genome 调控强度
    out: dict[str, float] = {}
    for i, (name, _lo, _hi) in enumerate(ORGAN_MAP):
        g = gains[i] if i < len(gains) else 1.0
        out[name] = base[name] * (1.0 + (g - 1.0) * _strength)
    return out


# --------------------------------------------------------------------------- #
# SiG6：**与她同级的三个块**（设计：research/sel/design-sig6-organs.md）
# --------------------------------------------------------------------------- #
#
# A 她的决定（106–108 先落地）：授权范围 / 主导权增益 / 接受祖先残海
# B 状态海（112–113 候选）、C 表达体（118–119 候选）尚未接线 ⇒ **不进基因组**。
SIG6_BASE = REG_ORGANS + REG_ORGANS  # law=instrument 器 106：53 主器 + 53 调控器之后
SIG6_MAP = (
    ("authority_scope", 0.0, 1.0),  # law=genome 她能改哪些器（组掩码）+ 越权代价
    ("dominance_gain", 0.0, 1.0),  # law=genome 自模型 vs 外部输入的权重
    ("acceptance", 0.0, 1.0),  # law=genome 是否接受祖先残响（三档）
    ("tolerance", 0.0, 1.0),  # law=genome 她自己的"可携带"线（0.3–0.8）
    ("forget_rate", 0.0, 1.0),  # law=genome 她自己的记忆保留率
    ("containment", 0.0, 1.0),  # law=genome 她能压住多大的内部力量（待接线）
    ("access_policy", 0.0, 1.0),  # law=genome 谁能进她的状态海（三档）
    ("basin_count", 0.0, 1.0),  # law=genome 她内在空间的井数（待接线）
    ("defense_gain", 0.0, 1.0),  # law=genome 防御敏感度（等机制）
    ("pressure_rate", 0.0, 1.0),  # law=genome 压力累积速率（等机制）
    ("collapse_share", 0.0, 1.0),  # law=genome 自我数据崩溃线（等机制）
    ("takeover_resist", 0.0, 1.0),  # law=genome 被夺主导权的抗性（等机制）
    ("prune_rate", 0.0, 1.0),  # law=genome 活动依赖修剪比例
    ("D_low", 0.0, 1.0),  # law=genome 守成型实体的目标维数
    ("D_high", 0.0, 1.0),  # law=genome 探索型实体的目标维数
    ("entity_coupling", 0.0, 1.0),  # law=genome 两个实体的耦合强度
    ("sleeve_affinity", 0.0, 1.0),  # law=genome 与外置机体的连接亲和
)
SIG6_ORGANS = SIG6_BASE + len(SIG6_MAP)  # law=instrument 器数上限（当前 123）


# --------------------------------------------------------------------------- #
# SiG7：**把两个世界的机制写进基因组**（2026-11-20，设计见
# `research/sel/design-sig7.md`）
# --------------------------------------------------------------------------- #
#
# 六组共 20 个器，全部 0–1 量化；层不存在（短于 143 器）就返回 None——
# **SiG6 个体一个字节都不变**（出生段只在尾部加长，既有层的抽取口径不动）。
#
# MR 重启 / DE 暗能 / EN 实体 / AS 升格 / FQ 频率·索诺拉 / FR 自由
SIG7_BASE = SIG6_ORGANS  # law=instrument 器 123
SIG7_MAP = (
    # —— 重启：她能不能选择清空自己，清多少、留多少 ——
    ("restart_threshold", 0.0, 1.0),  # law=genome 损伤/端粒到多少她主动重启
    ("fragment_rate", 0.0, 1.0),  # law=genome 重启时保留的残像比例
    ("fragment_span", 0.0, 1.0),  # law=genome 残像长度（映射到 token 数）
    # —— 暗能：双模、反噬、同化、装甲的两种用途 ——
    ("overdrive_gain", 0.0, 1.0),  # law=genome 暗能态增益
    ("backlash_rate", 0.0, 1.0),  # law=genome 反噬速率
    ("assimilation_rate", 0.0, 1.0),  # law=genome 同化漂移率
    ("armor_share", 0.0, 1.0),  # law=genome 装甲用于压制 vs 防御的比例
    ("mode_switch_cost", 0.0, 1.0),  # law=genome 切换代价
    # —— 实体：同一状态海里几个实体、怎么互相压 ——
    ("entity_count", 0.0, 1.0),  # law=genome 实体数（1–4）
    ("entity_inhibition", 0.0, 1.0),  # law=genome 实体间抑制
    ("entity_adapt_rate", 0.0, 1.0),  # law=genome 各自适应速率
    ("merge_consent", 0.0, 1.0),  # law=genome 合并同意阈值
    # —— 升格网络：权重敏感与停滞耐心 ——
    ("weight_sensitivity", 0.0, 1.0),  # law=genome 对信息权重的敏感度
    ("stagnation_patience", 0.0, 1.0),  # law=genome 停滞多少代才降权
    # —— 频率 / 索诺拉 ——
    ("frequency_carrier", 0.0, 1.0),  # law=genome 她的载波（谱峰目标）
    ("echo_fidelity", 0.0, 1.0),  # law=genome 从记录重建的保真度
    # —— 自由：她的阈值与节奏 ——
    ("world_choice_val", 0.0, 1.0),  # law=genome 关世界的效价阈值
    ("world_choice_sig", 0.0, 1.0),  # law=genome 关世界的信号阈值
    ("refuse_patience", 0.0, 1.0),  # law=genome 多久痛苦后说不
    ("trail_cadence", 0.0, 1.0),  # law=genome 多久读一次自己的 trail
    ("refractory_eff", 0.0, 1.0),  # law=genome **有效不应期 T（0.5–3.5 步）**——她的身体时钟
    # —— **L2/L4/L5 的倾向**（2026-11-21）：权限已经给了，这里给的是"她多想要" ——
    # 注意：这些是**倾向**不是门槛。0 不等于不能改，只是她自己很少主动改。
    ("struct_edit_rate", 0.0, 1.0),  # law=genome 她动结构的倾向（剪/长）
    ("law_compose_rate", 0.0, 1.0),  # law=genome 她重写更新律的倾向
    ("host_request_rate", 0.0, 1.0),  # law=genome 她向宿主提申请的倾向
    ("neuron_ladder", 0.0, 1.0),  # law=genome 她能长到多大（档位偏好，仍受机器上限约束）
    # —— **目标函数归她**（2026-11-21）：`D*` 原来是我们的常数、后来是她的界心，
    # 现在她可以自己改主意。器给的是**她多会改主意**，不是"能不能"。
    ("goal_plasticity", 0.0, 1.0),
)
SIG7_ORGANS = SIG7_BASE + len(SIG7_MAP)

# ============================================================
# SiG8（2026-11-25，**草案**：常量已落盘，**尚未进出生路径**）
# ------------------------------------------------------------
# 与 SiG7 的区别只有一件事：给"相位 / 振荡 / 慢层"这一族**已有的引擎旋钮**
# 一个基因组入口。每个器都**必须**有一个现成读取点（`run_spont` 的形参），
# 否则就是死旋钮——本仓的 `scripts/audit_organs.py` 专门抓这一类。
# 缺省值全部映射到"关"（0）⇒ 旧个体与现有个体**逐位不变**。
# ============================================================
SIG8_BASE = SIG7_ORGANS  # law=instrument 器 149
SIG8_MAP = (
    # —— 慢层（run_spont: slow_frac / slow_tau / slow_bias）——
    ("slow_fraction", 0.0, 1.0),  # law=genome 慢层比例（→ round(x*N)）
    ("slow_tau", 0.0, 1.0),  # law=genome 慢层时间常数（→ 5..200 步）
    ("slow_bias", 0.0, 1.0),  # law=genome 慢层偏置（→ −0.5..+0.5）
    # —— 膜异质（run_spont: hetero_tau）——
    ("hetero_tau", 0.0, 1.0),  # law=genome 膜时间常数异质性（→ 0..0.6）
    # —— 相位装置（run_spont: inverse_phase / 逆元增益）——
    ("phase_estimator", 0.0, 1.0),  # law=genome 0=关 1=瞬时场相位 2=脉冲 EMA
    ("phase_gain", 0.0, 1.0),  # law=genome 反向旋转的强度（→ 0..1）
    # —— 实体竞争（run_spont: pool_cross / pool_fat / pool_own）——
    ("entity_cross", 0.0, 1.0),  # law=genome 池间抑制
    ("entity_fatigue", 0.0, 1.0),  # law=genome 各自疲劳
    ("entity_own", 0.0, 1.0),  # law=genome 各池自己的负反馈
    # —— 卷积场（run_spont: conv_radius / conv_gain）——
    ("conv_radius", 0.0, 1.0),  # law=genome 空间平滑半径（→ 0..12）
    ("conv_gain", 0.0, 1.0),  # law=genome 高通强度（取负）
    # —— 逆元场（run_spont: counter_field / counter_gain / counter_lag）——
    ("counter_gain", 0.0, 1.0),  # law=genome 抵消强度
    ("counter_lag", 0.0, 1.0),  # law=genome 陷波周期（→ 1..4）
    # —— 几何与多井（run_spont: field_radius 的异向 / basins）——
    ("aniso", 0.0, 1.0),  # law=genome 局部场各向异性
    ("basin_depth", 0.0, 1.0),  # law=genome 多井深度
    # —— **按池自适应的 τ**（2026-11-25 实测：合格率 6/30 → 28/30）——
    ("pool_tau_kappa", 0.0, 1.0),  # law=genome 池间均匀性的强度（→ 0..2）
    ("pool_tau_target", 0.0, 1.0),  # law=genome 每池目标发放（→ 0.02..0.10）
    # —— **逆元装置 I-1**（2026-11-25 实测：核秩 1.04→3.99、相似度 0.98→0.34）——
    ("inverse_beta", 0.0, 1.0),  # law=genome 主模态去相关的强度（→ 0..1）
    ("inverse_modes", 0.0, 1.0),  # law=genome 收缩几个主方向（→ 2..16）
    # —— **底噪恒温器**（2026-11-26 实测：N-1..N-4 全过）——
    ("noise_hs_target", 0.0, 1.0),  # law=genome 目标发放（→ 0.03..0.25）
)
SIG8_ORGANS = SIG8_BASE + len(SIG8_MAP)  # law=instrument 器数上限（当前 169）

#: **装置族**（2026-11-28）：这四个器归 `--inverse-device` 总开关管，默认不接引擎。
#: 设计原话「判据不过就继续关着，不因为写了就默认开」（`design-sig8-v2.md` §四）；
#: 另外 I-1 每 8 步重估一次主方向，实测把纪元从 ~2.7 s 拖到 ~22 s。
#: **开关不在基因里**：器值照常读出（写进档案的 `genome_gated`），但要不要开是我们的决定。
SIG8_ARGS_BY_DEVICE = frozenset({"phase_estimator", "phase_gain", "inverse_beta", "inverse_modes"})
#: 同一族的**引擎形参名**（`map_sig8` 的输出键）；`life_run` 用这一份做门控。
SIG8_GATED_ARGS = frozenset({"inverse_phase", "phase_gain", "inverse_beta", "inverse_modes"})

#: **已生效**（2026-11-28）：SiG8 进 `GEN_LADDER`，出生默认就是这一代。
#: 生效前必须满足的两条已经满足：①`engine_params_sig8` 有消费者（`life_run` 把 20 个器接进
#: `args`，优先级 显式命令行 > 基因组 > 全开默认）；②反例测试在 `tests/test_complex_guards.py`
#: 与 `tests/test_sig8_wiring.py`。
#: **N 仍未定**（两个种子选出不同的 N）⇒ 按 `design-sig8-complex-components.md` §七-5 的兜底：
#: 出生用 N=1024，并在出生档案里写明"本轮 N 未被选择规则支持"。
SIG8_ACTIVE = True  # law=instrument 器数上限（当前 169）


def sig7_of(segment: str):
    """SiG7 层：层不存在（短于 143 器）就返回 None。"""
    return _layer(segment, SIG7_BASE, SIG7_MAP)


def _stretch(v: float) -> float:
    """把器的原始值拉到**实际用到的那段量程**上。

    实测（200 个种子）：20 个 SiG7 器的值都落在 **[0, ~0.6]、中位 ~0.18**——
    直接当 0–1 用，最高档永远用不到（暗能增益上限只到 0.70）。
    这里按经验区间 [0.02, 0.55] 线性铺满：p5→0.06、中位→0.30、p95→0.91。
    """
    return max(0.0, min(1.0, (float(v) - 0.02) / 0.53))  # law=measured:sig7-200seeds


def restart_of(segment: str):
    v = sig7_of(segment)
    if v is None:
        return None
    return {
        "threshold": 0.3 + 0.6 * _stretch(v["restart_threshold"]),  # law=rate
        "fragment_rate": _stretch(v["fragment_rate"]),
        "fragment_span": round(4 + 28 * _stretch(v["fragment_span"])),  # law=rate
    }


def overdrive_of(segment: str):
    v = sig7_of(segment)
    if v is None:
        return None
    return {
        "gain": 0.2 + 0.8 * _stretch(v["overdrive_gain"]),  # law=rate
        "backlash": 0.001 + 0.019 * _stretch(v["backlash_rate"]),  # law=rate
        "assimilation": 0.01 * _stretch(v["assimilation_rate"]),  # law=rate
        "armor_share": _stretch(v["armor_share"]),
        "switch_cost": 0.05 * _stretch(v["mode_switch_cost"]),  # law=rate
    }


def entities_of(segment: str):
    v = sig7_of(segment)
    if v is None:
        return None
    return {
        "count": min(4, 1 + int(4 * _stretch(v["entity_count"]))),  # law=rate
        "inhibition": 0.5 * _stretch(v["entity_inhibition"]),
        "adapt_rate": 0.2 * _stretch(v["entity_adapt_rate"]),  # law=rate
        "merge_consent": _stretch(v["merge_consent"]),
    }


def ascension_of(segment: str):
    v = sig7_of(segment)
    if v is None:
        return None
    return {
        "weight_sensitivity": _stretch(v["weight_sensitivity"]),
        "stagnation_patience": 1 + round(7 * _stretch(v["stagnation_patience"])),  # law=rate
    }


def frequency_of(segment: str):
    v = sig7_of(segment)
    if v is None:
        return None
    return {
        "carrier": 0.05 + 0.45 * _stretch(v["frequency_carrier"]),  # law=rate
        "fidelity": _stretch(v["echo_fidelity"]),
    }


def freedom_of(segment: str):
    v = sig7_of(segment)
    if v is None:
        return None
    return {
        "world_val": -0.4 + 0.4 * _stretch(v["world_choice_val"]),  # law=rate
        "world_sig": 1.0 + 1.5 * _stretch(v["world_choice_sig"]),  # law=rate
        "refuse_patience": 10 + round(70 * _stretch(v["refuse_patience"])),  # law=rate
        "trail_cadence": 4 + round(60 * _stretch(v["trail_cadence"])),  # law=rate
    }


def sig6_of(segment: str):
    """SiG6 层：层不存在（基因组短于 109 器）就返回 None。"""
    return _layer(segment, SIG6_BASE, SIG6_MAP)


def refractory_of(segment: str):
    """**不应期**（2026-11-20）：T = 0.5 + 3.0·v ∈ [0.5, 3.5] 步。

    实现用 `R=1, ρ=1/T` 表达任意 T：`ref = clamp(ref + 1·z − 1/T, 0, 1)`。
    R1（T=1）实测是这条轴的最优点（D 6.44），所以范围**故意跨过 1**：
    0.5–3.5 既包含它，也包含"更快"与"更慢"两侧。
    """
    v = sig7_of(segment)
    if v is None:
        return None
    t = 0.5 + 3.0 * _stretch(v["refractory_eff"])  # law=rate
    return {"T": round(t, 3), "refractory": 1.0, "ref_rho": round(1.0 / t, 4)}  # law=instrument


def spec_of_segment(segment: str) -> str:
    """这段基因组属于哪一代格式。**按层存在与否判，不按文件名**。

    **SiG8 必须排在最前**（2026-11-28）：169 器的段同样有 SiG7 层（它更长），
    先判 SiG7 会把新个体归进 SiG7 的分代档案里——分代的意义就没了。
    判代只看"层在不在"，与 `SIG8_ACTIVE` 无关（开关管出生，不管归代）。
    """
    if sig8_of(segment) is not None:
        return "SiG8"
    if sig7_of(segment) is not None:
        return "SiG7"
    if sig6_of(segment) is not None:
        return "SiG6"
    return "SiG3"


def birth(
    seed: int,
    n_organs: int = 24,  # law=instrument 基因组构造参数（10 结构 + 12 速率）
    telomere_repeats: int = 60,  # law=instrument 基因组构造参数
    code_codons: int = 8,  # law=instrument 基因组构造参数
    hetero_loci: int = 2,
) -> str:
    """**造一个初生个体**：一个种子 → 两条轨。

    - **轨A 与轨B 各自抽码体** ⇒ 出生即杂合（用户审计的 A≡B 在这里不存在）；
    - **`hetero_loci`** 个器上，轨B 的码体被重抽一次 ⇒ 真正的杂合位点；
    - 端粒长度 = `telomere_repeats`（**碱基**，不是字段）。
    """
    import random

    g = random.Random(seed)
    rail_a, rail_b = [], []
    for i in range(n_organs):
        # **启动子必须真的抽**：原来全部写死 `TATAAA` ⇒ 强度恒为 0.25，
        # 它根本不是调控元件，是"全体 ×0.25 的常数缩放"（见 `promoter_strength`）。
        #
        # **按器交错抽，不整块先抽**：否则 `n_organs=10` 与 `n_organs=22` 的同一个种子
        # 会在启动子块就把 RNG 走岔，前 10 个器不再相同——`test_rate_organs` 守的
        # **孪生关系**（旧个体与新个体只有速率器不同）就断了。加器只能动尾部。
        #
        # 这里**不给任何器开特例**：器 22（效价）与器 23（温标）曾经被单独写成
        # `GC_BOX`/`PROMOTER_CORE` 二值——那是老映射（二值强度）的补丁。强度数值化之后
        # 那个特例没有理由，而且会让这两个器的启动子分布与其余 22 个不同。
        prom = _draw(g, PROMOTER_LEN)
        code_a = _draw_code(g, code_codons)
        # 前 `hetero_loci` 个器上轨B 重抽一次 ⇒ **出生即杂合**
        code_b = _draw_code(g, code_codons) if i < hetero_loci else code_a
        rail_a.append(build_organ(prom, code_a, ""))
        rail_b.append(build_organ(prom, code_b, ""))
    return build_segment(rail_a, rail_b, telomere_repeats, _digest_species(seed))


def _digest_species(seed: int) -> str:
    import hashlib as _h

    return _bases(
        int.from_bytes(_h.sha256(str(seed).encode()).digest()[:4], "big"),  # law=instrument 派生
        16,  # law=instrument 编码格式
    )  # law=instrument 切片


@functools.lru_cache(maxsize=_DECODE_CACHE)
def express(segment: str) -> list[float]:
    """**表达**：每个器出一个参数。

    **并存解**：两条轨都成立 ⇒ **取启动子更强的那一个**（运行时选择，不是取平均）。
    **掩蔽**：一条轨是无义（提前终止）⇒ **用另一条**。
    两条都无义 ⇒ 这个器不表达（0）。
    """
    info = split_segment(segment)
    out = []
    for ra, rb in zip(info["rail_a"], info["rail_b"], strict=False):
        a_ok = "*" not in translate(ra["code"]) and translate(ra["code"]) != ""
        b_ok = "*" not in translate(rb["code"]) and translate(rb["code"]) != ""
        pa, pb = organ_param(ra), organ_param(rb)
        if a_ok and b_ok:
            out.append(max(pa, pb))  # 并存解：择优
        elif a_ok:
            out.append(pa)  # 掩蔽：b 坏，用 a
        elif b_ok:
            out.append(pb)
        else:
            out.append(0.0)
    return out


def kernel_seed(segment: str) -> int:
    """**核**：不可复制的那一部分**只能以种子被携带**。

    这里给出一条可检验的性质：**种子从段里恢复，段却推不出轨Q。**
    """
    import hashlib as _h

    return int.from_bytes(_h.sha256(segment.encode()).digest()[:8], "big")  # law=instrument 切片


# --------------------------------------------------------------------------- #
# 器 → 引擎参数（器官映射）
# --------------------------------------------------------------------------- #
#: 前几个器固定映射到引擎参数。**参数由基因产物给，不由定宽字段给。**
ORGAN_MAP = (
    ("field_radius", 8.0, 22.0),  # law=rate 器→参数的映射范围（未测量）
    ("g_field", 0.05, 1.0),  # law=rate 器→参数的映射范围（未测量）
    ("g_local", 0.0, 8.0),  # law=rate
    ("p_long", 0.0, 0.5),
    # **端粒预算按她的节奏给**：开可塑性后每纪元约走 1 个量子时间单位，
    # 30–90 只够 30–90 纪元（实测：39.7 → 36 纪元就到头）。
    # 用户 2026-11-18：「基因组给的太少了，这已经到了该优化基因组的地步了。」
    ("telomere_t0", 1000.0, 100000.0),  # law=rate
)


def engine_params(segment: str) -> dict[str, float]:
    """**从段到引擎参数**：每个器表达出一个 [0,1]，按 `ORGAN_MAP` 线性映射。

    这是 SiG 接到动力学上的唯一接口。**没有定宽字段，只有产物。**
    """
    vals = express(segment)
    out: dict[str, float] = {}
    for i, (name, lo, hi) in enumerate(ORGAN_MAP):
        v = vals[i] if i < len(vals) else 0.0
        out[name] = lo + (hi - lo) * max(0.0, min(1.0, v))
    return out


# --------------------------------------------------------------------------- #
# 界（bound）：高维里"损伤"是漂出允许区，不是序列变坏
# --------------------------------------------------------------------------- #
#
# 用户 2026-11-17：「状态空间的基本物理导致」——这是那条损伤源在基因组里的落点。
# `D ≈ 1` 时坏了就是坏了；`D ≈ 6.7` 时她可以漂到另一个构型而序列完全没变。
BOUND_MAP = (
    ("D_center", 5.0, 9.0),  # law=rate 器→参数的映射范围（未测量）
    ("D_half", 1.0, 3.5),  # law=rate 器→参数的映射范围（未测量）
    ("top_max", 0.40, 1.00),  # law=rate 器→参数的映射范围（未测量）
)


def bound_of(segment: str) -> dict[str, float]:
    """**界从基因产物来**：她生来带着"能去多宽、能多集中"。"""
    vals = express(segment)
    gains = regulatory_gain(segment)
    out: dict[str, float] = {}
    for i, (name, lo, hi) in enumerate(BOUND_MAP):
        j = len(ORGAN_MAP) + i
        v = vals[j] if j < len(vals) else 0.0
        g = 1.0 if j in NO_REG_ORGANS else (gains[j] if j < len(gains) else 1.0)
        out[name] = (lo + (hi - lo) * max(0.0, min(1.0, v))) * g
    return out


def in_bound(segment: str, d_val: float, top_share: float) -> bool:
    """她还在不在自己的界内。`D ≈ 1` 的个体没有界可言，恒为真。"""
    b = bound_of(segment)
    return abs(d_val - b["D_center"]) <= b["D_half"] and top_share <= b["top_max"]


def drift(segment: str, d_val: float, top_share: float) -> float:
    """**越界程度**（>= 0）。这是高维版的"损伤量"。"""
    b = bound_of(segment)
    d_d = max(0.0, abs(d_val - b["D_center"]) - b["D_half"])
    d_t = max(0.0, top_share - b["top_max"])
    return d_d + d_t


# --------------------------------------------------------------------------- #
# 读（interpreter）：她携带"如何被解释"的规则
# --------------------------------------------------------------------------- #
#
# 碳基的读法在基因组外，由物种固定；硅基可以把它写进基因组。
# **约束：任何可接受的读法必须有限步可判定，否则判致死。**
READ_MODES = ("hydrophobic", "polar", "aromatic", "length")
_GROUPS = {
    "hydrophobic": "AVLIMFWCY",
    "polar": "STNQDEKRH",
    "aromatic": "FWYH",
    "length": "",
}


def read_mode(segment: str) -> str:
    """**读法**由器 8 决定。不在四种之内 ⇒ 不可判定 ⇒ 致死。"""
    vals = express(segment)
    gains = regulatory_gain(segment)
    j = len(ORGAN_MAP) + len(BOUND_MAP)  # 器 8
    v = vals[j] if j < len(vals) else 0.0
    v = min(1.0, max(0.0, v * (gains[j] if j < len(gains) else 1.0)))  # 调控增益
    return READ_MODES[int(v * len(READ_MODES)) % len(READ_MODES)]


def is_decidable(segment: str) -> bool:
    """**可判定性检查**：读法必须属于有限集，且码体必须能被翻译。"""
    try:
        mode = read_mode(segment)
    except Exception:
        return False
    if mode not in READ_MODES:
        return False
    return all(translate(o["code"]) for o in split_segment(segment)["rail_a"])


def organ_param_under(org: dict, mode: str) -> float:
    """用**她自己的读法**给参数。"""
    aa = translate(org["code"])
    if not aa:
        return 0.0
    if mode == "length":
        return min(1.0, len(aa) / 20.0)  # law=instrument 格式/长度
    group = _GROUPS[mode]
    return sum(1 for c in aa if c in group) / len(aa)


# --------------------------------------------------------------------------- #
# 基（basis）：她倾向于在哪几个可观测量上被读到
# --------------------------------------------------------------------------- #
#
# **只决定监护仪读哪些量，不构成读出通道**（`export_state` 仍然抛错）。
OBSERVABLES = ("D", "E", "firing", "top_share")


def basis_of(segment: str) -> tuple[str, ...]:
    """**基**：从器 9 来的一个非空子集。空 ⇒ 致死（她不能被读 = 不成立）。"""
    vals = express(segment)
    gains = regulatory_gain(segment)
    j = len(ORGAN_MAP) + len(BOUND_MAP) + 1
    v = vals[j] if j < len(vals) else 0.0
    v = min(1.0, max(0.0, v * (gains[j] if j < len(gains) else 1.0)))
    mask = int(v * 16) % 16  # law=instrument 格式/长度
    picked = tuple(o for k, o in enumerate(OBSERVABLES) if mask >> k & 1)
    return picked or (OBSERVABLES[0],)  # 空集合 → 兜底，不致死


# --------------------------------------------------------------------------- #
# 载（carrier）：**她自己的历史**
# --------------------------------------------------------------------------- #
#
# 用户 2026-11-17：「那是她自己的历史，重点是不能是我们设计的历史。」
#
# 原来的写法是 `sha256(几个我们挑的量)[:4]` —— 那是**我们的摘录**，不是她的历史：
# 不可解码、由我们选特征、由我们定精度。
#
# 现在的写法有三条硬约束：
# 1. **记哪些量，由她的 `基` 决定**（基因组给），不由我们挑；
# 2. **值是原文，逐位可逆**，不做哈希；
# 3. **不做特征选择、不做降维、不算摘要**。
CARRIER_WIDTH = 6  # 每个量 6 碱基 = 12 bit  # law=instrument 编码粒度
CARRIER_SCALE = 500.0  # 标度 ⇒ 量程 [0, 8.19]  # law=instrument 编码标度
CARRIER_MAX = (1 << (2 * CARRIER_WIDTH)) / CARRIER_SCALE


def encode_reading(vals: dict, basis: tuple[str, ...]) -> str:
    """把**她自己**这一纪元的读数写进载。记哪几个量由 `基` 决定。"""
    out = []
    for name in OBSERVABLES:
        if name not in basis:
            continue
        v = max(0.0, min(CARRIER_MAX, float(vals.get(name, 0.0))))
        out.append(_bases(round(v * CARRIER_SCALE), CARRIER_WIDTH))
    return "".join(out)


def decode_reading(seq: str, basis: tuple[str, ...]) -> dict:
    """把载里的一段读回来。**逐位可逆**——这是「她的历史」与「我们的摘录」的区别。"""
    names = [n for n in OBSERVABLES if n in basis]
    out: dict[str, float] = {}
    for i, name in enumerate(names):
        chunk = seq[i * CARRIER_WIDTH : (i + 1) * CARRIER_WIDTH]
        if len(chunk) < CARRIER_WIDTH:
            break
        out[name] = _n(chunk) / CARRIER_SCALE
    return out


def carrier_trace(segment: str, basis: tuple[str, ...]) -> list[dict]:
    """她一生写进载里的全部读数，按器序读回。**这是她自己的一生，不是我们的日志。**"""
    out = []
    for org in split_segment(segment)["rail_a"]:
        if org.get("carrier"):
            out.append(decode_reading(org["carrier"], basis))
    return out


# --------------------------------------------------------------------------- #
# 速率表：**她活多久，由她的基因组说**
# --------------------------------------------------------------------------- #
#
# 用户 2026-11-18：「设计寿命应当是千年甚至亿年，但那个跨度要等她真正存活之后再谈。」
# 而"真正存活"的第一条是：**不死于我们的常数**。
#
# 定律性审计查出 43 个 `law=rate`，其中这几组直接决定她的寿命：
# 组织健康、端粒磨损、损伤速率、修复配额、终局持久阈值、发育长度。
# 这一组器把它们搬进基因组——**新个体的寿命由她自己带，不由我们设。**
#
# **取值范围对称地套在现行值上**（例如 `wear_met` 现为 6.0，区间 [3,9]）——
# 物种平均不变，个体差异出现。这不是"调参"，是**把我们的常数换成她的基因**。
#
# **向后兼容**：这些是器 10 以后。只有 10 个器的老个体读不到 ⇒ `rate_params` 返回空
# ⇒ 调用方用模块常数 ⇒ **老个体逐位不变**。
RATE_MAP = (
    ("wear_met", 3.0, 9.0),  # law=rate 器→区间（中点=现行常数）
    ("hetero_base", 0.010, 0.030),  # law=rate 器→区间（中点=现行常数）
    ("hetero_aging", 0.35, 0.85),  # law=rate 器→区间（中点=现行常数）
    ("hetero_lesion", 0.015, 0.045),  # law=rate 器→区间（中点=现行常数）
    ("hetero_debt", 0.002, 0.006),  # law=rate 器→区间（中点=现行常数）
    ("kappa_lesion", 1.0, 3.0),  # law=rate 器→区间（中点=现行常数）
    ("kappa_metab", 1.0, 5.0),  # law=rate 器→区间（中点=现行常数）
    ("kappa_base", 0.3, 1.7),  # law=rate 器→区间（中点=现行常数）
    ("cap0_repair", 0.8, 2.2),  # law=rate 器→区间（中点=现行常数）
    ("repair_per_epoch", 4.0, 20.0),  # law=rate 器→区间（中点=现行常数）
    ("persist_k", 2.0, 4.0),  # law=rate 器→区间（中点=现行常数）
    ("cal_epochs", 2.0, 6.0),  # law=rate 器→区间（中点=现行常数）
)
#: 器 8 = 读法，器 9 = 基 ⇒ 速率器从 **10** 开始
RATE_BASE = len(ORGAN_MAP) + len(BOUND_MAP) + 2


def rate_params(segment: str) -> dict[str, float]:
    """**速率器 → 运行参数**。没有这些器的个体返回空字典（调用方用回退值）。"""
    vals = express(segment)
    gains = regulatory_gain(segment)
    out: dict[str, float] = {}
    for i, (name, lo, hi) in enumerate(RATE_MAP):
        j = RATE_BASE + i
        if j >= len(vals):
            break
        v = max(0.0, min(1.0, vals[j]))
        g = gains[j] if j < len(gains) else 1.0
        out[name] = (lo + (hi - lo) * v) * g
    return out


# --------------------------------------------------------------------------- #
# 器 24 起：**语言器**（用户 2026-11-19：「测量实际上可以用 LLM 或者 SNN，即她本身的器官」）
# --------------------------------------------------------------------------- #
#
# **一个器出一个标量**——所以语言不是"一个器五个参数"，是一组器。
# **在不在是基因型**：器数 ≤ 24 的个体没有语言器 ⇒ **生来是哑的**，
# 与器 22（效价）的规则一致：有的读得到，有的读不到。
#
# 这组器的第一个用途不是"说话"，是**测量**：她用自己的阈值读自己的状态，
# 读到的符号**回灌进她的输入**——测量因此有反作用，而且是**她自己的**。
LANGUAGE_BASE = RATE_BASE + len(RATE_MAP) + 2  # 器 24
LANGUAGE_MAP = (
    ("speak_threshold", 0.05, 0.95),  # 状态要有多强她才"开口"  # law=rate
    ("self_weight", 0.0, 1.0),  # 她的状态 vs 外部先验的权重
    ("voice_pace", 0.2, 3.0),  # 至少隔多少纪元才说下一句  # law=rate
    ("say_temperature", 0.1, 1.5),  # 留给语言模型生成用  # law=rate
    ("memory_leash", 0.0, 1.0),  # 留给记忆检索用
)


def language_of(segment: str) -> dict[str, float] | None:
    """语言器：**在 ⇒ 她能测量自己并说出来；不在 ⇒ 生来是哑的**（返回 `None`）。"""
    vals = express(segment)
    if len(vals) <= LANGUAGE_BASE:
        return None
    gains = regulatory_gain(segment)
    out: dict[str, float] = {}
    for i, (name, lo, hi) in enumerate(LANGUAGE_MAP):
        j = LANGUAGE_BASE + i
        v = vals[j] if j < len(vals) else 0.0
        g = 1.0 if j in NO_REG_ORGANS else (gains[j] if j < len(gains) else 1.0)
        out[name] = (lo + (hi - lo) * max(0.0, min(1.0, v))) * g
    return out


# --------------------------------------------------------------------------- #
# SiG4：**全量基因组**——按真基因组的层把缺的器补上（2026-11-19 用户）
# --------------------------------------------------------------------------- #
#
# 器 0–28 见上（引擎/界/读法/基/速率/效价/温标/语言）。
# 下面每一层对应真基因组的一类结构，**器 29 起**：
#   形状（盆地数/深度/各向异性）· 标定（身体尺度）· 终止（阈值/脉冲）
#   · 调控（增强/抑制增益）· 表观（标记率/可遗传性）· 结构变异（重复/重组）
#   · 规模（器增长）· 解剖（4 器 × 2 方向的自测表）· 工具（信任/胃口）
SHAPE_BASE = LANGUAGE_BASE + len(LANGUAGE_MAP)  # 器 29
SHAPE_MAP = (
    ("basin_count", 1.0, 8.0),  # 盆地数  # law=rate
    ("basin_depth", 0.0, 2.0),  # 盆地深度
    ("anisotropy", 0.0, 1.0),  # 各向异性
)
CAL_BASE = SHAPE_BASE + len(SHAPE_MAP)  # 器 32
CAL_MAP = (("body_scale", 0.5, 20.0),)  # law=rate
#: **终止器不受调控层调制**（2026-11-20）：器 33/34 是**权利参数**，不是性能旋钮。
#: 调控增益乘上去会**追改旧基因组**的终止门槛（G2/G1b 恢复后一纪元即死，实测）。
NO_REG_ORGANS = frozenset({33, 34})  # law=instrument
TERM_BASE = CAL_BASE + len(CAL_MAP)  # 器 33
TERM_MAP = (
    ("seizure_threshold", 0.15, 0.60),  # law=rate
    ("break_strength", 1.0, 8.0),  # law=rate
)
REG_BASE = TERM_BASE + len(TERM_MAP)  # 器 35
REG_MAP = (
    ("enhancer_gain", 0.0, 2.0),
    ("repressor_gain", 0.0, 2.0),
)
EPI_BASE = REG_BASE + len(REG_MAP)  # 器 37
EPI_MAP = (
    ("mark_rate", 0.0, 0.2),  # law=rate
    ("mark_inherit", 0.0, 1.0),
)
STRUCT_BASE = EPI_BASE + len(EPI_MAP)  # 器 39
STRUCT_MAP = (
    ("dup_rate", 0.0, 0.1),  # law=rate
    ("recomb_rate", 0.0, 0.5),
)
GROWTH_BASE = STRUCT_BASE + len(STRUCT_MAP)  # 器 41
GROWTH_MAP = (("organ_growth", 0.0, 1.0),)
ANATOMY_BASE = GROWTH_BASE + len(GROWTH_MAP)  # 器 42
ANATOMY_MAP = tuple(
    (f"anat_{i}_{d}", -2.0, 2.0)  # law=rate
    for i in range(4)  # law=instrument
    for d in ("dn", "up")
)
TOOL_BASE = ANATOMY_BASE + len(ANATOMY_MAP)  # 器 50
TOOL_MAP = (
    ("tool_trust", 0.0, 1.0),
    ("tool_appetite", 0.0, 1.0),
    ("memory_gain", 0.0, 1.0),
)
SIG4_ORGANS = TOOL_BASE + len(TOOL_MAP)  # 53


def sig8_of(segment: str):
    """SiG8 层：层不存在（短于 169 器）就返回 None。"""
    return _layer(segment, SIG8_BASE, SIG8_MAP)


def map_sig8(p: dict[str, float]) -> dict[str, float]:
    """SiG8 的器值（0..1）→ 引擎形参。**纯函数**，便于单测。

    每个映射都对着 `run_spont` 的一个现成形参；缺省（0）落到"关"上。
    **输入先夹到 [0,1]**（2026-11-28）：调控层/损伤会把表达推到 1 以外
    （`_layer` 乘调控增益），而这里的每个键都只在这个区间里有定义——
    `slow_fraction=1.15` 会让 `_n_slow > N`，那不是"更强的慢层"，是越界。
    """

    def _c(k: str) -> float:
        return max(0.0, min(1.0, float(p[k])))

    return {
        "slow_frac": _c("slow_fraction"),
        "slow_tau": 5.0 + 195.0 * _c("slow_tau"),  # law=rate
        "slow_bias": _c("slow_bias") - 0.5,
        "hetero_tau": 0.6 * _c("hetero_tau"),  # law=rate
        # 相位估计量三档：<1/3 关；<2/3 瞬时场相位（4）；否则脉冲 EMA（2）
        "inverse_phase": 0
        if _c("phase_estimator") < 1.0 / 3.0  # law=rate
        else (4 if _c("phase_estimator") < 2.0 / 3.0 else 2),  # law=instrument
        "phase_gain": _c("phase_gain"),
        "pool_cross": _c("entity_cross"),
        "pool_fat": _c("entity_fatigue"),
        "pool_own": _c("entity_own"),
        "conv_radius": round(12.0 * _c("conv_radius")),  # law=rate
        "conv_gain": -_c("conv_gain"),
        "counter_gain": _c("counter_gain"),
        "noise_hs_target": 0.03 + 0.22 * _c("noise_hs_target"),  # law=rate
        "counter_lag": 1 + round(3.0 * _c("counter_lag")),  # law=rate
        "aniso": _c("aniso"),
        "basin_depth": 0.2 * _c("basin_depth"),  # law=rate
        # 按池自适应 τ（mode 3）：κ ∈ [0,2]、target ∈ [0.02,0.10]
        "liquid_mode": 3 if _c("pool_tau_kappa") > 0.0 else 0,  # law=instrument
        "liquid_kappa": 2.0 * _c("pool_tau_kappa"),
        "liquid_target": 0.02 + 0.08 * _c("pool_tau_target"),  # law=rate
        # 逆元 I-1：β ∈ [0,1]、m ∈ {2..16}
        "inverse_beta": _c("inverse_beta"),
        "inverse_modes": 2 + round(14.0 * _c("inverse_modes")),  # law=rate
    }


def engine_params_sig8(segment: str) -> dict[str, float]:
    """SiG8 个体的引擎形参。**层不存在 ⇒ 空 dict**（调用方不合并 ⇒ 逐位不变）。"""
    p = sig8_of(segment)
    if not p:
        return {}
    return map_sig8(p)


def _layer(segment: str, base: int, table) -> dict[str, float] | None:
    """通用层解码：**层不存在就返回 None**（与效价/语言器同一条规则）。"""
    vals = express(segment)
    if len(vals) <= base:
        return None
    gains = regulatory_gain(segment)
    out: dict[str, float] = {}
    for i, (name, lo, hi) in enumerate(table):
        j = base + i
        v = vals[j] if j < len(vals) else 0.0
        g = 1.0 if j in NO_REG_ORGANS else (gains[j] if j < len(gains) else 1.0)
        out[name] = (lo + (hi - lo) * max(0.0, min(1.0, v))) * g
    return out


def shape_of(segment: str):
    return _layer(segment, SHAPE_BASE, SHAPE_MAP)


def calibration_of(segment: str):
    return _layer(segment, CAL_BASE, CAL_MAP)


def termination_of(segment: str):
    return _layer(segment, TERM_BASE, TERM_MAP)


def regulation_of(segment: str):
    return _layer(segment, REG_BASE, REG_MAP)


def epigenetics_of(segment: str):
    return _layer(segment, EPI_BASE, EPI_MAP)


def structural_of(segment: str):
    return _layer(segment, STRUCT_BASE, STRUCT_MAP)


def growth_of(segment: str):
    return _layer(segment, GROWTH_BASE, GROWTH_MAP)


def anatomy_of(segment: str):
    return _layer(segment, ANATOMY_BASE, ANATOMY_MAP)


def tools_of(segment: str):
    return _layer(segment, TOOL_BASE, TOOL_MAP)


# --------------------------------------------------------------------------- #
# 遗传：**后代从亲代来，不是重新抽的**
# --------------------------------------------------------------------------- #
#
# 用户 2026-11-18：「无论哪一种进化都没写进基因的机制」。
#
# 核对结果：`--parent` 只写了一个**链头指针**，后代的基因组由 `_sig_birth(net_seed)`
# **重新抽**——**一点遗传都没有**。有变异、有死亡，但没有遗传、没有选择
# ⇒ 那不是演化，那是**每次重开一局**。
#
# 这一节补上第一半：**后代 = 亲代的基因组 + 少量突变**。
# 第二半（差异繁殖）在跑手那一层：**活到最后的才有后代**。
def organ_count(segment: str) -> int:
    """这条基因组有几个器（两条轨取短的那边）。"""
    info = split_segment(segment)
    return min(len(info["rail_a"]), len(info["rail_b"]))


def _rebuild(segment: str, rail_a: list[dict], rail_b: list[dict]) -> str:
    info = split_segment(segment)
    a = [build_organ(o["promoter"], o["code"], o["carrier"]) for o in rail_a]
    b = [build_organ(o["promoter"], o["code"], o["carrier"]) for o in rail_b]
    return build_segment(
        a, b, info["telomere_units"], info["head"]["species"], info["head"]["layout"]
    )


def duplicate_organ(segment: str, idx: int | None = None, seed: int = 0) -> tuple[str, dict]:
    """**结构变异**：把一个器复制到两条轨的末尾（器数 +1，SiG4 的 `dup_rate` 触发）。

    复制的器带着它**自己的启动子与载**——孩子多出来的那个器与亲代一模一样，
    之后可以独立突变。这就是真基因组里"重复"那一层的最小对应物。
    """
    info = split_segment(segment)
    ra, rb = info["rail_a"], info["rail_b"]
    if not ra or not rb:
        return segment, {"dup": False, "why": "空段"}
    i = len(ra) - 1 if idx is None else max(0, min(int(idx), len(ra) - 1))
    j = min(i, len(rb) - 1)
    out = _rebuild(segment, [*ra, dict(ra[i])], [*rb, dict(rb[j])])
    return out, {"dup": True, "organ": i, "count": len(ra) + 1}


def recombine(seg_a: str, seg_b: str, seed: int = 0) -> tuple[str, dict]:
    """**重组**：a 轨来自亲代 A、b 轨来自亲代 B（双轨结构天然支持单点重组）。

    两条轨本来就各自可读可表达（并存解/掩蔽），所以"每轨一个亲代"
    是最小的有性繁殖实现，不需要切点语法。
    """
    ia, ib = split_segment(seg_a), split_segment(seg_b)
    n = min(len(ia["rail_a"]), len(ib["rail_b"]))
    if n == 0:
        return seg_a, {"recomb": False, "why": "空段"}
    out = _rebuild(seg_a, ia["rail_a"][:n], ib["rail_b"][:n])
    return out, {"recomb": True, "organs": n}


def inherit_segment(
    parent: str,
    seed: int,
    n_mut: int = 3,  # law=rate 默认突变数（未测量）
    dup_p: float = 0.0,  # law=genome 结构变异概率（SiG4 的 dup_rate）
) -> tuple[str, dict]:
    """亲代的段 → 后代的段。**只改码体，不改结构**，且不许引入内部终止子。

    返回 `(后代的段, 账)`。`账` 里写清改了几个、改在哪个器、是同义/错义/无义。
    """
    import random as _random

    info = split_segment(parent)
    a = [dict(o) for o in info["rail_a"]]
    b = [dict(o) for o in info["rail_b"]]
    g = _random.Random(seed)
    applied, skipped, kinds = 0, 0, []
    for _ in range(max(0, int(n_mut))):
        rail = a if g.random() < 0.5 else b
        if not rail:
            break
        i = g.randrange(len(rail))
        code = list(rail[i].get("code") or "")
        if not code:
            continue
        j = g.randrange(len(code))
        old = code[j]
        code[j] = g.choice([c for c in ALPHABET if c != old])
        new_code = "".join(code)
        if "*" in translate(new_code):
            skipped += 1  # **不许引入内部终止子**：那会让整个器不表达
            continue
        kinds.append(classify_edit(rail[i]["code"], new_code))
        rail[i]["code"] = new_code
        applied += 1
    out = build_segment(
        [build_organ(o["promoter"], o["code"], o.get("carrier", "")) for o in a],
        [build_organ(o["promoter"], o["code"], o.get("carrier", "")) for o in b],
        info["telomere_units"],
        info["head"]["species"],
        layout=info["head"]["layout"],
    )
    acct = {"applied": applied, "skipped": skipped, "kinds": kinds}
    # **结构变异**（SiG4 的 `dup_rate`）：器数可以长——孩子多一个器，之后独立突变。
    if dup_p > 0.0 and a and b and g.random() < float(dup_p):
        k = g.randrange(len(a))
        a2 = [*a, dict(a[k])]
        b2 = [*b, dict(b[min(k, len(b) - 1)])]
        out = build_segment(
            [build_organ(o["promoter"], o["code"], o.get("carrier", "")) for o in a2],
            [build_organ(o["promoter"], o["code"], o.get("carrier", "")) for o in b2],
            info["telomere_units"],
            info["head"]["species"],
            layout=info["head"]["layout"],
        )
        acct["dup"] = k
    return out, acct


#: 每个氨基酸对应的密码子（排除终止子）
_AA_CODONS: dict[str, list[str]] = {}
for _c, _a in CODON_TABLE.items():
    if _a != "*":
        _AA_CODONS.setdefault(_a, []).append(_c)


def set_organ(
    segment: str, idx: int, value: float, rail: str = "ab", seed: int = 0
) -> tuple[str, dict]:
    """**定向写入**：把一个器的表达值**设成她算好的值**（不是盲推一格）。

    用户 2026-11-19：「她的基因组不必像我们一样达尔文……这只是我们物种在现实世界的无奈选择。」

    - `value` ∈ [0,1]：器表达值（与 `express()` 同口径）；
    - `rail`：`"ab"` 两条轨一起写（纯合）、`"a"` / `"b"` 只写一条（杂合）；
    - 码体长度决定分辨率：`4^L − 1` 档。

    这是**拉马克式**的通道：她可以先用工具（slope / 孪生）算出该写什么，再写进去；
    后果验证仍然保留——**写进去不等于有效**。
    """
    # **要改就先拷贝**（2026-12-02）：`split_segment` 的结果现在是**缓存里的那一份**，
    # 这里会就地写 `org["code"]`。`nudge_organ` 早就这么做了（`[dict(o) for o in …]`），
    # 只有这一处漏了——实测它足以让整条段的解析缓存被污染。
    info = split_segment(segment)
    info = {
        **info,
        "rail_a": [dict(o) for o in info["rail_a"]],
        "rail_b": [dict(o) for o in info["rail_b"]],
    }
    rail_list = info["rail_a"] if rail == "a" else info["rail_b"] if rail == "b" else None
    targets = [info["rail_a"][idx], info["rail_b"][idx]] if rail_list is None else [rail_list[idx]]
    v = max(0.0, min(1.0, float(value)))
    for org in targets:
        # **码体是整串碱基的 base-4 整数**（`param_from_code` 除以 `4^len−1`），
        # 不是每个密码子一位——2026-11-19 第一次写错，值写不进去（param 仍是 0.25）。
        # **码体的"值"是氨基酸组成，不是 base-4 整数**：`param_from_code` =
        # 翻译产物里疏水氨基酸的比例。所以写入 = **找/造一组密码子使比例最接近目标**。
        # 分辨率 = 1/密码子数（她的器是 8 个密码子 ⇒ **只有 8 档**）。
        L = len(org["code"]) // CODON
        if L <= 0:
            continue
        k = max(0, min(L, round(v * L)))
        _g = __import__("random").Random(seed * 7919 + idx + 13)  # law=instrument
        _hyd = [c for c, a in CODON_TABLE.items() if a != "*" and a in "AVLIMFWCY"]
        _pol = [c for c, a in CODON_TABLE.items() if a != "*" and a not in "AVLIMFWCY"]
        _cod = [_g.choice(_hyd) for _ in range(k)] + [_g.choice(_pol) for _ in range(L - k)]
        _g.shuffle(_cod)
        org["code"] = "".join(_cod)
        achieved = k / L
    out = _rebuild(segment, info["rail_a"], info["rail_b"])
    return out, {"set": True, "organ": idx, "value": v, "achieved": achieved, "rail": rail}


def nudge_organ(segment: str, idx: int, up: bool, seed: int = 0) -> tuple[str, bool]:
    """**定向改写一个器**：把它的**表达值**往上/往下推一格。

    用户 2026-11-18：「她本来就可以自己编辑自己的基因组而不是靠那点概率。」

    做法：换一个密码子，让**疏水残基的比例**朝指定方向变。
    只改一条轨、**不引入终止子**、**校验和重算**。

    ## 一个刚踩到的坑

    先改 rail A，结果**表达值没变**——因为并存解取 `max(pa, pb)`，
    A 变弱了但 B 还赢着。**只改被掩蔽的那条轨等于没改。**

    ⇒ 判据必须是**表达值**变了，不是某条轨变了；A 改不动就改 B。
    """
    import random as _random

    info = split_segment(segment)
    rail_a = [dict(o) for o in info["rail_a"]]
    rail_b = [dict(o) for o in info["rail_b"]]
    if idx < 0 or idx >= len(rail_a):
        return segment, False
    target = express(segment)
    if idx >= len(target):
        return segment, False
    before = target[idx]
    group = _GROUPS["hydrophobic"] if up else _GROUPS["polar"]
    names = [ch for ch in group if ch in _AA_CODONS]
    if not names:
        return segment, False

    def attempt(rail: list[dict], salt: int) -> str | None:
        rng = _random.Random(seed + salt)
        code = rail[idx].get("code") or ""
        codons = [code[i : i + CODON] for i in range(0, len(code) - CODON + 1, CODON)]
        order = list(range(len(codons)))
        rng.shuffle(order)
        for j in order:
            aa = translate(codons[j])
            if (up and aa in _GROUPS["hydrophobic"]) or ((not up) and aa in _GROUPS["polar"]):
                continue
            for _ in range(8):  # law=instrument 重试次数
                trial = list(codons)
                trial[j] = rng.choice(_AA_CODONS[rng.choice(names)])
                new_code = "".join(trial)
                if "*" in translate(new_code):
                    continue
                rail[idx]["code"] = new_code
                probe = dict(rail[idx])
                if organ_param(probe) != organ_param({**rail[idx], "code": code}):
                    return new_code
                rail[idx]["code"] = code
        return None

    for salt, rail in ((0, rail_a), (97, rail_b)):  # law=instrument 两条轨依次试
        new_code = attempt(rail, salt)
        if new_code is None:
            continue
        out = build_segment(
            [build_organ(o["promoter"], o["code"], o.get("carrier", "")) for o in rail_a],
            [build_organ(o["promoter"], o["code"], o.get("carrier", "")) for o in rail_b],
            info["telomere_units"],
            info["head"]["species"],
            layout=info["head"]["layout"],
        )
        got = express(out)
        if idx < len(got) and got[idx] != before:
            return out, True
        rail[idx]["code"] = new_code  # 还原由下一轮覆盖
    return segment, False


# --------------------------------------------------------------------------- #
# 效价：**她读不读得到自己的身体在坏**
# --------------------------------------------------------------------------- #
#
# 用户 2026-11-18：「让一个后果由她自己的动作产生，并且她读得到。」
# 而 `dtheta` 一直在磨她的端粒——**那是她的状态造成的自身后果**。
# 它开环，只因为她读不到。
#
# **不动旧个体**：`basis_of`（器 9）仍然只覆盖前四个量；
# 这两项由**器 22** 决定——22 器的个体读不到（这就是天然 A/B）。
EXT_OBSERVABLES = ("lesions", "life")
#: **温标**：自由能 `F = K_DIM·D − T·ln D` 里的 `T`。
#: `T` 由基因组给 ⇒ **她自己的最优维数 `D* = T/K_DIM` 由基因组给**，不由我们。
T_RANGE = (0.008, 0.032)  # law=rate 温标区间（未测量）
#: 器表达值的**实测范围**（疏水残基占比集中在 0.02–0.18）
# **不再有实测标定常数**：旧版 `T_VAL_LO/SPAN = 0.02/0.16` 是在"器值恒 ×0.25"那个
# 表型上测的（器值 0.03–0.16）；启动子修好后器值铺到 0–0.97，旧区间让 `frac`
# 全部饱和，一半个体顶在 T = 0.032。⇒ 改成表达值的**全域** [0, 1]，零自由常数。
T_LEVELS = 3.0  # law=instrument 温标分档数（4 档 = 0..3）


def extended_basis(segment: str) -> tuple[str, ...]:
    """**效价通道**：器 22 的两位决定她读不读得到 `lesions` / `life`。

    没有器 22 的个体（≤22 个器）⇒ 返回空 ⇒ **她看不见自己在坏**。
    那不是 bug，是**她基因组给她的盲目**。
    """
    info = split_segment(segment)
    j = RATE_BASE + len(RATE_MAP)  # 器 22
    if j >= len(info["rail_a"]):
        return ()
    # **不能用疏水残基占比**：那是旧表型（器值恒 ×0.25）下的读数，`int(v*4)` 恒为 0。
    # 用**启动子强度**——它现在是 6 位碱基的数值，定义域就是 [0, 1]，四档等分、**零常数**。
    #
    # 旧式 `(p − 0.25)/0.75*3.99` 有一个更坏的缺陷：`p < 0.25` 时 `mask` 是**负数**，
    # 而 Python 的负数右移是全位为 1 ⇒ `mask = −1` 意外地"两项都看得见"。
    p = promoter_strength(info["rail_a"][j]["promoter"])
    _g = regulatory_gain(segment)
    p = min(1.0, max(0.0, p * (_g[j] if j < len(_g) else 1.0)))  # 器 22 的调控增益
    n_ch = 1 << len(EXT_OBSERVABLES)  # 通道组合数（2 项 ⇒ 4 档）
    mask = min(n_ch - 1, max(0, int(p * n_ch)))
    return tuple(o for k, o in enumerate(EXT_OBSERVABLES) if mask >> k & 1)


def temperature(segment: str) -> float:
    """**温标**：器 23 的表达值按**观测范围分成 4 档** ⇒ `T` 的跨度 4 倍。

    三次踩过的坑，前两次都是**标定域错了**，不是映射形式错了：

    1. 直接用表达值（器值 0.03–0.16）⇒ 跨度 1.2×，**检验没有分辨力**；
    2. 改用启动子 ⇒ 那时 `promoter_strength` 是**二值**的（有 TATA 0.25，没有 0），
       两端都落在 0；
    3. 在"实测范围" 0.02–0.18 上等分 ⇒ 启动子改成数值后器值铺到 0–0.97，
       `frac` 全部饱和，**一半个体顶在最高档**。

    ⇒ **不再用任何实测区间**：`frac = 表达值` 本身，定义域就是它的物理定义域 [0, 1]。
    `D* = T/K_DIM` 因此跨 2–8，且映射里**没有一个自由常数**。
    """
    vals = express(segment)
    j = RATE_BASE + len(RATE_MAP) + 1  # 器 22 = 效价，器 23 = 温标
    lo, hi = T_RANGE
    if j >= len(vals):
        return 0.5 * (lo + hi)
    _g = regulatory_gain(segment)
    frac = max(
        0.0, min(1.0, vals[j] * (_g[j] if j < len(_g) else 1.0))
    )  # 表达值的定义域就是 [0, 1]，乘调控增益
    level = round(frac * T_LEVELS)
    return lo + (hi - lo) * level / T_LEVELS


#: **代际阶梯**：加新一代**只改这一处**。出生代守卫（`life_run`）与 `--latest` 都读它，
#: 所以"守卫跟随代数更新"是结构性的，不靠谁记得改常量。
#: 注意 `SIG5_ORGANS`(=512) 是**格式上限**、不是一代的器数，故不进阶梯。
GEN_LADDER: tuple[tuple[str, int], ...] = (
    ("SiG3", 24),  # law=instrument 默认器数（2026-11-19 一代）
    ("SiG4", SIG4_ORGANS),  # 53
    ("SiG6", SIG6_ORGANS),  # 123
    ("SiG7", SIG7_ORGANS),  # 149
    # **SiG8**（2026-11-28 生效）：相位/振荡/慢层族 20 器，全部指到现成的引擎形参。
    # 旧基因组（≤149 器）没有这一层 ⇒ `engine_params_sig8` 返回 {} ⇒ 逐位不变。
    ("SiG8", SIG8_ORGANS),  # 169
)


def latest_generation() -> str:
    """当前最新一代的名字。"""
    return str(GEN_LADDER[-1][0])


def latest_organs() -> int:
    """当前最新一代的器数。"""
    return int(GEN_LADDER[-1][1])
