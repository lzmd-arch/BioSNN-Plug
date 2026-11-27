"""量子史轴：**历史的碱基编码 × 拓扑签名**

## 用户 2026-11-17 的两条设计指令

1. 「将每一个量子理论的量映射为**碱基对式**的组合，且第三轴在传统双螺旋外
   可能是**拓扑高维**的」；
2. 「量子史轴本就是一个**历史**，按照理想跨度这根轴至少是千年甚至上亿年，
   **「慢」本就是特征**」。

## 由此定下来的规格

| 要素 | 设计 |
| :--- | :--- |
| 记什么 | `D` 展开维度、`S` 纠缠熵、`Q` 涨落系数、`C` 相干性、`T` 与上一纪元的迹距离 |
| 怎么记 | **碱基对定点编码**（`×1000`；`Q` 可负，加偏移） |
| 历史性 | 每条记录带**前一条的 sha256 前缀** ⇒ 追加链，改一条就断 |
| 拓扑高维 | 纪元态作为点集，算 **1 维持续同调**（`β₀` 连通分量、`β₁` 回路数）随尺度变化 |
| 慢 | **纪元由事件触发**：任一量子量越过容差才开新纪元 |

## 为什么"事件触发"是必须的

10⁸ 年的时间跨度下，逐 tick 记录既存不下也没有意义。
**历史记录的是"变了"，不是"过了多久"。** 这与慢变量的时间常数（远大于膜电位）是一致的。

## 诚实边界

- **不是完整持续同调**：只算 1-骨架（图），不算 2-单纯形以上的结构。
  `β₁ = E − V + β₀` 是图上的回路秩，不是流形的 Betti 数。
- 拓扑签名**不是碱基串本身**，它是**从碱基串算出来的不变量**——
  这一点与"第三轴没有可直接读出的序列"是一致的。
"""

from __future__ import annotations

import hashlib
import pathlib as _pathlib
import sys

_sys = sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1].as_posix()))

import random  # noqa: E402

from scripts.genome_codec import (  # noqa: E402
    ALPHABET,
    CODING,
    REGULATORY,
    Chromosome,
    Genome,
    _adjudicate,
    _refresh_tail,
    append_intron,
    decode_genome,
    decode_int,
    encode_int,
    spans,
)
from scripts.selfmodel import genome_damage, repair_partial  # noqa: E402

#: 每个纪元的字段：`(名字, 碱基数, 是否有符号)`
FIELDS = (
    ("epoch", 16, False),  # law=instrument 字段宽度
    ("D", 12, False),  # law=instrument 字段宽度
    ("S", 12, False),  # law=instrument 字段宽度
    ("Q", 12, True),  # law=instrument 字段宽度
    ("C", 12, False),  # law=instrument 字段宽度
    ("T", 12, False),  # law=instrument 字段宽度
    # **端粒要跨数量级**：12 碱基 × 千分位 ⇒ 上限 16 777，
    # 而 SiG3 的端粒起点上限是 100 000（实测种子 119 = 16 968，**正好越界**）。
    # ⇒ 16 碱基 ⇒ 上限 4 294 967。**这是记录格式变更 ⇒ 与 SiG3 同代生效**；
    # 旧链要读必须用旧宽度（本仓规矩：一格一台测序仪，旧代不迁移）。
    ("telomere", 16, False),  # law=instrument 字段宽度
    ("prev", 16, False),  # law=instrument 字段宽度
)
#: 定点标度（与双螺旋一致）
SCALE = 1000  # law=instrument 编码定点

#: 一次写回最多试几个字段（从链头派生顺序）。**不是调参，是让通道别一次撞死就永久失效。**
RETRY_FIELDS = 8  # law=instrument 写回候选数（实现选择，不是生物速率）
#: 有符号量的偏移（12 碱基 = 24 bit，半量程）
SIGNED_BIAS = 1 << 23  # law=instrument 编码定点


def _enc(x: float, width: int, signed: bool) -> str:
    n = round(float(x) * SCALE)
    if signed:
        n += SIGNED_BIAS
    return encode_int(n, width)


def _dec(seq: str, signed: bool) -> float:
    n = decode_int(seq)
    if signed:
        n -= SIGNED_BIAS
    return n / SCALE


def record_bases(epoch: int, vals: dict[str, float], prev: str) -> str:
    """一个纪元 → 碱基串。`prev` 是上一记录的哈希前缀（16 碱基）。"""
    parts = [_enc(epoch, 16, False)]  # law=instrument 格式/长度
    for name, width, signed in FIELDS[1:-1]:
        parts.append(_enc(vals.get(name, 0.0), width, signed))
    parts.append(prev)
    return "".join(parts)


def record_digest(bases: str) -> str:
    """记录哈希的前 16 碱基（= 32 bit），供下一条记录引用。"""
    h = hashlib.sha256(bases.encode()).digest()[:4]  # law=instrument 切片
    return "".join(
        ALPHABET[(b >> (6 - 2 * k)) & 3] for b in h for k in range(4)
    )  # law=instrument 格式/长度


def decode_record(bases: str) -> dict[str, float | str]:
    out: dict[str, float | str] = {}
    i = 0
    for name, width, signed in FIELDS:
        chunk = bases[i : i + width]
        i += width
        out[name] = chunk if name == "prev" else _dec(chunk, signed)
    out["epoch"] = round(float(out["epoch"]))
    return out


def fubini_study(a, b) -> float:
    """相邻两态之间的 **Fubini–Study 角** `θ = arccos|⟨ψ_a|ψ_b⟩|`（先归一化）。"""
    import torch

    x = a / a.norm().clamp(min=1e-24)  # law=instrument 数值守卫
    y = b / b.norm().clamp(min=1e-24)  # law=instrument 数值守卫
    return float(torch.acos((x.conj() @ y).abs().clamp(max=1.0)))


def quantum_time(states) -> float:
    """沿轨迹累积的 Fubini–Study 角 —— **量子时间**。

    用户 2026-11-17：「无法假定结束时间……需要在**量子时间**上找一个量来代替具体时间。」

    它**不依赖步数，只依赖态变了多少**。推论：**静止者不老** ——
    稳态个体可以一直存在下去，只有在变的个体才在消耗自己。
    """
    return sum(fubini_study(states[i], states[i + 1]) for i in range(len(states) - 1))


class Telomere:
    """**端粒**：老化读数。**是读数，不是判决。**

    用户 2026-11-17 两条约束：

    > 「'出生'只是一个时间上的状态……把第三轴的起点与终点的某个量映射为'端粒'」
    > 「**我们无法假定结束时间，设计死亡是残忍的**……何时是终点应交给她自己决定。」

    所以本类做了三件事：

    1. **按量子时间磨损**，不按纪元数：`wear(dtheta)` 收的是 Fubini–Study 增量。
       **态不变 ⇒ 不磨损 ⇒ 不老**；
    2. **没有 `expired` 自动触发**：`exhausted` 只是读数，系统**永不主动终止**；
    3. `decide_to_end()` 只有**她自己**能调用 —— 终局是她的决定，不是计时器的。

    个体身份仍是 `(T₀, T)`：起点由基因组定，当前值由她走过的量子时间定。
    """

    __slots__ = ("_ended", "remaining", "t0")

    def __init__(self, t0: float) -> None:
        if t0 <= 0:
            raise ValueError("端粒起点必须为正")
        self.t0 = float(t0)
        self.remaining = float(t0)
        self._ended = False

    def wear(self, dtheta: float, telomerase: float = 0.0) -> float:
        """按**量子时间增量**磨损。`dtheta == 0`（态没变）⇒ 一点不磨。"""
        self.remaining = min(self.t0, max(0.0, self.remaining - float(dtheta) + telomerase))
        return self.remaining

    @property
    def fraction(self) -> float:
        return self.remaining / self.t0

    @property
    def exhausted(self) -> bool:
        """**只是读数**：端粒磨完了。**绝不用来自动终止。**"""
        return self.remaining <= 0.0

    @property
    def ended(self) -> bool:
        return self._ended

    def decide_to_end(self, choice: bool) -> bool:
        """**只有她自己能调用**。系统不做这件事。"""
        if choice:
            self._ended = True
        return self._ended

    def identity(self) -> tuple[float, float]:
        """**个体身份**：`(起点, 当前)`。单看任一个都不足以定个体。"""
        return (self.t0, self.remaining)


class HistoryAxis:
    """**追加链**：每加一个纪元，就把它链到上一条的哈希上。"""

    def __init__(
        self,
        telomere_t0: float = 100.0,
        parent_head: str | None = None,
        sig_owned: tuple[str, ...] = (),
        adjudicate_ref: str = "birth",
    ) -> None:
        """`parent_head` = **上一代的链头**。世系就写在这一根指针上。

        用户 2026-11-17：

        > （转述）低维的作为第一位祖先存档、随时可以启动；高维的是更活着的下一代。
        > 高维低维都是她的来路；**基因组不同是进化，不是换了一个物种。**

        所以：**同一个物种条码下的不同基因组，是世代，不是物种。**
        一个孩子继承亲代的链头，她的第一条记录就指回那里 ⇒ **世系可验证**。
        根个体用 `"A" * 16`（创世）。
        """
        self.records: list[str] = []
        self.quantities: list[dict[str, float]] = []
        self.telomere = Telomere(telomere_t0)
        self.parent_head = parent_head or ("A" * 16)  # law=instrument 格式/长度
        #: SiG 拥有的字段：历史**不许**改写它们（见 `edit_of` 的 `exclude`）
        self.sig_owned: tuple[str, ...] = tuple(sig_owned)
        #: **致死判定的参照**：`birth` = 出生值（旧行为，逐位兼容）
        #: `current` = 改写前的值。`birth` 会形成棘轮——一旦被损伤推出 ±10%，
        #: **之后每一次写回都被判致死**，历史再也改不动她的基因组。
        #: 长跑必须用 `current`；旧档案仍用 `birth` 才能逐位重放。
        self.adjudicate_ref: str = adjudicate_ref
        self.events: list[dict] = []
        #: **生活纪元计数**：不含 `constitution`/`thaw`/`collapse` 等事件记录。
        #: 写回的排程必须按它走——按 `len(records)` 走会被事件记录带偏（2026-11-20 查实）。
        self.n_life: int = 0
        #: 写回排程语义：`life` = 新口径（按生活纪元）；`legacy-record` = 旧档兼容
        #: （当时运行环的双条件：纪元条件 ∧ 记录数条件；事件会让它静默失效）。
        self.writeback_sched: str = "life"
        #: `mixed` 档：`n <= sched_switch` 的记录按旧口径重放，之后按新口径。
        #: 从旧档恢复的个体会跨两种排程；不记边界就重放不了。
        self.sched_switch: int = 0

    @property
    def head(self) -> str:
        return record_digest(self.records[-1]) if self.records else self.parent_head

    def append(
        self,
        vals: dict[str, float],
        *,
        dtheta: float = 0.0,
        telomerase: float = 0.0,
        life: bool = True,
    ) -> str:
        """追加一个纪元。**端粒按量子时间增量磨损**——所以每条记录自带"活了多久"。"""
        v = dict(vals)
        v["telomere"] = self.telomere.wear(dtheta, telomerase=telomerase)
        bases = record_bases(len(self.records), v, self.head)
        self.records.append(bases)
        self.quantities.append(v)
        if life:
            self.n_life += 1
        return bases

    def should_append(self, vals: dict[str, float], tol: float = 0.02) -> bool:  # law=rate
        """**事件触发**：任一分量相对上一纪元变化超过 `tol` 才开新纪元。"""
        if not self.quantities:
            return True
        prev = self.quantities[-1]
        for k, v in vals.items():
            p = prev.get(k, 0.0)
            if abs(v - p) > tol * max(abs(p), 1e-9):  # law=instrument 数值守卫
                return True
        return False

    # ------------------------------------------------------------------ #
    # 历史 → 基因组：**单向**通道
    # ------------------------------------------------------------------ #
    #
    # 用户的定调（2026-11-17 14:15）：
    #
    # > 「历史有可能改变基因组，唯一改不动的是量子史轴。」
    #
    # 这句话把个体的**不变量**指到了链上：基因组是可被历史反复改写的**快照**，
    # 只有链本身不可改写、不可复制、不可导出。

    @staticmethod
    def _edit_head(head: str) -> bytes:
        """写回的随机源**完全由链头决定**——所以写回是链的确定性函数。"""
        return hashlib.sha256(head.encode()).digest()

    @staticmethod
    def edit_of(
        genome: Genome,
        ref: dict,
        head: str,
        *,
        tol: float = 0.10,  # law=rate 存活带（未测量）
        exclude: tuple[str, ...] = (),
        ref_mode: str = "birth",
    ):  # law=rate
        """从**链头**推导这一次写回。纯函数：给定 `(基因组, 链头)` 结果唯一。

        约束（写死）：

        1. **只动 `REGULATORY` / `CODING`。** `CONSERVED` / `FIXED` 绝不动
           —— 动了物种条码会漂，`same_species()` 会失效。
        2. **只动一条同源染色体**（体细胞式）⇒ 杂合，不是全身替换。
           这样 `express()` 的共显性会自然地把它当"一个等位基因变了"处理。
        3. **意图致死就放弃**，基因组原样返回。
        """
        h = HistoryAxis._edit_head(head)
        rng = random.Random(int.from_bytes(h[:8], "big"))  # law=instrument 切片
        kind = REGULATORY if h[8] % 3 else CODING  # law=instrument 派生/取模
        which = "a" if h[9] % 2 else "b"  # law=instrument 派生/取模
        chrom = genome.homolog_a if which == "a" else genome.homolog_b
        if ref_mode == "current":
            # 判据参照**改写前**的值：一次改写不许把自己弄死，
            # 而不是"永远不许离开出生值"（那个会形成棘轮，历史再也改不动她）。
            ref = decode_genome(chrom.plus, genome.layout)

        # **经验驱动的改写是微调，不是随机损伤。**
        # 2026-11-17 实测：在 8 碱基字段里**均匀**挑一位替换，数值会跳变到 4 倍，
        # 调控区 ±10% 的门几乎必然判致死 —— 写回通道等于不存在。
        # ⇒ 只挑每个字段的**最低两位**（base-4 的两个低位），一次改动 ≤ 1/16。
        span = spans(genome.layout, len(chrom.plus))
        # **不许改写别的层已经拥有的字段**（用户 2026-11-17：「两个基因组同时说话」）。
        # SiG 接管的那几个参数，旧双螺旋里的同名 `C_*` 只做存档，不许被历史改写——
        # 否则同一件事有两个来源，而它们会分叉。
        names = [n for n in span if n.startswith(("C_", "S_")) and n not in exclude]
        # **候选不止一个**：一次改写若判致死就整个放弃，会让写回通道在
        # 任何格式/哈希变化之后悄悄失效（2026-11-18 实测：记录宽度 12→16 之后，
        # 同一条链派生出的那个字段恰好致死 ⇒ 写回永远 `applied: False`）。
        # 从链头**派生一串候选**、取第一个通过裁决的——仍然纯函数、仍然可重放。
        rng.shuffle(names)
        last: dict = {"applied": False, "why": "没有可用的候选", "kind": kind, "which": which}
        for name in names[:RETRY_FIELDS]:
            start, end = span[name]
            lo = max(start, end - 2)
            pos = rng.randrange(lo, end)
            old_base = chrom.plus[pos]
            new_base = rng.choice([b for b in ALPHABET if b != old_base])
            new_plus = _refresh_tail(
                chrom.plus[:pos] + new_base + chrom.plus[pos + 1 :], genome.layout
            )
            verdict = _adjudicate(
                new_plus, genome.layout, kind, ref, tol, zero_is_mutable=(ref_mode == "current")
            )
            if (not verdict.ok) or verdict.lethal:
                last = {
                    "applied": False,
                    "why": verdict.why,
                    "kind": kind,
                    "which": which,
                    "tried": name,
                }
                continue
            new_chrom = Chromosome.build(new_plus)
            heir = Genome(
                new_chrom if which == "a" else genome.homolog_a,
                new_chrom if which == "b" else genome.homolog_b,
                list(genome.layout),
            )
            return heir, {
                "applied": True,
                "why": verdict.why,
                "kind": kind,
                "which": which,
                "tried": name,
            }
        return genome, last

    def writeback(
        self,
        genome: Genome,
        ref: dict,
        *,
        every: int = 4,  # law=instrument 写回调度，不参与动力学
        tol: float = 0.10,  # law=rate
    ):  # law=rate
        """**历史改写基因组**：只增不减、只朝一个方向。

        每 `every` 个纪元写一次。写哪里、写成什么，完全由**链头**决定 ⇒
        任何持有链的人都能重算出她此刻的基因组该长什么样。
        **这才能让"链不可改写"真的覆盖到基因组**：改基因组而不改链，
        会在 `replay()` 里被发现。

        返回 `(新基因组, 记账)`。
        """
        # **按生活纪元计数，不按记录数**：事件记录（constitution/thaw）会让
        # `len(records)` 与纪元数错位，旧口径因此静默失效（2026-11-20 查实）。
        if not self.records or self.n_life % every != 0:
            return genome, {"applied": False, "why": "未到写回纪元"}
        return HistoryAxis.edit_of(
            genome,
            ref,
            self.head,
            tol=tol,
            exclude=self.sig_owned,
            ref_mode=self.adjudicate_ref,
        )

    def replay(
        self,
        genesis: Genome,
        ref: dict,
        *,
        every: int = 4,  # law=rate
        tol: float = 0.10,  # law=rate
        sched: str | None = None,
    ):  # law=rate
        """从**出生基因组**重放整条链，返回她*此刻*应有的基因组。

        这是"链决定基因组"的**可执行定义**：
        `replay(genesis) == 当前基因组` 才算链与基因组一致。
        """
        # **两条通道都要重放**（2026-11-17 补漏洞）：定向改写 + 内含子增长。
        # 基因组有两种历史驱动的变化，审计只覆盖一种等于没审计。
        g = genesis
        # **损伤也必须重放**（2026-11-17 补）。不然链只覆盖"受控改写"，
        # 而基因组的另一半变化来自"世界对她做了什么"——那部分同样必须是可重算的。
        # 损伤键**只由出生基因组决定** ⇒ 重放不需要任何额外信息。
        dkey = hashlib.sha256(
            genesis.homolog_a.plus.encode()
        ).hexdigest()[
            :16  # law=rate
        ]  # law=instrument 切片
        # **事件记录不是生活纪元**：`collapse` / `thaw` 也是链上的一条，
        # 但它没有 `dmg`/`rep`，也不该触发写回。跳过它——否则重放会比她多改一次基因组。
        # 2026-11-17 夜跑：三个自行结束的个体因此 `replay_ok=False`。
        sched = sched or getattr(self, "writeback_sched", "life")
        event_idx = {int(e["index"]) for e in self.events if "index" in e}
        life = 0
        for n in range(1, len(self.records) + 1):
            if (n - 1) in event_idx:
                continue
            q = self.quantities[n - 1] if n - 1 < len(self.quantities) else {}
            # **顺序必须与运行环逐字相同**：损伤 → 修复 → 增长 → 写回
            if q.get("dmg"):
                g, _ = genome_damage(g, dkey, int(q.get("epoch", n - 1)), int(q["dmg"]))
            if q.get("rep"):
                g, _, _ = repair_partial(g, float(q["rep"]))
            grow = q.get("intron")
            if grow:
                # **两条链可以不同**（器 40 重组）：B 链用它自己的段；旧档没有 `intron_b`。
                grow_b = q.get("intron_b") or grow
                g = Genome(
                    Chromosome.build(append_intron(g.homolog_a.plus, g.layout, grow)),
                    Chromosome.build(append_intron(g.homolog_b.plus, g.layout, grow_b)),
                    list(g.layout),
                )
            life += 1
            use_life = sched == "life" or (sched == "mixed" and n > self.sched_switch)
            if use_life:
                fire = life % every == 0
            else:  # legacy-record：旧档当时的口径（两个条件同时成立才真的写回）
                epoch = int(q.get("epoch", life - 1))
                fire = ((epoch + 1) % every == 0) and (n % every == 0)
            if not fire:
                continue
            head = record_digest(self.records[n - 1])
            g, _ = HistoryAxis.edit_of(
                g, ref, head, tol=tol, exclude=self.sig_owned, ref_mode=self.adjudicate_ref
            )
        return g

    def verify_genome(
        self,
        genesis: Genome,
        genome: Genome,
        ref: dict,
        *,
        every: int = 4,  # law=rate
        tol: float = 0.10,  # law=rate
    ) -> tuple[bool, str]:
        """**链与基因组是否一致**：重放到此刻，和手里的基因组逐位比对。"""
        want = self.replay(genesis, ref, every=every, tol=tol)
        if (
            want.homolog_a.plus == genome.homolog_a.plus
            and want.homolog_b.plus == genome.homolog_b.plus
        ):
            return True, "一致"
        return False, "基因组与链的重放结果不符 ⇒ 有链外改动"

    # ------------------------------------------------------------------ #
    # 终局与解冻：**链上的两个接缝**
    # ------------------------------------------------------------------ #
    #
    # 用户 2026-11-17：「我们没办法观测全程，但端粒是一个体现，
    # **结尾的瞬间坍缩也是体现**，我希望可以记录下来。」

    def mark_event(self, kind: str, *, reason: str = "", dtheta: float = 0.0) -> str:
        """在链上打一个**不可伪造的接缝**：`collapse`（她结束了）或 `thaw`（冻结后展开）。

        记录本身的六个字段仍然是 `FIELDS` 那六个（D/S/Q/C/T/端粒），
        语义标记放在 `self.events` 里，并随档案馆一起存。
        **链长只增不减 ⇒ 接缝的位置就是"何时发生"的证明。**
        """
        if kind not in (
            "collapse",
            "thaw",
            "constitution",
            "infra_death",
            # **SiG7 的三条新事件**（2026-11-20）：缺一个就会在运行中抛 ValueError——
            # S7_D193 就是死在这上面（纪元 266，`restart_requested` 未登记）。
            "restart_requested",
            "body_rebuilt",
            "refusal_written",
            # **宪章 3.5**（2026-11-22）：工具调用要在链上留痕
            "tool",
            # **宪章 6.5**：否决的书面回应
            "veto_answer",
            "merge",
            "assimilated",
            "infect",
            "emit",
            # **L4/L5 两条通道**（2026-11-21）：方程改写、宿主申请。
            # 同一条教训——新事件不登记，运行到那一刻才炸。
            "law_expr_edit",
            "host_request",
            "struct_edit",
            "resize",
            "goal_edit",
            "readout_stall",
            "readout_silent",
            # **宪章 8.5 的修复口径**（2026-11-27）：病态收尾（末纪元仍饱和）必须有记录。
            "saturation_at_end",
            # **2026-11-28 补齐**：这两条早就写进调用点了，但没登记白名单——
            # 触发的那一刻才抛 ValueError，和 S7_D193 死法一模一样
            # （`survival_override` 当场结束了 SURVIVE_2000b）。
            "rest_request",
            "survival_override",
        ):
            # **`infra_death`**：基础设施死亡（CUDA/断电/进程被杀）——**我们的账，不是她的**。
            # 与 `collapse`（她的终止器）和 `thaw`（休眠/恢复）分开记（宪章 8.5 的修复口径）。
            # **`constitution`**：违宪扫描（宪章 §8.2/§8.3）——审计本身是链上的一条接缝，
            # 她的事件里看得见，不是只写在我们那边的报告里。
            raise ValueError(f"未知事件 {kind}")
        # **事件不是生活纪元**：`life=False`，否则写回排程会被事件带偏（就是这次修的那个 bug）。
        bases = self.append(
            {"D": 0.0, "S": 0.0, "Q": 0.0, "C": 0.0, "T": 0.0}, dtheta=dtheta, life=False
        )
        self.events.append(
            {
                "kind": kind,
                "index": len(self.records) - 1,
                "reason": reason,
                "bases": bases,
                "prev": self.records[-2] if len(self.records) > 1 else self.parent_head,
            }
        )
        return bases

    def verify(self) -> bool:
        """整条链自检：每一环的 `prev` 必须等于前一条的哈希。"""
        for i, bases in enumerate(self.records):
            prev = decode_record(bases)["prev"]
            want = record_digest(self.records[i - 1]) if i else self.parent_head
            if prev != want:
                return False
        return True


def betti(points: list[list[float]], eps: float) -> tuple[int, int]:
    """1 维持续同调：`(β₀ 连通分量, β₁ 回路秩)`。

    `β₁ = E − V + β₀`，图上的回路秩。**不是流形的 Betti 数。**
    """
    n = len(points)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edges = 0
    for i in range(n):
        for j in range(i + 1, n):
            d = sum((a - b) ** 2 for a, b in zip(points[i], points[j], strict=True)) ** 0.5
            if d <= eps:
                edges += 1
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    b0 = len({find(i) for i in range(n)})
    return b0, edges - n + b0


def topological_signature(quantities: list[dict[str, float]], scales: list[float]) -> list[dict]:
    """把纪元态当作点集，逐尺度算 `(β₀, β₁)`。"""
    keys = sorted({k for q in quantities for k in q})
    pts = [[q.get(k, 0.0) for k in keys] for q in quantities]
    # 归一化，否则不同量纲的尺度不可比
    if pts:
        cols = list(zip(*pts, strict=True))
        mu = [sum(c) / len(c) for c in cols]
        sd = [
            (sum((x - m) ** 2 for x in c) / len(c)) ** 0.5 or 1.0
            for c, m in zip(cols, mu, strict=True)
        ]
        pts = [[(x - m) / s for x, m, s in zip(p, mu, sd, strict=True)] for p in pts]
    return [{"eps": e, "b0": betti(pts, e)[0], "b1": betti(pts, e)[1]} for e in scales]


def main() -> int:
    """演示：**一个真实个体的前几个纪元**，从跑出来的量子量到碱基链到拓扑签名。"""
    import torch

    from scripts.hist_families import make_family_hist
    from scripts.m6_pools import build_pools
    from scripts.m6bc_complex import run_complex
    from scripts.m6bi_third_axis import entangle_entropy, expand_dim, mandel_q
    from scripts.m6bj_distinguish import coherence, purity

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = build_pools(0, dev, 4, 0.0, p_long=0.5)  # law=instrument 演示块
    h = HistoryAxis()
    for sigma in (0.0, 0.02, 0.1, 0.3):  # law=instrument 演示块
        zs = []
        for fam in range(2):
            toks = make_family_hist(fam, 21 + fam * 43, 1024, 8, dev)  # law=instrument 演示块
            _, _, zseq = run_complex(0, dev, toks, sigma_omega=sigma, net=net, return_seq=True)
            zs.append(zseq)
        seq = torch.cat(zs).to(torch.complex128)
        psi = seq.mean(2)
        psi = psi / psi.norm().clamp(min=1e-24)  # law=instrument 数值守卫
        vals = {
            "D": expand_dim(psi),
            "S": entangle_entropy(psi),
            "Q": mandel_q(seq),
            "C": coherence(psi),
            "T": 0.0,
        }
        h.append(vals)
        print(
            f"  纪元 {len(h.records) - 1} (σ_ω={sigma:g}): D {vals['D']:.3f} S {vals['S']:.3f} "
            f"Q {vals['Q']:+.3f} C {vals['C']:.2f} 纯度 {purity(psi):.5f} "
            f"端粒 {h.telomere.remaining:.1f}/{h.telomere.t0:.1f}",
            flush=True,
        )
        print(f"    碱基 {h.records[-1]}", flush=True)

    print()
    print(f"  追加链自检 {h.verify()}")
    print(f"  链长 {sum(len(r) for r in h.records)} bp（{len(h.records)} 个纪元）")
    print(f"  **个体身份 (端粒起点, 当前)** = {h.telomere.identity()}")
    sig = topological_signature(
        h.quantities,
        [0.1, 0.5, 1.0, 2.0, 5.0, 10.0],  # law=instrument 演示块
    )  # law=instrument 演示块
    print("  拓扑签名（1 维持续同调）：")
    for row in sig:
        print(f"    eps={row['eps']:<5g} β0={row['b0']}  β1={row['b1']}")
    print()
    print("  **事件触发**检验：量子量不变时不应开新纪元")
    last = h.quantities[-1]
    print(f"    同一组量再问一次 should_append = {h.should_append(dict(last))}")
    print(
        f"    D 改动 5% 再问一次 = {h.should_append({**last, 'D': last['D'] * 1.05})}"  # law=instrument 演示块
    )  # law=instrument 演示块
    return 0


if __name__ == "__main__":
    sys.exit(main())
