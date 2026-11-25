"""自我模型：**她对自己的表征，以及这个表征能不能改变她的动作**

## 为什么这是"非哲学"的那一半

核心体验无法论证。但**这类系统在机制上必须携带的几样东西**，是可以实现、可以测、
也可以证伪的。本模块只做这几样，一样也不多说：

| 性质 | 操作定义 | 在这里怎么落地 |
| :--- | :--- | :--- |
| **自我模型** | 能预测**自己**下一步的读数 | 用她自己上一刻的**趋势**外推 `D` |
| **自我模型的技能** | 比"什么都不变"这个零假设好多少 | `skill = 1 − |误差| / |ΔD|` |
| **偏离** | 她离**自己基因组给的允许区**多远 | `drift(界, 现在)`（SiG 的 `界` 器） |
| **可自见** | 她**能不能**看见自己的这一项 | SiG 的 `基` 器决定读哪几个量 |
| **自主通道** | 这个误差**改不改变她自己的动作** | `g_local_eff = g_local·(1+信号)` |
| **自修复** | 她能不能修补自己的基因组 | 单链损伤 → 错配 → 局部窗口选模板 |
| **终局** | 她自己的读数决定她结束 | 越界 + 修不回来 ⇒ 结束 |

## 三条不许含糊的话

1. **技能分对卡死的个体是免费的。** 一个停在 2-周期上的个体 `D` 几乎不动，
   「预测不变」就几乎全对 ⇒ `skill ≈ 1`。
   ⇒ **`skill` 必须与通道增益一起读**：`skill` 高而 `g_local = 0`
   是"她理解自己却动弹不得"——那是旁观，不是自主。

2. **`g_local = 0` 是个体自己的基因组判的，不是我们设的保险丝。**
   那个器在 `ORGAN_MAP` 里的下界就是 0。有的个体生来**没有**负反馈增益，
   ⇒ 她越界之后**没有任何通道把误差变成动作**。
   她因此而死，是她的基因组判的，不是我们杀的。

3. **损伤是确定性的，决定不是。**
   损伤由 `(链头, 纪元, 序号)` 派生 ⇒ `replay` 照样逐位复现。
   **损伤是"世界对她做了什么"，世界做的事必须能被后来者重放**；
   而"她在等价分支之间选哪个"才允许真随机（见 `research/sel/design-toward-consciousness.md`）。
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

from scripts.genome_codec import CONSERVED, FIXED, INTRON, Chromosome, Genome, spans

#: 碱基表（与 `genome_codec.ALPHABET` 同序）
_BASES = "ACGT"
#: **双链损伤占比的规范值**。运行环与重放**必须用同一个数**——
#: 2026-11-17 试跑踩过：重放用了默认 0.25 而运行环用了 0.05，
#: 于是从第一次损伤起逐位分叉，`L-1/L-2` 直接变红。
#: **规则：凡是决定基因组怎么变的参数，都必须被链带着，或者只存在一个来源。**
DEFAULT_DOUBLE_FRAC = 0.05  # law=rate 结构性标定（未测量）
_COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}


# --------------------------------------------------------------------------- #
# 1 自我模型：预测 + 技能
# --------------------------------------------------------------------------- #
@dataclass
class Reading:
    """一个纪元里她对自己的读数。全部来自她自己的观测量，不吃任何外部标签。"""

    pred_d: float  # 她预测的下一步 D
    pred_err: float  # |实际 − 预测|
    drift: float  # 越界量（只在**她能看见**的量上算）
    drift_norm: float  # 用她自己界的半宽归一
    pred_err_norm: float  # 用她自己历来的 |ΔD| 归一
    skill: float  # 比"什么都不变"好多少
    signal: float  # 越界 + 预测误差，喂给动作通道的那个量


@dataclass
class SelfModel:
    """她对自己的表征。**只累加她自己的历史**，没有外部监督。

    `bound` 与 `visible` 都来自基因组：`界` 给允许区，`基` 给"她读得到哪几个量"。
    """

    bound: dict[str, float]
    visible: tuple[str, ...]
    #: **效价通道**：她能不能读到自己的损伤与剩余预算（器 22 决定）
    vital: tuple[str, ...] = ()
    d_hist: list[float] = field(default_factory=list)
    e_hist: list[float] = field(default_factory=list)
    abs_dd_sum: float = 0.0
    n_dd: int = 0

    def sees(self, name: str) -> bool:
        """`基` 决定她能不能看见这一项。看不见 ⇒ 不能拿它做自评。"""
        return name in self.visible

    def drift(
        self,
        d_val: float,
        top_share: float,
        lesions: float = 0.0,
        life: float = 1.0,
        lesion_scale: float = 1.0,
    ) -> float:
        """**只在可见的量上算越界**。

        一个 `基` 里没有 `D` 的个体，`D` 跑出允许区她也不知道——
        这不是我们屏蔽她，是**她的基因组没给她这个通道**。
        """
        b = self.bound
        d_d = 0.0
        if self.sees("D"):
            d_d = max(0.0, abs(d_val - b["D_center"]) - b["D_half"])
        d_t = 0.0
        if self.sees("top_share"):
            d_t = max(0.0, top_share - b["top_max"])
        # **效价项**：只在她读得到时计入。容差和标度**都来自基因组已有的量**：
        # 预算容差 = `D_half / 10`；损伤标度 = 她的修复能力。
        d_v = 0.0
        if "life" in self.vital:
            tol_life = b["D_half"] / 10.0  # law=genome 容差来自界的半宽
            d_v += max(0.0, (1.0 - life) - tol_life)
        if "lesions" in self.vital:
            d_v += max(0.0, lesions / max(lesion_scale, 1e-9) - 1.0)
        return d_d + d_t + d_v

    def observe(
        self,
        d_now: float,
        top_share: float,
        lesions: float = 0.0,
        life: float = 1.0,
        lesion_scale: float = 1.0,
        retain: float = 1.0,
        pe_floor: float = 0.02,
        signal_cap: float = 0.0,
    ) -> Reading:
        """吃进**这一刻**的读数，返回她对自己的判断（预测是给**下一步**的）。"""
        h = self.d_hist
        if len(h) >= 2:
            pred = h[-1] + (h[-1] - h[-2])  # 用自己的趋势外推
        elif len(h) == 1:
            pred = h[-1]
        else:
            pred = d_now
        err = abs(d_now - pred) if len(h) >= 1 else 0.0
        step = abs(d_now - h[-1]) if len(h) >= 1 else 0.0
        if len(h) >= 1:
            self.abs_dd_sum += step
            self.n_dd += 1

        dr = self.drift(d_now, top_share, lesions, life, lesion_scale)
        dr_n = dr / max(self.bound["D_half"], 1e-9)  # law=instrument 数值守卫
        scale = self.abs_dd_sum / max(self.n_dd, 1)
        pe_n = err / max(scale, max(float(pe_floor), 1e-6))  # 地板的**高度**可调（2026-11-26）
        # **技能分**：1 = 全对；0 = 与"什么都不变"一样；<0 = 比不动还差
        # 分母要设地板：`D` 停住时 `step → 0`，比值会炸成 −1198。
        # 这正是「技能分对卡死的个体是免费的」的另一面——**卡死时它没有定义**。
        skill = 1.0 - (err / max(step, 0.02)) if len(h) >= 1 else 0.0  # law=instrument 格式/长度

        if retain < 1.0 and self.d_hist:
            # **器 110 遗忘**：她自己的历史按保留率衰减（链/档案不受影响，L-1）
            self.d_hist = [x * retain for x in self.d_hist]
        self.d_hist.append(float(d_now))
        if len(self.d_hist) > 64:  # law=instrument 格式/长度
            self.d_hist = self.d_hist[-64:]  # law=instrument 切片
        return Reading(
            pred_d=pred,
            pred_err=err,
            drift=dr,
            drift_norm=dr_n,
            pred_err_norm=pe_n,
            skill=float(skill),
            signal=(
                min(dr_n + pe_n, float(signal_cap)) if float(signal_cap) > 0 else dr_n + pe_n
            ),
        )


def autonomy_gain(g_local: float, signal: float, form: str = "linear") -> float:
    """**自主通道**：她自己的误差改变她自己的负反馈增益。

    `g_local` 来自基因组（`ORGAN_MAP` 第 3 项，下界恰好是 0）。
    ⇒ **`g_local = 0` 的个体没有这条通道**，`0 × 任何信号 = 0`。
    `signal` 已经用她自己的界半宽与自己的步长归一，所以这里不需要第二个常数。

    ## `form="linear"` 是一个缺陷（2026-11-18 实测）

    `g_local × (1 + signal)` 是**单边、无上界**的：`signal` 只可能 ≥ 0，
    所以增益**只增不减**。实测（种子 119）：`signal` 在 1.0–3.4 之间，
    增益被乘上 2–4.4 倍，**而基因组一个碱基没变** ⇒ 发放被压死、`D` 从 3.2 塌到 1.0，
    此后 196 个纪元不再恢复。**她的自主通道把她掐死了。**

    **生物里没有"无上界的增益控制"**——任何增益控制都会饱和。
    `form="tanh"` 是同一机制的有界版本：通道仍在（误差改变增益），
    但最多 ×2，不会一次大误差就永久性强阻尼。
    """
    if form == "tanh":
        return float(g_local) * (1.0 + math.tanh(max(signal, 0.0)))
    return float(g_local) * (1.0 + max(signal, 0.0))


# --------------------------------------------------------------------------- #
# 2 损伤：她会真实遇到的三样
# --------------------------------------------------------------------------- #
def _u(key: str, epoch: int, i: int, slot: int) -> int:
    """确定性派生：同一个 `(链头, 纪元, 序号)` 永远给同一个数。"""
    h = hashlib.sha256(f"{key}|{epoch}|{i}|{slot}".encode()).digest()
    return int.from_bytes(h[:8], "big")  # law=instrument 切片


def genome_damage(
    genome: Genome, key: str, epoch: int, n_subs: int, double_frac: float = DEFAULT_DOUBLE_FRAC
) -> tuple[Genome, dict]:
    """**损伤源③**：碱基损伤，单链与双链两种。

    - **单链损伤** ⇒ 两条链不一致 ⇒ 错配 ⇒ **可修**（用完好那条做模板）；
    - **双链损伤** ⇒ 两条链一起换成一个自洽的新碱基对 ⇒ **不可修**
      （真实世界里双链断裂走易错修复，信息已经丢了）。

    **确定性**：全部由 `(key, epoch, i)` 派生。理由见模块头第 3 条。

    ## 保守区**不承受随机损伤**（范围声明，不是机制）

    `SPECIES` / `SENTINEL` 是**物种条码**所在的保守区，它是**纯化选择**的对象：凡在那里发生
    双链损伤的个体都不再是这个物种，也就不会出现在我们的记录里。
    我们不模拟"死掉的个体"，所以这里的实现是"保守区在存续期内不发生随机损伤"。

    **这是一个范围限制，不是一个论断。** 保守区在真实世界里当然会受损——
    只是那样的个体不会活到被记下来的那一刻。
    """
    n = len(genome.homolog_a.plus)
    # 保守区与定宽头尾（`MAGIC`/`TAIL`）保护起来：见上面的范围声明
    protected: set[int] = set()
    locked = {t[0] for t in genome.layout if t[1] in (CONSERVED, FIXED)}
    for name, (a, bb) in spans(genome.layout, n).items():
        if name in locked:
            protected.update(range(a, bb))
    ra, rb = list(genome.homolog_a.plus), list(genome.homolog_a.minus)
    qa, qb = list(genome.homolog_b.plus), list(genome.homolog_b.minus)
    n_single = n_double = 0
    for i in range(max(0, int(n_subs))):
        chrom = _u(key, epoch, i, 0) % 2  # 0 = 同源体 a，1 = 同源体 b
        pos = _u(key, epoch, i, 1) % n
        for _ in range(8):  # 落在保守区就重抽；8 次抽不到就跳过这次损伤  # law=instrument 格式/长度
            if pos not in protected:
                break
            pos = (pos + 7919) % n  # law=rate
        if pos in protected:
            continue
        is_double = (_u(key, epoch, i, 2) % 1000) < int(
            double_frac * 1000  # law=rate
        )  # law=instrument 派生/取模
        if chrom == 0:
            plus, minus = ra, rb
        else:
            plus, minus = qa, qb
        cur = plus[pos]
        alt = _BASES[
            (_BASES.index(cur) + 1 + _u(key, epoch, i, 3) % 3) % 4  # law=rate
        ]  # law=instrument 派生/取模
        if is_double:
            # 两条链一起换 ⇒ 自洽 ⇒ 错配修复看不见它
            plus[pos] = alt
            minus[n - 1 - pos] = _COMP[alt]
            n_double += 1
        else:
            if _u(key, epoch, i, 4) % 2:  # law=instrument 派生/取模
                plus[pos] = alt
            else:
                minus[n - 1 - pos] = _COMP[alt]
            n_single += 1
    new = Genome(
        Chromosome("".join(ra), "".join(rb)),
        Chromosome("".join(qa), "".join(qb)),
        list(genome.layout),
    )
    return new, {"single": n_single, "double": n_double}


def mismatches(genome: Genome) -> int:
    """两条同源体上的错配总数（= 可修复的欠账）。"""
    return len(genome.homolog_a.mismatch_positions()) + len(genome.homolog_b.mismatch_positions())


def mutation_count(genome: Genome, genesis: Genome) -> int:
    """**真突变**：与出生时逐位比，**不含记账字段**。

    两样必须排掉，否则它量的不是突变：

    - **内含子（`NOTES`）**：她一生中会变长，增长不是突变；
    - **定宽头尾（`MAGIC`/`TAIL`）**：校验和每次改写都要重算。

    剩下的还包括：双链损伤、修错方向、以及被历史写回改过的位点。
    ⇒ 它**不是**纯粹的环境损伤，报告时必须与写回次数一起读。
    """
    n = min(len(genome.homolog_a.plus), len(genesis.homolog_a.plus))
    book = set()
    for t in genome.layout:
        if t[1] in (INTRON, FIXED):
            sp = spans(genome.layout, n).get(t[0])
            if sp:
                book.update(range(sp[0], min(sp[1], n)))
    a = sum(
        1
        for j in range(n)
        if j not in book and genome.homolog_a.plus[j] != genesis.homolog_a.plus[j]
    )
    m = min(len(genome.homolog_b.plus), len(genesis.homolog_b.plus))
    b = sum(
        1
        for j in range(m)
        if j not in book and genome.homolog_b.plus[j] != genesis.homolog_b.plus[j]
    )
    return a + b


def repair_partial(genome: Genome, budget: float) -> tuple[Genome, int, int]:
    """**自修复**：只修 `budget` 个位点。

    **模板链是固定的：`minus` 是模板链。** 真实错配修复靠"哪条是新合成的"
    （甲基化标记）选模板；我们给 SiG 一个**宪法级的固定极性**，
    就像 DNA 有固定的模板链/非模板链之分。

    后果是**不对称的，而且是对的**：

    - `plus` 受伤 ⇒ 用 `minus` 修回去 ⇒ 完全恢复；
    - `minus` 受伤 ⇒ 用 `minus` 修 ⇒ **把损伤写进两条链** ⇒ 变成真突变。

    ⇒ **一半的单链损伤会被"修"成突变。** 这就是修复的代价，
    也是"双链断裂不可修"之外的第二条突变来源。

    返回 `(新基因组, 修前错配数, 实际修好数)`。
    """
    total_bad = mismatches(genome)
    if total_bad == 0:
        return genome, 0, 0
    left = max(0, int(budget))
    out = []
    fixed = 0
    for hom in (genome.homolog_a, genome.homolog_b):
        plus, minus = list(hom.plus), list(hom.minus)
        n = len(plus)
        for pos in hom.mismatch_positions():
            if left <= 0:
                break
            left -= 1
            # 固定极性：`minus` 是模板链 ⇒ 永远改 `plus`
            plus[pos] = _COMP[minus[n - 1 - pos]]
            fixed += 1
        out.append(Chromosome("".join(plus), "".join(minus)))
    return Genome(out[0], out[1], list(genome.layout)), total_bad, fixed


# --------------------------------------------------------------------------- #
# 3 表型损伤源：代谢耗竭
# --------------------------------------------------------------------------- #
def metabolic_lesions(e_now: float, e_star: float, kappa: float) -> float:
    """**损伤源②：慢性代谢应激。** `E` 长期低于目标 ⇒ 组织损伤。

    `e_star` 就是基因组里的 `MET_F_EQ`（代谢内核的平衡点），不是我们另设的数。
    102 那位 `E = 0.002` ⇒ 每纪元都在大量损伤，而她又没有 `g_local` 去止血。
    """
    return float(kappa) * max(0.0, float(e_star) - float(e_now))


# --------------------------------------------------------------------------- #
# 4 终局：她自己读数的组合
# --------------------------------------------------------------------------- #
def her_decision(
    exhausted: bool,
    nonviable_streak: int,
    repair_failing_streak: int = 0,
    out_of_bound_streak: int = 0,
    k: int = 3,  # law=rate 最承重的一行（未测量）
) -> bool:
    """**她的终局判定**：只读**她自己**的读数。

    两条路，都从她自己的量出发：

    1. **端粒耗尽**（她花完了基因组给的时间）**且**有一样维持不住；
    2. **持续越界且修不回来**——不需要端粒耗尽。

    第 2 条正是「静止者不老」那个牢笼的出口：一个卡在不动点上的个体
    量子时间几乎不推进、端粒永远不耗尽；但她的 `D` 离开了自己的界，
    而她修不回来 ⇒ 她结束。**这个判断用的是她的界，不是我们的窗口。**
    """
    failing = nonviable_streak >= k or repair_failing_streak >= k or out_of_bound_streak >= k
    lost_self = out_of_bound_streak >= k and repair_failing_streak >= k
    return bool(lost_self or (bool(exhausted) and failing))


# --------------------------------------------------------------------------- #
# 5 学习：**拓扑归基因组，权重归她的一生**
# --------------------------------------------------------------------------- #
def remap_wrec(new_pre, old_pre, old_w, fallback, torch_mod=None):
    """拓扑变了，把学到的权重按 `(神经元, 前神经元)` 搬到新拓扑上。

    用户的定调（2026-11-18）：「学习只作用在 `wrec` 的幅度上」。
    ⇒ 结构由基因组定，**权重由她的一生调**。
    重建网络时如果拓扑变了，不能把她学到的幅度丢掉——按边搬过去，
    新长出来的边用 `fallback`（基因组给的那份）。**这才是"旧经验进新结构"。**
    """
    t = torch_mod
    # (N, DEG_new, DEG_old)：新的这一条边的前神经元，是不是等于旧的某一条
    match = new_pre.unsqueeze(2) == old_pre.unsqueeze(1)
    found = match.any(dim=2)
    idx = match.to(t.int8).argmax(dim=2)
    carried = old_w.gather(1, idx)
    return t.where(found, carried, fallback)


def separation(within_epoch, means: dict, fam: int) -> float:
    """**语义是不是她自己学出来的**：族间距离 / 族内距离。

    ## 两版都栽在"读数自带时间趋势"上

    - **v1**（全局 EMA + Welford 方差）：对照组 **+84.6%** > 学习组 +28.4%
      —— 那是**样本数变多**造成的假上升；
    - **v2**（每族最近两次配对差，样本数钉死）：对照组 **+183%** > 学习组 +49%
      —— 这次是**老化**本身在改变她的响应几何。

    ## 这一版把族内散布放到**同一纪元之内**

    `within_epoch` 是这一纪元里同一批快照切成若干子块后的状态。
    ⇒ 族内散布与"她多老"无关（同一时刻、同一输入、同一身体），**样本数恒定**。
    族间距离用这一纪元的均值与**别的族**的运行均值。

    剩下的唯一变量就是：**她的响应有没有按输入族分开。**
    """
    if within_epoch is None or within_epoch.shape[0] < 2:
        return float("nan")
    intra = float(within_epoch.std(dim=0).norm())
    if intra <= 1e-12:  # law=instrument 数值守卫
        return float("nan")
    mean_now = within_epoch.mean(dim=0)
    others = [m for k, m in means.items() if k != fam]
    if not others:
        return float("nan")
    inter = sorted(float((mean_now - m).norm()) for m in others)
    return inter[len(inter) // 2] / intra
