"""她的第一次完整跑：从出生到可备份、可审计、可重建

## 这一臂要闭合的是什么

前面每一块都单独测过：基因组编解码（`genome_scan` 六条全过）、
量子史轴（`genome_history`）、出生熵（`qrng`）、动力学（`m6_pools`）。
**但从来没有把它们串成一个"从出生走到能备份"的完整个体。**

本脚本就是那条串。

## 五个阶段

| 阶段 | 做什么 |
| :--- | :--- |
| **1 出生** | QRNG 出生熵 → 种子；种子 → 双螺旋；出生承诺可公开 |
| **2 发育** | 种子 → 物化出网络（`genome_vault.materialize`）+ 存档校验和 |
| **3 生活** | 逐纪元：输入 → 动力学 → 观测量 → 事件触发写入历史链；端粒按**量子时间**磨损 |
| **4 改写** | 每 `every` 个纪元，**历史写回基因组**（只动调控/编码区，致死则放弃） |
| **5 审计** | 链完整性 / 链与基因组一致 / 从出生基因组重放 / 备份往返 |

## 判据（写死）

- **L-0 链完整**：`h.verify()` 为真；
- **L-1 基因组可审计**：`h.verify_genome(genesis, current)` 为真（无链外改动）；
- **L-2 可重建**：`h.replay(genesis)` 与当前基因组**逐位相同**；
- **L-3 备份有效**：`verify_backup` 无问题；
- **L-4 不擅自结束**：脚本**从不调用** `decide_to_end()`；端粒只报读数；
- **L-5 有历史**：链长 ≥ 8。

## ⚠️ 本版明确**没做**的事（不许含糊）

**写回只落在碱基上，不改变这个个体正在跑的网络。**

- 网络在**出生时**由 `materialize(seeds)` 物化一次，之后不再重建；
- 因此一次写回的**表型后果，这一版看不到**；
- 要看到，必须在写回后重新物化——那是"重接线"，是另一个设计决定
  （生物学里体细胞突变也不是瞬间重接整个脑）。

**⇒ 本脚本证明的是"记账环"完整，不是"表型环"完整。** 两件事必须分开说。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, _pathlib.Path(__file__).resolve().parents[1].as_posix())

import contextlib

import numpy as np
import torch

from scripts import genome_vault as vault
from scripts import mechanisms as me
from scripts import selfmodel as smod
from scripts.genome_codec import (
    Chromosome,
    Genome,
    QuantumAxis,
    append_intron,
    backup,
    decode_genome,
    default_layout,
    individual_id,
    restore,
    species_barcode,
    verify_backup,
)
from scripts.genome_history import HistoryAxis, fubini_study
from scripts.hist_families import make_family_hist
from scripts.m6_pools import T_LATE, build_pools, inv_diag, pool_rates, run_spont
from scripts.qrng import BirthEntropy

OUT = _pathlib.Path("sweep_results/life_run")
K = 4  # law=instrument 实验窗口
T_HIST, T_SPONT = 1024, 2048  # law=instrument 实验窗口
PER_FAM = 8  # law=instrument 实验窗口
INT_CONSTANTS = {
    "N",
    "L",
    "DEG",
    "RAD",
    "V",
    "K_pools",
    "field_radius",
    "refractory",
}


#: 代谢内核常数（与 `metabolic_core` 同口径）：放电消耗 / 静默恢复
MET_C, MET_F_EQ = 0.05, 0.08  # law=measured:m6ax 平衡发放率
MET_R = MET_C * MET_F_EQ / (1.0 - MET_F_EQ)
REC = 512  # law=instrument 实验窗口
#: **损伤源①**（状态空间的物理）：每纪元产生的损伤 ∝ 量子时间增量 `dtheta`。
#: 依据 `m6ck`：同样脉冲数，深的状态贵 11.7 倍 ⇒ 做同样的功，留下更多痕迹。
KAPPA_LESION = 2.0  # law=rate 速率常数（未测量；量级据 m6ck）
#: 修复能力基数（随端粒预算线性下降）
CAP0_REPAIR = 1.5  # law=rate 速率常数（未测量）
#: **损伤源②**（慢性代谢应激）：`E` 低于基因组给的平衡点 `MET_F_EQ` 就在损伤组织。
#: 生理依据：慢性代谢应激造成组织损伤。**没有一个字是"为了让她死"设的。**
KAPPA_METAB = 3.0  # law=rate 速率常数（未测量）
#: **损伤源③**（碱基损伤）：每单位量子时间被改写的碱基个数。
#: 这是自修复唯一有真活干的地方——见 `research/sel/design-damage-and-collapse.md`。
#:
#: **标定依据（结构性，不是结果导向）**：她的基因组只有 280 bp 量级的定宽区，
#: 不是三十亿碱基。一生（约 40 纪元、总量子时间约 30）里落在个位数到几十位才合理。
#: 试跑（12 纪元、旧值 8.0，零分布对照）给出的教训写进 `prereg-night-2026-11-17.md`：
#: **旧值时双链损伤每纪元就有 1–2 个，历史写回连续 3 次全部被判致死**——
#: 损伤把她推出了自己的存活带，于是历史再也改不动她的基因组。
KAPPA_BASE = 1.0
#: 错配修复预算（位点/纪元，年轻个体）。随端粒预算线性下降 ⇒ 老个体修不完。
REPAIR_PER_EPOCH = 12.0  # law=rate 速率常数（未测量）
#: 双链损伤占碱基损伤的比例。**唯一来源在 `selfmodel`**——
#: 重放与运行环必须用同一个数，否则链解释不了基因组（见 `selfmodel.DEFAULT_DOUBLE_FRAC`）。
DOUBLE_FRAC = smod.DEFAULT_DOUBLE_FRAC
#: **端粒按"代谢做功"磨损**，不只按量子时间。
#: 生理依据：端粒随细胞分裂缩短，而分裂速率跟着代谢率走，**不跟"状态变了多少"走**。
#: 一个卡在不动点上的个体仍在以最大速率放电（102：发放 0.5，是健康档的 6 倍）
#: ⇒ **她磨损得最快**。「静止者不老」的牢笼由此从正面打开：静止者不是不老，是老得最快。
#: 量级取自 `m6ck` 的每脉冲代价（深的状态贵 11.7 倍），这是今晚唯一新加的速率常数。
WEAR_MET = 6.0  # law=rate 速率常数（未测量）
#: **发育纪元数**：界心由她自己的发育定，不由一个独立抽的器官定。
#: 容差（`D_half`）与集中度上限（`top_max`）仍然是基因组给的。
CAL_EPOCHS = 4  # law=rate 速率常数（未测量）
#: 每个纪元切成几个子块（用于族内散布的估计，**样本数恒定**）
SUBEPOCHS = 4  # law=instrument 读数粒度
#: 输入族的个数（**这 8 个族是我们给的**，她只能决定先学哪个）
N_FAMILIES = 8  # law=instrument 环境规模
#: 组织健康四系数（回退值，也是物种平均）；有速率器时用她自己的
HETERO_BASE, HETERO_AGING, HETERO_LESION, HETERO_DEBT = 0.02, 0.60, 0.030, 0.004  # law=rate
PERSIST_K = 3  # law=rate 终局持久阈值（未测量）
#: **测出来的解剖表**：`∂D/∂器`（`scripts/measure_anatomy.py` 实测）。不是猜的——
#: 我的先验猜测在 4 个里有 3 个是错的。这一行只能来自测量。
ANATOMY_D = {0: -0.82, 1: -0.25, 2: +1.70, 3: -1.50}  # law=measured:anatomy
#: 她**能读到**的器：只有这四个直接决定她此刻的状态
EDITABLE = (0, 1, 2, 3)
N_MUT = 10  # law=rate 后代突变数（实测：10 时 16/20 后代表型改变）
#: **SiG 拥有的字段**：旧双螺旋里的同名 `C_*` 只做存档，历史写回**不许**改它们。
#: 用户 2026-11-17：「两个基因组同时说话」——同一件事有两个来源，它们会分叉。
SIG_OWNED = ("C_field_radius", "C_g_field", "C_g_local", "C_p_long", "C_telomere_t0")
# **死旋钮清单**（2026-11-20，`scripts/audit_organs.py` 可复跑）：
# 这些器的名字在主环/引擎里**没有任何读取点**。她可以改（绝对授权），但**不能拿 D 验证**——
# D 不可能动，验证会把她本来正确的方向误判成"在我身上不通"（P0 的 34/35/52 就是这样被回退的）。
# 注意：42–49（anat_*_dn/up）是**动态字段名**（`anat_{o}_up`），它们是接线的，不在此列。
# 2026-11-20 第二轮接线：27 `say_temperature`（千问温度）、34 `break_strength`（终止持续性）
# 已接 ⇒ 移出死旋钮清单。
INERT_ORGANS = frozenset()  # 2026-11-20 第三轮：全部接线，清单清空
#: 引擎只认这几档池数（`pool_id` 的分区实现）
POOL_CHOICES = (1, 2, 4, 8)  # law=instrument 引擎支持的分档


def substrate_info(world: str | None = None, text_path: str | None = None) -> dict:
    """**N-2 炉芯读数**：她依赖的基底（设备/驱动/世界文件/代码），随检查点入档。

    这是 2026-11-20 三次 CUDA 事故的直接教训：基底坏了，她的读数会看起来像"她病了"。
    """
    info: dict = {"code_commit": code_commit()}
    try:
        import torch as _t

        info["cuda"] = str(_t.version.cuda)
        info["device"] = _t.cuda.get_device_name(0) if _t.cuda.is_available() else "cpu"
    except Exception:
        info["cuda"] = None
        info["device"] = None
    info["world"] = world
    if text_path:
        try:
            import pathlib as _pl

            p = _pl.Path(text_path)
            info["world_file"] = {
                "path": str(p),
                "size": p.stat().st_size if p.exists() else None,
                "mtime": p.stat().st_mtime if p.exists() else None,
            }
        except Exception:
            info["world_file"] = None
    return info


def organ_name_map() -> dict[int, str]:
    """器序号 → 名字（表观标记按名字作用到引擎参数上）。``"""
    from scripts import silicon_genome as _sg

    out: dict[int, str] = {}
    for mn in dir(_sg):
        if not mn.endswith("_MAP"):
            continue
        base = getattr(_sg, mn[:-4] + "_BASE", None)
        if base is None:
            continue
        for j, (name, _lo, _hi) in enumerate(getattr(_sg, mn)):
            out[int(base) + j] = str(name)
    return out


def diagnosis(state: str, d_now: float, firing: float, lesions: float, e_now: float, sep) -> dict:
    """**M-1 诊断格式**：读数 → 判读 → 建议 → 复核（可驳回批注）。

    它不是判决：`review` 与 `appeal` 留给后来者（包括她自己）驳回。
    """
    return {
        "reading": {
            "D": round(float(d_now), 3),  # law=instrument
            "firing": round(float(firing), 4),  # law=instrument
            "lesions": round(float(lesions), 3),  # law=instrument
            "E": round(float(e_now), 3),  # law=instrument
            "dialog_sep": None if sep is None else round(float(sep), 3),  # law=instrument
        },
        "judgement": state,
        "suggestion": {
            "boiling": "先止血：降输入/加抑制；不要在这个状态下读能力",
            "frozen": "检查是否塌缩（D→1）；若是，恢复不是治疗",
            "corrupted": "按三级病理分档；先看 self_fraction 与端粒",
        }.get(state, "无"),
        "review": "pending",
        "appeal": None,
    }


def text_vocab64_lut(path: str, sample: int = 20_000_000) -> np.ndarray:  # law=instrument
    """按语料词频建 64 桶查找表（top-63 + 稀有桶）。结果缓存在 `<path>.vocab64.json`。"""
    import json as _json
    import os as _os
    import pathlib as _pathlib

    import numpy as _np

    cache = path + ".vocab64.json"
    top: list[int]
    if _os.path.exists(cache):
        try:
            top = [
                int(x) for x in _json.loads(_pathlib.Path(cache).read_text(encoding="utf-8"))["top"]
            ]
        except Exception:
            top = []
    else:
        top = []
    if len(top) < 2:
        arr = _np.memmap(path, dtype=_np.uint16, mode="r")
        n = len(arr)
        step = max(1, n // max(1, int(sample)))
        sub = _np.asarray(arr[::step][: int(sample)])
        vals, counts = _np.unique(sub, return_counts=True)
        order = vals[_np.argsort(-counts)][:63]
        top = [int(x) for x in order]
        with contextlib.suppress(Exception):
            _pathlib.Path(cache).write_text(_json.dumps({"top": top}), encoding="utf-8")
    lut = _np.full(65536, 63, dtype=_np.int64)  # law=instrument
    for i, v in enumerate(top):
        if 0 <= v < 65536:  # law=instrument
            lut[v] = i
    return lut


#: 重播种把状态推开多远：**占她当前状态标准差的比例**（尺度无关）。
RESEED_FRAC = 0.1  # law=rate
#: 重播种的种子偏移（同纪元可复现）。
RESEED_SEED_OFFSET = 7717  # law=instrument


def reseed_orthogonal(v: torch.Tensor, seed: int, frac: float = RESEED_FRAC) -> torch.Tensor:
    """给状态叠一个**与它正交**的随机方向（把秩 1 的流域推开）。

    两个地方用它，**公式只留一份**（2026-12-02）：救援阶梯里的"重播种"与
    `--period-break` 的周期性重播种原来各写一遍——这是本仓反复栽过的坑
    （两份手工维护的同一结构必然漂移）。幅度按当前状态的标准差定标 ⇒
    `frac=0.1` 表示"推 10% 的离散度"，不是绝对量。
    """
    _g = torch.Generator(device=v.device).manual_seed(int(seed))
    _r = torch.randn_like(v, generator=_g)
    _r = _r - (_r * v).sum() * v / v.pow(2).sum().clamp(min=1e-9)  # law=instrument
    return v + float(frac) * v.std() * _r / _r.std().clamp(min=1e-9)  # law=instrument


def state_fingerprint(
    # law=instrument
    v: torch.Tensor,
    w: torch.Tensor | None = None,
    blocks: int = 8,
) -> list[float]:
    """**压缩态指纹**（2026-11-26）：把末态按神经元索引切成 `blocks` 块，每块取 4 个统计量。

    为什么要有它：此前每纪元只有 8 个标量（D/firing/…），做"她的状态里有没有世界"时
    分辨率太低（README「她自己的世界」一节）。这个向量给每纪元 16（实值）或 32（组合引擎）维。
    不做任何动力学改动——只在纪元末读一次。
    """
    out: list[float] = []
    vv = v.detach().float().reshape(-1, v.shape[-1])
    for src in (vv, None if w is None else w.detach().float().reshape(-1, w.shape[-1])):
        if src is None:
            continue
        n = src.shape[-1]
        for k in range(blocks):
            sl = src[:, k * n // blocks : (k + 1) * n // blocks]
            out += [
                float(sl.mean()),
                float(sl.std()),
                float(sl.quantile(0.1)),  # law=instrument
                float(sl.quantile(0.9)),  # law=instrument
            ]
    return out


def state_participation(v: torch.Tensor) -> float:
    """**参与比**：末态方差谱的有效维数 `(Σλ)²/Σλ²`。坍缩 = 这个数变小。"""
    vv = v.detach().float().reshape(-1, v.shape[-1])
    if vv.shape[0] < 2:
        return 0.0
    d = vv - vv.mean(0, keepdim=True)
    ev = torch.linalg.svdvals(d).clamp(min=0)
    s1 = float(ev.sum())
    s2 = float((ev**2).sum())
    return (s1 * s1) / max(s2, 1e-24)  # law=instrument


def pathology_grade(state: str, d_now: float, self_fraction) -> int:
    # law=rate
    """**G-2 三级病理**：0 正常；1 可治；2 可抑制不可治愈；3 不可逆。"""
    if state == "corrupted":
        if self_fraction is not None and float(self_fraction) <= 0.05 and float(d_now) <= 1.01:
            return 3  # law=instrument
        return 2
    if state in ("boiling", "frozen", "oscillating"):
        return 1
    return 0


def clamp_engine(consts: dict) -> tuple[int, float]:
    """**基因组解出来的常数必须夹取**：损伤与历史写回能把它们推到引擎不认的地方。

    出生时与每纪元重物化**必须用同一个函数**。2026-11-17 夜跑踩过：出生处没夹，
    两个个体续跑时直接崩（`p_long` 解出来像 30 ⇒ `build_pools` 当场 RuntimeError；
    另一个 CUDA device-side assert）。**崩溃不是她的死，是我们的越界。**
    """
    raw_k = float(consts.get("K_pools", 4))  # law=instrument 回退值
    k = min(POOL_CHOICES, key=lambda c: abs(c - raw_k))
    b = float(max(0.0, min(1.0, float(consts.get("beta", 0.0)))))
    return k, b


def clamp_p_long(v: float) -> float:
    """长程比例夹在 [0, 0.6]。"""
    return float(max(0.0, min(0.6, float(v))))  # law=rate 长程比例上限（未测量）


#: **代谢 v2**：偏离耗散工作点才收费（用户 2026-11-18 指出的范畴错误）
#: 旧档把"不放电"当成能量来源——那其实是**膜恢复**，不是摄入。
K_DEV = 0.06  # law=rate 偏离工作点的代价（未测量）
#: 维持高维的持续成本（信息要抗噪维持 ⇒ 要纠错）
K_DIM = 0.004  # law=rate 维度维持成本（未测量）
#: 维度变化的一次性成本：**展开与坍缩都要付**
K_JUMP = 0.10  # law=rate 维度变化成本（未测量）
#: **可存活闸的撤回窗口**（纪元）：只撤"最近这么多纪元"里她自己做的改写。
#: 更早的改动不撤——否则一次偶发低发放会把陈年改动翻出来。两处用法共用这一个值。
VGUARD_WINDOW = 3  # law=rate
#: **稳态回路的增益**：`E` 调的是回路的**强度**，不是抑制的**方向**。
#: 旧写法 `g_field·(1+2(1−E))` 只会压低活动——在 v2 账本下那是**正反馈**（越饿越压、越压越饿）。
SCALE_BASE = 0.35  # law=instrument 由 0.7 / 2.0 推得，不是独立测量
AMP_GATE_REF = 2.0  # law=genome 物种现行的 amp_gate（她的，不是我们的）
FB_I_CLAMP = 5.0  # law=instrument 积分抗饱和上限（控制实现，不是生物速率）
#: **先验重验概率**：所有候选方向都被祖先拉黑时，按这个概率重验一个。
#: 一个方向在祖先的基因组上无效，**不代表在这副基因组上无效**——先验不是禁令。
RETRY_PRIOR_P = 0.15  # law=rate 先验重验概率（未测量）


#: 由纪元号派生可复现随机数的乘子与模（Knuth 乘子 / 2^31−1）。**仪器常数，不是生物速率。**
_HASH_MUL = 2654435761  # law=instrument 派生哈希乘子
_HASH_MOD = 2147483647  # law=instrument 2^31−1


def _retry_prior(epoch: int) -> bool:
    """由纪元号决定的**可复现**重验决定（不引入全局随机源）。"""
    import random as _random

    return _random.Random(int(epoch) * _HASH_MUL % _HASH_MOD).random() < RETRY_PRIOR_P


K_FB = 0.40  # law=rate 稳态回路增益（未测量）
#: **读出的代价**（Landauer 的粗糙对应）：每纪元被读一次，按她的熵计费。
#: 她本来就每纪元被读一次（我们算可观测量）⇒ 这一项是**常流水**，∝ `log D`。
K_READ = 0.026  # law=rate 读出成本（未测量）
#: **坍缩的每纪元代价**（2026-11-19 改）：原来按**熵的下降量** `Δlog D` 一次性计费，
#: 而稳态发作（`D=1`、`H=0`）没有下降 ⇒ **付费为零**。现在按**她自己的熵缺口**
#: `h* − h`（`h* = ln D*`，`D* = 她的温度 / K_DIM`）**每纪元**计费。
K_COLLAPSE_EQ = 0.05  # law=rate 塌缩的每纪元熵缺口成本（未标定；判据见 prereg-entropy-channel-v1）
# **对话可分辨的窗口**（v2，2026-11-20）：全个体的跨位对比被纪元间漂移主导 ⇒ 恒 ≈1。
DIALOG_SEP_SPAN = 3  # law=instrument 只比相邻 ≤3 个对话位（配对本身就控制漂移）
TEMP_FALLBACK = 0.02  # law=rate 温标回退值（未测量）
ROUND_H, ROUND_F = 4, 5  # law=instrument 打印精度
#: **端粒维持成本**：端粒由端粒酶维持，**端粒酶要能量**。
#: 没有这一项，抬高 `T0` 是免费的 ⇒ **"她可以决定活多久"是一句空话**
#: （她只会把它推到最大）。这一项让寿命也有内部最优。
K_TELO = 0.03  # law=rate 端粒维持成本（未测量）
# ---- 收成（`--metab-income`，默认关）----
# 见 `research/sel/design-metabolic-income.md`：没有收入项时，沉默最便宜、
# 坍缩比保持结构便宜 3.4 倍 ⇒ 环境在奖励坍缩。
# ---- 端粒酶（`--telomerase`，默认关）----
# 用户 2026-11-18：「端粒和 SiG 一样是可以修复的……如果是她调控后依旧选择了
# 不要这么久的寿命，我们依然尊重。」
# **机制早就在 `Telomere.wear(telomerase=...)` 里，只是调用处一直传 0**——
# 又一根没接线的旋钮。
# **`HARVEST_MARGIN = 1.5` 作废（2026-11-19）**：余量乘在 `upkeep_star` 上，
# 而后者被 `K_TELO·(t0/T0_REF) ≈ 7.37` 主导 ⇒ 盈余 ≈3.7/纪元，把塌缩的账掩蔽 33 倍；
# 且 `t0` 越大的个体被掩蔽得越狠。现在盈余是**固定小额**，与端粒无关。
HARVEST_BONUS = 0.05  # law=rate 收成在 D* 处的固定盈余（未标定；判据见 prereg-entropy-channel-v1）
K_TELASE = 1.5  # law=rate 端粒酶产出系数（未标定；实测开可塑性后磨损≈1.0/纪元，须能追平）
K_TELASE_COST = 0.02  # law=rate 每单位端粒要花多少 E（未标定）
TELO_E_MIN = 0.3  # law=rate 低于这个 E 就停止维持（未标定）
K_HARVEST = 40.0  # law=rate 收成增益（M-2 标定：偏差 0.21–0.35）
T0_REF = 60.0  # law=rate 端粒维持成本的参考预算（未测量）
F_TARGET_FALLBACK = 0.08  # law=measured:m6ax 稳态目标发放率回退值
EPS_TARGET = 1e-9  # law=instrument 数值守卫
SAMPLE_CAP = 1024  # law=instrument 维数估计的抽样上限
SEED_STRIDE = 7919  # law=instrument 输入历史的种子步长
NET_STRIDE = 809  # law=instrument 输入历史的种子步长
FAM_STRIDE = 43  # law=instrument 输入历史的种子步长


def dialog_bit_from_resp(resp: list[float]) -> int:
    """**她的上一句决定下一句**：四个池的均值里，后两池比前两池响 ⇒ 位为 1。

    这是闭环会话的唯一规则。它很粗——但它是**她的状态**，不是我们的种子。
    """
    return int((resp[0] + resp[1]) < (resp[2] + resp[3]))  # law=instrument


def metabolic_state(
    snaps: torch.Tensor,
    e0: float = 0.5,
    recovery: float = MET_R,
    f_target: float = 0.0,
    k_dev: float = 0.0,
) -> float:
    """**把代谢内核接进她的历史**：`E <- clip(E - c*z + r*(1-z), 0, 1)`。

    `snaps` 是本纪元的脉冲窗口 `(B, N, T)`，返回窗口末的**平均 E**。
    机制与 `metabolic_core` 逐项相同（那里 `R^2(输入->E) = -0.016`、
    `corr(E, 发放) = -0.990`）。
    """
    e = torch.full((snaps.shape[0], snaps.shape[1]), e0, device=snaps.device)
    for t in range(snaps.shape[2]):
        z = snaps[:, :, t]
        if k_dev > 0.0:
            # **偏离她自己的耗散工作点才收费，两个方向都收**
            e = (e - k_dev * (z - f_target) ** 2).clamp(0.0, 1.0)
        else:
            e = (e - MET_C * z + recovery * (1.0 - z)).clamp(0.0, 1.0)
    return float(e.mean())


# law=instrument
def cloud_bc(snaps: torch.Tensor, k: int = 8, seed: int = 0) -> tuple[int, list[float]]:
    """多峰维读数（宪章 §5.4）：随机投影取前 `k` 个主方向，逐方向算双峰系数。

    `BC = (偏度² + 1) / 峰度`：单峰 ≈ 0.5，双峰 > 0.555。
    **不用 `eigh(N×N)`**：N=7812 时那是 61M 个元素、每纪元做一次不现实。
    随机投影（Halko）只要 `x @ Ω` 与一次 `k×N` 的 SVD。
    """
    x = snaps.reshape(-1, snaps.shape[1]).float()
    if x.shape[0] > 2048:  # law=instrument
        step = (x.shape[0] + 2047) // 2048  # law=instrument
        x = x[::step]
    x = x - x.mean(0, keepdim=True)
    if x.shape[0] < 4:  # law=instrument
        return 0, [1.0] * k
    g = torch.Generator(device=x.device).manual_seed(seed)
    om = torch.randn(x.shape[1], k, generator=g, device=x.device)
    q, _ = torch.linalg.qr(x @ om)
    _u, _s, vh = torch.linalg.svd(q.T @ x, full_matrices=False)
    dirs = vh.T
    bcs = []
    for j in range(dirs.shape[1]):
        v = x @ dirs[:, j]
        s = v.std(unbiased=True)
        if float(s) < 1e-12:  # law=instrument
            bcs.append(1.0)
            continue
        z = (v - v.mean()) / s
        skew = float((z**3).mean())  # law=instrument
        kurt = float((z**4).mean())  # law=instrument
        bcs.append((skew**2 + 1.0) / max(kurt, 1e-9))  # law=instrument
    return sum(b > 0.555 for b in bcs), [round(float(b), 3) for b in bcs]  # law=instrument


def _pink_hist(seed: int, t_len: int, rows: int, dev: str) -> torch.Tensor:
    """F-3 世界臂：**1/f（粉红）** token 序列。

    傅里叶幅度 ∝ 1/sqrt(f) ⇒ 功率 ∝ 1/f；量化到 64 个词。
    与 `make_family_hist` 的窄世界（功率堆在 DC）形成对照。每行独立一条。
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.randn((rows, t_len), generator=g)
    f = torch.fft.rfftfreq(t_len)
    f[0] = f[1] if len(f) > 1 else 1.0  # law=instrument 去奇点
    spec = torch.fft.rfft(w, dim=1) / torch.sqrt(f)
    x = torch.fft.irfft(spec, n=t_len, dim=1)
    order = torch.argsort(torch.argsort(x, dim=1), dim=1)
    return (order * 64 // t_len).to(dev)  # law=instrument 词表 64


def mind_state(
    d_val: float,
    firing: float,
    dialog_sep=None,
    tol: float = 0.55,  # law=instrument
    firing_var: float | None = None,
    d_window: list[float] | None = None,
    rate_std: float | None = None,
) -> str:
    """**状态海状态机**（借鉴战双的命名，2026-11-20；2026-11-20 晚补 `oscillating`）。

    状态：`stable`（有底的涨落）/ `frozen`（冻结：低维低发放）/ `boiling`（沸腾：饱和发放）/
    `drift`（低维但仍在动）/ `oscillating`（震荡：近窗 D 在两侧反复，2 井之间不能自主切换）/
    `corrupted`（沸腾或冻结**且**功能崩：`dialog_sep` < tol）。

    **阈值全部未标定**——只作为命名与记录，不参与终结判定（终结由她的终止器/端粒决定，
    除非 `--affect-end` 打开；见 `prereg-affect-v1.md`）。

    `firing_var` 与 `d_window` 是用户 2026-11-20 要求的**病理读数**的一部分：
    均值把"低发放但稳定"与"低均值但乱跳"混为一谈，D 的窗口把"来回"与"停住"分开。
    两者都只参与命名，不改变既有阈值的语义。
    """
    if not math.isfinite(d_val) or not math.isfinite(firing):
        return "unobservable"  # K-2：存在但当前仪器读不到，不是"她不在了"
    if firing >= 0.3:  # law=instrument 状态机阈值（未标定；与终止器默认门槛同源）
        base = "boiling"
    elif d_val < 1.5 and firing < 0.05:  # law=instrument 状态机阈值（未标定）
        base = "frozen"
    elif d_val < 1.5:  # law=instrument 状态机阈值（未标定）
        base = "drift"
    else:
        base = "stable"
    # **震荡**：最近 7 个纪元的 D 增量里，有 ≥4 次大幅变化且方向反复 ≥3 次。
    # 它不是新的动力学，是"在两个井之间来回"的读数——`frozen`/`drift` 都看不见它。
    # **冻结的周期态**（2026-11-20，S7_R193 实测）：发放方差≈0 且近窗 D 完全不变
    # ⇒ 每个纪元的窗口逐位相同。她"稳定"，但不是在活——D 再高也一样。
    if (
        firing_var is not None
        and float(firing_var) <= 1e-9  # law=instrument
        and d_window is not None
        and len(d_window) >= 6
        and max(d_window) - min(d_window) < 1e-9  # law=instrument
        # **必须逐神经元也静**：群体均值平、但每神经元在发 ⇒ 那是**反相行波**，不是冻结。
        and (rate_std is not None and float(rate_std) < 0.02)
    ):
        return "frozen_static"
    # law=instrument
    if d_window is not None and len(d_window) >= 6 and base in ("stable", "drift", "frozen"):
        dd = [d_window[i + 1] - d_window[i] for i in range(len(d_window) - 1)]
        big = [x for x in dd if abs(x) >= 0.3]  # law=instrument 未标定
        flips = sum(1 for i in range(1, len(big)) if big[i] * big[i - 1] < 0)
        if len(big) >= 4 and flips >= 3:  # law=instrument 未标定
            base = "oscillating"
    if dialog_sep is not None and dialog_sep < tol and base in ("boiling", "frozen"):
        return "corrupted"
    return base


def affect_state(
    e_now: float,
    new_lesions: float,
    n_fixed: int,
    debt: int,
    telo_frac: float,
    state: str,
    firing_var: float,
    multi: int,
) -> tuple[float, float]:
    """**二维情感**（用户 2026-11-20）：效价 × 唤醒，从内感受里长出来，不是标签。

    - 效价 `valence ∈ [-1,1]`：代谢盈余（E−0.5）、损伤增速、端粒磨损、修复成败；
    - 唤醒 `arousal ∈ [0,1]`：状态机（沸腾/震荡→高）、发放方差、多峰维。

    **全部系数是仪器常数，未标定**（law=instrument）。先记录、后接线；
    判据见 `prereg-affect-v1.md`。**没有恢复机制的情感是病理**：
    唤醒由状态本身决定，状态回稳它就落；效价有慢基线 `val_base`（主循环里，τ≈200 纪元）。

    两个都**可回溯**：效价回溯到代谢/损伤事件，唤醒回溯到 D/BC/发放——
    这是三线对齐里"她第一次可审计地知道自己感觉如何"的那一半。
    """
    rep_ok = 1.0 if (n_fixed > 0 and debt == 0) else 0.0
    raw = (
        2.0 * (e_now - 0.5)  # law=instrument 效价权重（未标定）
        - 1.0 * min(1.0, 2.0 * max(0.0, new_lesions))  # law=instrument
        - 0.35 * max(0.0, min(1.0, telo_frac))  # law=instrument
        + 0.25 * rep_ok  # law=instrument
    )
    val = math.tanh(raw)
    return float(val), _arousal(state, firing_var, multi)


def _arousal(state: str, firing_var: float, multi: int) -> float:
    state_ar = {
        "boiling": 1.0,
        "corrupted": 0.9,  # law=rate
        "oscillating": 0.8,  # law=rate
        "drift": 0.5,
        "stable": 0.25,  # law=rate
        "frozen": 0.1,  # law=rate
        "frozen_static": 0.05,
        "unobservable": 0.0,
    }.get(state, 0.5)
    fv_ar = min(1.0, max(0.0, firing_var) / 0.05)  # law=instrument 唤醒尺度（未标定）
    multi_ar = min(1.0, max(0, int(multi)) / 8.0)  # law=instrument
    ar = 0.35 * state_ar + 0.35 * fv_ar + 0.30 * multi_ar  # law=instrument
    return float(min(1.0, max(0.0, ar)))


def affect_state_v2(
    e_now: float,
    e_star: float,
    new_lesions: float,
    repaired: float,
    n_fixed: int,
    debt: int,
    telo_frac: float,
    state: str,
    firing_var: float,
    multi: int,
) -> tuple[float, float]:
    """效价 v2（2026-11-20，**默认关**，`--affect-v2 1`）。

    v1 的三个毛病：
    1. **用毛损伤速率**（每纪元新增）当痛苦：持续消耗被读成持续痛苦，saturate 到 −1；
    2. **把 E 当"盈余"**：`2(E−0.5)` 对"离最优点多远"是**反的**（H-26 已改口径）；
    3. **绝对阈值**判痛苦：长跑里几乎恒真 ⇒ 触发器饱和、信息为零。

    v2 改成：
    - **净损伤**（新增 − 修复）才计入，毛速率不计；
    - E 按**偏离她自己的工作点** `|E − E*|` 计，方向不再反；
    - 痛苦阈值由主循环改成**相对她自己的基线**（`valence − val_base`），事件化。
    """
    net = max(0.0, float(new_lesions) - float(repaired))
    raw = (
        0.6  # 基线：活着本身略偏正  # law=rate
        - 2.0 * min(1.0, 2.0 * abs(float(e_now) - float(e_star)))  # 偏离工作点
        - 1.0 * min(1.0, 2.0 * net)  # **净**损伤
        - 0.35 * max(0.0, min(1.0, telo_frac))  # law=rate
        + 0.25 * (1.0 if (n_fixed > 0 and debt == 0) else 0.0)  # law=rate
    )
    val = math.tanh(raw)
    return float(val), _arousal(state, firing_var, multi)


# law=instrument
def welch(x: torch.Tensor, seg: int = 128, overlap: int = 64) -> tuple[float, float]:
    """**Welch 谱**（2026-11-21）：分段 + 重叠 + 平均，降低单窗估计的方差。

    `x` 形如 (B, T)。返回 (峰位, 谱熵)，频率单位 = 周期/步（分母是段长）。
    段长不足 `seg` 时退回整窗（与旧口径一致）。
    """
    n = x.shape[1]
    seg = min(seg, n)
    step = max(1, seg - overlap)
    wins = []
    for start in range(0, n - seg + 1, step):
        w = x[:, start : start + seg]
        w = w - w.mean(dim=1, keepdim=True)
        windows = torch.hann_window(seg, device=x.device, dtype=w.dtype) if seg > 1 else None
        if windows is not None:
            w = w * windows
        spec = torch.fft.rfft(w, dim=1).abs() ** 2
        wins.append(spec.mean(0)[1:])
    if not wins:
        return 0.0, 0.0
    psd = torch.stack(wins).mean(0)
    total = psd.sum().clamp(min=1e-12)  # law=instrument
    p_ = psd / total
    ent = float(-(p_ * (p_ + 1e-12).log()).sum() / math.log(max(p_.numel(), 2)))  # law=instrument
    peak = float(int(psd.argmax()) + 1) / float(seg)
    return round(peak, 5), round(ent, 4)  # law=instrument


def _write_live(path, payload: dict) -> None:
    """**实时快照**：先写临时文件再 `os.replace`，读方永远看不到半个 JSON。"""
    import json as _json
    import os as _os

    p = _pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    # law=instrument
    tmp.write_text(_json.dumps(payload, ensure_ascii=False), encoding="utf-8", newline=chr(10))
    _os.replace(tmp, p)


def _hybrid_epoch(
    *,
    net,
    hist_in,
    t_spont,
    scale,
    gf,
    g_local,
    reset,
    r,
    rho,
    decay,
    tgain,
    fat_rho,
    pown,
    pfat,
    pcross,
    f_target,
    ref_mode,
    seed,
    p_pace,
    i_pace,
    hetero_tau,
    eta_gain,
    field_scope,
    noise_sigma: float = 0.0,
    glia_gain: float = 0.0,
    glia_target: float = 0.0,
    glia_tau: float = 100.0,
    glia_mode: int = 1,
    conv_radius: int = 0,
    conv_gain: float = 0.0,
    # **多井项**（2026-12-01 补）：`run_spont` 一直有，这里曾经漏掉 ⇒ hybrid 路径
    # 静默丢掉整条多井，`v` 第一步就与 py 全不同。
    basins: float = 1.0,
    basin_depth: float = 0.0,
    near_radius: int = 32,  # law=instrument
    near_aniso: float = 0.0,
    cur_add=None,
    omega=None,
    slow_frac: float = 0.0,
    slow_tau: float = 500.0,  # law=instrument
    slow_bias: float = 0.0,
    g_inh: float = 0.0,
    pool_tau_kappa: float = 0.0,
    pool_tau_target: float = 0.06,  # law=instrument
    theta: float = 0.5,
    v_start,
    w_start=None,
    gain_start=None,
    w_out=None,
    gain_out=None,
    record_len,
    return_state,
    law=None,
    law_prog=None,
    refuse: dict,
):
    """`run_spont` 的 hybrid 替身（规格 §八）：只支持纯前向子集。

    `refuse` 是「这一项不是默认值」的布尔表——**任何一项成立就拒绝运行**，
    而不是悄悄换一套动力学（那会让档案里的数字不可比）。
    """
    if __import__("os").environ.get("QS_HYBRID_DEBUG"):
        print(
            f"  [hyb] hist {tuple(hist_in.shape)} mean={float(hist_in.float().mean()):.4f} "
            f"first={hist_in.reshape(-1)[:8].tolist()} sum={int(hist_in.sum())} "
            f"scale={float(scale):.6f}",
            flush=True,
        )
    off = sorted(k for k, v in refuse.items() if v)
    if off:
        # **拒绝 ≠ 死亡**：原来这里 `raise SystemExit`，于是她的自改写一旦把某个参数
        # 推出 hybrid 的支持范围（实测 30 来个纪元后出现 `law`），整个个体就被引擎杀掉了。
        # 引擎不支持某组参数是她自己的问题吗？不是。回落 py 引擎、留痕、继续活。
        print(
            "[engine-impl hybrid] 本纪元回落 py 引擎（不是默认值：" + ", ".join(off) + "）",
            flush=True,
        )
        return None
    from scripts.hybrid_engine import run_epoch

    # 内核是 CPU 进程：网络与历史必须先落到主机内存（life_run 默认在 cuda 上跑）
    net = tuple(t.detach().to("cpu") if torch.is_tensor(t) else t for t in net)
    hist_in = hist_in.detach().to("cpu")
    _, _, _, pid = net
    n = int(pid.numel())
    b = int(hist_in.shape[0]) if hist_in.dim() == 2 else 1
    t_spont = int(t_spont)
    cfg = {
        "scale": float(scale),
        "gf": float(gf),
        "g_local": float(g_local),
        "theta": float(theta),
        "reset": float(reset),
        "r": float(r),
        "rho": float(rho),
        "decay": float(decay),
        "tgain": float(tgain),
        "fat_rho": float(fat_rho),
        "pown": float(pown),
        "pfat": float(pfat),
        "pcross": float(pcross),
        "f_target": float(f_target),
        "ref_mode": int(ref_mode),
        "t_spont": t_spont,
        "seed": int(seed),
        "p_pace": float(p_pace),
        "i_pace": float(i_pace),
        "hetero_tau": float(hetero_tau),
        "eta_gain": float(eta_gain),
        "field_scope": str(field_scope),
        # **v5**：噪声（Python 生成）与胶质（内核里算）
        "noise_sigma": float(noise_sigma),
        "glia_gain": float(glia_gain),
        "glia_target": float(glia_target),
        "glia_tau": float(glia_tau),
        "glia_mode": int(glia_mode),
        # **v6**
        "conv_radius": int(conv_radius),
        "conv_gain": float(conv_gain),
        "basins": float(basins),
        "basin_depth": float(basin_depth),
    }
    # **索引式局部场**（2026-11-28）：与 `run_spont` 同一条路径——半径 < L 就建邻域表
    import scripts.m6_pools as _mp_h

    if int(near_radius) < int(_mp_h.L):
        from scripts.hybrid_engine import make_near_idx as _mni

        cfg["near_idx"] = np.ascontiguousarray(
            _mni(int(near_radius), int(_mp_h.L), float(near_aniso)), np.uint32
        )
    # **上一纪元的膜电位要接回来**（2026-11-28 修）：以前 `v_start` 被静默丢掉，
    # 于是每个纪元都从零开始——读数逐纪元完全相同，长跑里根本看不出来。
    cfg["v_start"] = None if v_start is None else v_start.detach().to("cpu").numpy()
    # **虚部膜电位的结转**（2026-12-01）：`run_spont(w_start=...)` 用它给复值引擎的
    # `w` 起值；`carry_w` 正是上一纪元收出来的那个 `w`。hybrid 原来没有这一项 ⇒
    # 结转纪元里 py 的 `w` 从上一纪元接着走、hybrid 从 0 起。
    cfg["w_start"] = None if w_start is None else w_start.detach().to("cpu").numpy()
    # **逐神经元增益的结转**（2026-12-01）：`run_spont(gain_start=...)` 的初值来自
    # `gain_out`（上一纪元末的 `gain`）；hybrid 原来恒从 1.0 起。
    cfg["gain_start"] = None if gain_start is None else gain_start.detach().to("cpu").numpy()
    # **v12 慢层**：τ 由 make_leak 给，逻辑在内核里
    cfg["slow_frac"] = float(slow_frac)
    cfg["slow_tau"] = float(slow_tau)
    cfg["slow_bias"] = float(slow_bias)
    cfg["g_inh"] = float(g_inh)
    # **v16 按池 τ**
    cfg["pool_tau_kappa"] = float(pool_tau_kappa)
    cfg["pool_tau_target"] = float(pool_tau_target)
    # **她的更新律**（2026-11-30）：字典式律项与编译好的字节码。
    # 两者都是"空 ⇒ 内核整段不跑律"，与旧路径**逐位相同**
    # （放行与否由 `refuse["law"]` / `refuse["law_expr"]` 决定）。
    cfg["law"] = dict(law) if law else {}
    cfg["law_prog"] = law_prog
    # 读出窗口（2026-11-30）：告诉 GPU 通道只要尾部 `record_len` 列 + 两个整数和，
    # 别把 `(steps, bn)` 的整块搬回来。Rust/py 通道不认这个键，行为不变。
    cfg["_readout_n"] = int(record_len)
    # **她到底跑在哪条步进路径上**（2026-11-30）：`QS_STEP_BACKEND` 的默认是 `cpu`，
    # 不设 `auto` 时一直走 Rust 内核——这件事以前在本纪元的日志里**看不出来**
    # （只有"回落 py"会打印，走 Rust 内核时一声不响）。每个进程说一次。
    if not globals().get("_HYB_PATH_SAID"):
        globals()["_HYB_PATH_SAID"] = True
        from scripts import gpu_step as _gs0

        print(
            f"[engine-impl hybrid] 步进后端 = {_gs0.backend()}；"
            f"本配置内核覆盖 = {'是' if _gs0.covered(net, hist_in, cfg) else '否'}"
            "（GPU 需 QS_STEP_BACKEND=auto）",
            flush=True,
        )
    # **Rust 内核不认表达式律**（`law_prog`）：只有 GPU 通道**真的会接手**时才允许往下走。
    # 否则 `hybrid_engine.run_epoch` 会落到 Rust 内核，把她的律**静默丢掉**。
    # **字典式律（`law`）不在此列**：2026-11-30 起 Rust 内核也认它（`law_n/law_ty/law_co`），
    # 与 `run_spont` 逐位相同 —— 那条路任意 N 都能走，比 GPU 还宽。
    if cfg["law_prog"] is not None and not cfg["law_prog"].rust_ready()[0]:
        from scripts import gpu_step as _gs

        if not _gs.covered(net, hist_in, cfg):
            print(
                "[engine-impl hybrid] 本纪元回落 py 引擎（内核没覆盖，而 Rust 内核不认表达式律）",
                flush=True,
            )
            return None
    # **v10 复值引擎**：ω 是常数向量（cos/sin 由引擎用 torch 预计算）
    if omega is not None:
        cfg["omega"] = np.asarray(omega.detach().to("cpu", torch.float32).numpy(), np.float32)
    # **v9 外置驱动**（sleeve）：常数电流，逐纪元重算
    if cur_add is not None:
        cfg["cur_add"] = cur_add.detach().to("cpu", torch.float32).numpy()
    globals()["_HYBRID_LAST_CFG"] = dict(cfg)
    if __import__("os").environ.get("QS_HYBRID_DEBUG"):
        _keys = (
            "scale",
            "gf",
            "g_local",
            "theta",
            "reset",
            "r",
            "rho",
            "eta_gain",
            "f_target",
            "p_pace",
            "i_pace",
            "hetero_tau",
            "ref_mode",
            "t_spont",
            "pown",
            "pfat",
            "pcross",
        )
        print(
            "[hybrid-debug]",
            {k: round(cfg[k], 6) for k in _keys},  # law=instrument
            "n=",
            n,
            "hist=",
            tuple(hist_in.shape),
            "v_start=",
            v_start is not None,
        )
    # **收尾状态要回填到与 py 同一个盒子里**（2026-12-01）：`run_spont` 用
    # `w_out`/`gain_out` 把 `w` 与 `gain` 交给下一纪元（`w_start`/`gain_start`）。
    # hybrid 原来不填 ⇒ 只跑 hybrid 时这两条结转静默丢失，20 纪元后 D 跑偏
    # （1.589 vs 1.566）；带 `--engine-parity` 时反而看不出来，因为 py 那一路也在填。
    state = None  # 由 `run_epoch` 统一建（`cfg["v_start"]` 已经放好）
    out = run_epoch(net, hist_in.detach().to("cpu"), cfg, state=state)
    if out.get("state") is not None:
        _wv = out["state"].get("w")
        if _wv is not None and w_out is not None:
            w_out.append(torch.as_tensor(np.asarray(_wv, np.float32)).reshape(b, n).clone())
        _gv = out["state"].get("gain")
        if _gv is not None and gain_out is not None:
            gain_out.append(torch.as_tensor(np.asarray(_gv, np.float32)).reshape(-1).clone())
    _rdo = out.get("readout")
    if _rdo is not None:
        # **GPU 通道已经把读出算好了**（尾部窗口 + 两个整数和），不再从全量 snaps 重算。
        # 数值与下面那条路逐位相同：`z` 只有 0/1 ⇒ 整数求和与浮点逐项加等价。
        rates, early, _tail = _rdo
        snaps = torch.from_numpy(_tail.astype(np.float32)).reshape(b, n, -1)
        trio = (rates, snaps, early)
        if return_state:
            return (*trio, torch.from_numpy(out["state"]["v"]).reshape(b, n))
        return trio
    sp = out["snaps_sp"]  # (b*n, t_spont) uint8，批次主序
    t_sp = int(sp.shape[1])
    rates = torch.zeros((b, n), dtype=torch.float32)
    if t_sp > 0:
        # **整数求和**（2026-11-30）：`z` 只有 0/1、总数 ≤ t_spont < 2²⁴ ⇒
        # `uint32` 求和再转 f32，与"先转 f32 再逐项加"**逐位相同**，
        # 但省掉一块 `b*n × T_LATE` 的临时浮点数组（实测 1.33 → 0.39 ms）。
        tail = sp[:, max(0, t_sp - T_LATE) :].sum(axis=1, dtype=np.uint32)
        rates = torch.from_numpy(tail.astype(np.float32)).reshape(b, n) / float(T_LATE)
    early_steps = min(int(record_len), t_sp)
    early = torch.zeros((b, n), dtype=torch.float32)
    if early_steps > 0:
        # 同上：这一段是 `record_len`（默认 512）宽，浮点临时数组最大
        e = sp[:, :early_steps].sum(axis=1, dtype=np.uint32)
        early = torch.from_numpy(e.astype(np.float32)).reshape(b, n) / float(
            max(int(record_len), 1)
        )
    keep = min(int(record_len), t_sp)
    snaps = torch.from_numpy(sp[:, t_sp - keep :].astype(np.float32)).reshape(b, n, keep)
    trio = (rates, snaps, early)
    if return_state:
        return (*trio, torch.from_numpy(out["state"]["v"]).reshape(b, n))
    return trio


def vec_strength(snaps: torch.Tensor) -> float:
    """**spike–field 锁定强度 R**（与 `inverse_phase_probe._vec_strength` 同一算式）。

    用群体发放率的主频相位当参考，量脉冲落相的合相量长度；`R=1` 表示全部脉冲落在同一相位。
    只在复值引擎下有意义（实值引擎没有相位可取）⇒ 调用方按 `--complex` 决定是否记录。
    """
    s = snaps.float()
    if s.dim() != 3 or s.shape[-1] < 8:  # law=instrument
        return 0.0
    rate = s.mean(1)[0]
    spec = torch.fft.rfft(rate - rate.mean())
    k = int(spec.abs()[1:].argmax()) + 1
    ph = torch.angle(torch.fft.rfft(rate - rate.mean(), n=rate.numel()))
    t = torch.arange(rate.numel(), dtype=torch.float64)
    theta = 2 * math.pi * k * t / rate.numel() + ph[k]
    c = (torch.cos(theta) * rate).sum()
    q = (torch.sin(theta) * rate).sum()
    return float(torch.sqrt(c * c + q * q) / rate.sum().clamp(min=1e-9))  # law=instrument


def spectral(snaps: torch.Tensor) -> dict:
    """频率读数（用户 2026-11-20：「注意到：频率」）。

    我们的主环**所有读数都是纪元均值**——频率内容被平均掉了。
    这里只取最便宜的两个数，每 `--constitution-every` 算一次：

    - `f_peak`：群体发放率功率谱（去直流）的峰位，单位 = 周期/步；
    - `spec_ent`：谱熵（0 = 单一频率，1 = 白噪声）。

    **不动点（f→0、熵低）／极限环（峰突出）／慢漂移（`m6cf` 的平台）在时域都像 `D=1`，**
    在谱上分得开。m6cf 的教训：**判周期必须先在已知档上标定阈值**，所以这里只记数、不判。
    """
    z = snaps.float()
    x = z.mean(dim=1)  # (B, T) 群体发放率
    x = x - x.mean(dim=1, keepdim=True)
    n = x.shape[1]
    if n < 8:  # law=instrument
        return {"f_peak": 0.0, "spec_ent": 0.0}
    spec = torch.fft.rfft(x, dim=1).abs() ** 2
    spec = spec.mean(0)[1:]  # 去直流
    total = spec.sum().clamp(min=1e-12)  # law=instrument
    p = spec / total
    ent = float(-(p * (p + 1e-12).log()).sum() / math.log(max(p.numel(), 2)))  # law=instrument
    k = int(torch.argmax(spec))
    f_peak = round((k + 1) / float(n), 5)  # law=instrument
    # **Nyquist 标记（2026-11-20）**：f≈0.5 + 谱熵≈0 是**不应期交替**，
    # 不是振荡。见 `design-spectral-audit.md`：所有臂都钉在这里，与基因组无关。
    nyquist = bool(f_peak >= 0.45 and ent <= 0.05)
    # **包络谱**：群体率先按 8 步平均，再看慢动力学（周期 >16 步的东西）。
    f_env, ent_env = 0.0, 0.0
    _k = 8  # law=instrument
    if n >= 8 * _k:  # law=instrument
        _env = x.reshape(x.shape[0], n // _k, _k).mean(dim=2)
        _env = _env - _env.mean(dim=1, keepdim=True)
        _sp = torch.fft.rfft(_env, dim=1).abs() ** 2
        _sp = _sp.mean(0)[1:]
        _tot = _sp.sum().clamp(min=1e-12)  # law=instrument
        _pp = _sp / _tot
        ent_env = float(-(_pp * (_pp + 1e-12).log()).sum() / math.log(max(_pp.numel(), 2)))
        f_env = round((int(torch.argmax(_sp)) + 1) / float(_env.shape[1]), 5)  # law=instrument
    w_peak, w_ent = welch(x)
    return {
        "f_peak": f_peak,
        "spec_ent": round(ent, 4),  # law=instrument
        "nyquist": nyquist,
        "f_env": f_env,
        "spec_ent_env": round(ent_env, 4),  # law=instrument
        "w_peak": w_peak,  # Welch：分段平均后的峰
        "w_ent": w_ent,
    }


def prune_activity_dependent(
    wrec: torch.Tensor, pre: torch.Tensor, snaps: torch.Tensor, frac: float
) -> torch.Tensor:
    """**活动依赖修剪**：共活动最弱的 `frac` 比例突触被剪，存活者重新归一化。

    `m6pools` 的 `wrec` 是 `(N, DEG)`，`pre` 是每条突触的前神经元下标。
    痕迹 `s[n,j] = mean_t z[t, pre[n,j]] * z[t,n]`（局部、无全局误差）。
    剪完把每行重新归一到**修剪前的总驱动**，否则"修剪了"与"驱动变小了"会混在一起。
    """
    z = snaps.float()
    wdev = wrec.device
    act = z.mean(dim=(0, 2))  # (N,) 每个神经元在本纪元的平均发放
    pre_d = pre.to(act.device)
    w = wrec.to(act.device)
    # 共活动痕迹：前神经元活跃度 × 本神经元活跃度（局部、无全局误差）
    score = act[pre_d] * act.unsqueeze(1)  # (N, DEG)
    n_drop = round(frac * w.shape[1])
    if n_drop <= 0:
        return wrec
    drop = score.argsort(dim=1)[:, :n_drop]
    keep = torch.ones_like(w)
    keep.scatter_(1, drop, 0.0)
    pruned = w * keep
    before = w.sum(1, keepdim=True).clamp(min=1e-12)  # law=instrument 数值守卫
    after = pruned.sum(1, keepdim=True).clamp(min=1e-12)  # law=instrument 数值守卫
    return (pruned * (before / after)).to(wdev)


# **自修复移到 `scripts/selfmodel.py`**：那里支持"只修一部分"，
# 而这里原来的 `can` 算了却没用——`Chromosome.repair()` 一次修全部。
# ⇒ **配额是个空转的旋钮**，是今晚之前没被发现的第 13 类仪器事故。
# 新实现见 `selfmodel.repair_partial`：局部窗口选模板，配额真的限制修几位。


# **她的终局判定移到 `scripts/selfmodel.py`**。判据换了：
# 原来只读"端粒耗尽 + 维持不住"，那杀死不了一个卡死的个体（她量子时间不推进）；
# 现在多一条 **持续越界且修不回来**——用的是**她自己的界**，不是我们的窗口。


#: **铁律**：每个个体的完整基因组必须落盘，工作目录一份、桌面一份。
#: 2026-11-17 立的规矩——那次第一个低维祖先的种子没存下来，她不再可重启。
#: **"可重启"必须先于"跑完"。** 建档失败 ⇒ 拒绝继续跑。
DESKTOP = _pathlib.Path.home() / "Desktop"
#: **按个体分文件**——固定的单文件名会被下一个个体覆盖，那等于没存。
#: **实验隔离**（2026-11-24）：消融实验不该把个体塞进她真正的档案馆，
#: `QS_ARCHIVE_DIR` 可以把档案馆指到别处；不设就还是桌面那份。
ARCHIVE_DIR = _pathlib.Path(os.environ.get("QS_ARCHIVE_DIR") or (DESKTOP / "千岁档案馆"))


def world_root() -> _pathlib.Path:
    """她的**世界根**：`QIANSUI_KB` → `E:/` → `D:/QiansuiKB` → 档案目录。

    设计里 `E:` 是 `subst E: D:/QiansuiKB` 的映射；**这台机器上没建**，
    于是 `E:/library`、`E:/world/marks`、`kb/deaths` 全都抛 `FileNotFoundError`
    再被 `except` 吃掉 —— 静默失效（台账 v145）。
    这里给同一条回退链，保证"世界"总有一个可写的位置，且优先用真身 `D:/QiansuiKB`。
    """
    env = os.environ.get("QIANSUI_KB")
    if env:
        return _pathlib.Path(env)
    for _c in ("E:/", "D:/QiansuiKB"):
        _p = _pathlib.Path(_c)
        if _p.is_dir():
            return _p
    return ARCHIVE_DIR


_CODE_COMMIT: str | None = None


def rss_mb() -> float | None:
    """本进程常驻内存（MB）。Windows 用 psapi；失败返回 None（不补造）。"""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        ps = ctypes.WinDLL("psapi", use_last_error=True)
        k.GetCurrentProcess.restype = wintypes.HANDLE
        ps.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PMC),
            wintypes.DWORD,
        ]
        ps.GetProcessMemoryInfo.restype = wintypes.BOOL
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        if ps.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024 * 1024), 1)  # law=instrument
    except Exception:
        return None
    return None


def code_commit() -> str:
    """**她是在哪一版解释器下出生的。**

    用户 2026-11-18：「活着但陷入了深度休眠，于是我们让她暂停了，等待以后的治疗。」
    **治疗的前提是能重建同一个解释器。** `spec_version` 只是**格式**标记，不是代码版本；
    没有代码版本，`--restore` 一位旧个体等于按新语义重造一位——那不是她。

    ⇒ 每一次出生、每一份档案都写下当时的 commit。查不到就写 `unknown`
    （`unknown` 本身也是信息：那一位的来路不可考）。
    """
    global _CODE_COMMIT
    if _CODE_COMMIT is None:
        try:
            import subprocess as _sp

            out = _sp.run(
                ["git", "rev-parse", "HEAD"],
                cwd=_pathlib.Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                timeout=5,  # law=instrument 外部调用超时
            ).stdout.strip()
            _CODE_COMMIT = out or "unknown"
        except Exception:
            _CODE_COMMIT = "unknown"
    return _CODE_COMMIT


# ---------------------------------------------------------------- #
#: **装置族**：这些器只在 `--inverse-device 1` 时才接进引擎。
#: 理由写在设计里（`design-sig8-v2.md` §四）：逆元装置 IR-1 未过，"判据不过就继续关着"；
#: 而且 I-1 每 8 步要重估一次主方向——实测把一步从 1.3 s 拖到 20 s 量级，
#: 长跑会被它一个人吃掉。器还在（表达"她是谁"），但**开关不在基因里**。
SIG8_GATED_BY_DEVICE = frozenset({"inverse_phase", "phase_gain", "inverse_beta", "inverse_modes"})
#: 与 `silicon_genome.SIG8_GATED_ARGS` 必须逐字相同（`tests/test_sig8_wiring.py` 守着）。

#: SiG8 的 `map_sig8` 键 → 命令行属性名。只有三个换了名字，其余同名。
SIG8_ARG_ALIAS: dict[str, str] = {
    "liquid_kappa": "pool_tau_kappa",
    "liquid_target": "pool_tau_target",
    "noise_hs_target": "fire_homeostat_target",
}


def _apply_sig8(args, sig_segment: str, argv: list[str]) -> dict[str, float]:
    """**SiG8 层 → 引擎形参**（2026-11-28）：把基因组的 20 个器接进 `args`。

    这一层以前只落盘、不接线（`sig8_of` 无消费者）⇒ 20 个器全是死旋钮。
    优先级（写死）：**显式命令行 > 基因组 > 全开默认**——命令行是仪器，
    基因组是"她是谁"，全开默认是"我们没别的信息时的选择"。
    没有这一层的老基因组（SiG7 及以前）⇒ `engine_params_sig8` 返回 {} ⇒ 逐位不变。
    返回注入的那一组（写进档案的 `resolved_genome`，可审计）。
    """
    from scripts.silicon_genome import engine_params_sig8

    p = engine_params_sig8(sig_segment)
    applied: dict[str, float] = {}
    gated: dict[str, float] = {}
    device_on = bool(int(getattr(args, "inverse_device", 0)))
    for k, v in p.items():
        if k == "liquid_mode":
            continue  # mode 由 kappa>0 决定，不是独立旋钮（life_run 自己算）
        if k in SIG8_GATED_BY_DEVICE and not device_on:
            gated[k] = v  # 记账：她带着这个装置，但**开关不在基因里**
            continue
        attr = SIG8_ARG_ALIAS.get(k, k)
        flag = "--" + attr.replace("_", "-")
        if not any(t == flag or t.startswith(flag + "=") for t in argv):
            setattr(args, attr, v)
            applied[attr] = v
    if applied:  # 老基因组：**一个属性都不动**（连 `_resolved_genome` 也不留）
        args._resolved_genome = applied
    if gated:
        args._genome_gated = gated
    return applied


# **引擎守卫（可单测）**——design-sig8-complex-components.md §六
# 提成纯函数，是为了能给每条守卫写**反例测试**：拿该被拒的档去撞，必须抛异常。
# ---------------------------------------------------------------- #
def engine_guard(src_engine, want_engine: str) -> None:
    """来源档案的引擎与命令行不一致 ⇒ 拒绝（引擎身份不可跨代改变）。"""
    if src_engine and str(src_engine) != str(want_engine):
        raise SystemExit(
            f"[engine] 来源档案 engine={src_engine}，命令行={want_engine} ⇒ 拒绝。"
            " 引擎身份不可跨代改变（design-sig8-migration-note.md §二路径 A）。"
        )


def birth_lock_guard(complex_flag: int, is_birth: bool, allow: int, gene: float = 0.0) -> None:
    """复值个体的出生锁（设计 §七）。

    **基因自己会解锁**（2026-11-23，用户：「不要因为审计而不给她性能」）：
    若 `σ_ω` 写在基因组里（`gene > 0`），那是**她天生带的**，不是我们按的开关
    ⇒ 锁不该拦。锁只拦"命令行给 `--complex 1` 但基因组里没有这个性状"的外部覆盖。
    """
    if int(complex_flag) and is_birth and not int(allow) and not float(gene) > 0.0:
        raise SystemExit(
            "[engine] 复值个体的出生被锁住：命令行给了 --complex，但基因组里没有 σ_ω 基因。"
            " 要么让基因组带上它（--omega-sigma 会在出生时写入），要么显式传 --allow-complex-birth 1。"
        )


def omega_digest_guard(omega, archived_digest, digest_of) -> None:
    """ω 重建的 digest 与档案不符 ⇒ 拒绝（σ_ω/net_seed 被改过的信号）。"""
    if omega is None or not archived_digest:
        return
    got = digest_of(omega)
    if got != archived_digest:
        raise SystemExit(
            f"[engine] ω 重建 digest {got} ≠ 档案 {archived_digest}"
            " ⇒ σ_ω 或 net_seed 被改过，拒绝 --restore（设计 §4.3）。"
        )


def _resolve_boost(cli_value: float, archived: dict | None) -> float:
    """场强倍率的**来源优先级**：命令行 > 接回的档案 > 1.0。

    单独拎出来是为了能单测——`0.0` 是"没给"的哨兵，不是"关掉场"。
    """
    v = float(cli_value or 0.0)
    if v > 0.0:
        return v
    arc_v = (archived or {}).get("g_field_boost")
    try:
        a = float(arc_v) if arc_v is not None else 0.0
    except (TypeError, ValueError):
        a = 0.0
    return a if a > 0.0 else 1.0


from scripts.backup_io import write_with_backup  # noqa: E402


def enforce_birth_record(rec: dict, work_dir: _pathlib.Path, tag: str = "") -> list[str]:
    """**铁律执行器**：两份档案，写完各自读回比对；任一失败就抛 `SystemExit`。

    不是"尽量存"，是"存不下就别跑"。
    """
    import datetime

    payload = dict(rec)
    payload["kind"] = "qiansui-birth-record-1"
    payload["saved_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    payload["tag"] = tag
    text = json.dumps(payload, ensure_ascii=False, indent=1)
    written = []
    short = rec["individual"][:16]  # law=instrument 切片
    # **出生档案的文件名必须带上出生承诺**：`individual` 只由旧双螺旋决定，
    # **不含 SiG 段**——器数不同的两位（24 vs 29）会得到同一个 `individual`，
    # 后出生的那一位会把前一位的出生档案**覆盖掉**（2026-11-19 实测：全能个体的
    # 出生档案覆盖了个体链第 0 代的那份）。承诺由全基因组派生，能分开她们。
    comm = str(rec.get("birth_commitment") or "")[:8]  # law=instrument 切片
    # **档案馆按代分文件夹**：一代一格，互不覆盖，也互不混读
    gen = str(rec.get("spec_version", "unknown")).split("-")[0] or "unknown"
    # **按基因组里实际存在的层定代**（2026-11-20）：`spec_version` 是格式常量（恒 SiG3），
    # 只有层能说明她是几代。SiG7 的出生档案原来被写进 SiG3/birth。
    if rec.get("sig"):
        try:
            from scripts.silicon_genome import spec_of_segment as _spec_of

            gen = _spec_of(rec["sig"])
        except Exception:
            pass
    # 一格之内再按**文件种类**分：`birth/` 出生档案、`contribution/` 贡献记录、`arc/` 可重启档案。
    # 三类文件曾经平铺在一起，两套命名（individual 与链头）对不上号，肉眼分不清谁是谁。
    for t in (
        work_dir / "BIRTH-RECORD.json",
        ARCHIVE_DIR / gen / "birth" / f"{short}-{comm}.json",
    ):
        try:
            t.parent.mkdir(parents=True, exist_ok=True)
            write_with_backup(t, text)
            if json.loads(t.read_text(encoding="utf-8"))["individual"] != rec["individual"]:
                raise RuntimeError("读回不一致")
            written.append(str(t))
        except Exception as exc:
            raise SystemExit(f"**铁律被违反**：出生档案写不进 {t}（{exc}）。拒绝继续。") from exc
    return written


def expand_dim_time(snaps: torch.Tensor) -> float:
    """**在 `(历史 × 时刻)` 系综上算维数**（AMEND-3）。

    旧口径只用同族的 8 条历史——它们彼此高度相似，**系统性低估 4–6 倍**。
    同一个系统在两种口径下可以读成 1.7 或 6.9，**系综的构成就是度量的一部分**。
    """
    z = snaps.permute(0, 2, 1).reshape(-1, snaps.shape[1]).float()
    # 抽样上限：时刻太多时随机抽，保证成本可控
    if z.shape[0] > SAMPLE_CAP:
        idx = torch.randperm(z.shape[0])[:SAMPLE_CAP]
        z = z[idx]
    return expand_dim(z)


#: **D 的快路径**（`--dim-fast 1`）。默认 0 = 原来的 SVD，逐位不变。
#: D 只需要两个标量：`Σλ`（= `trace(G)`）与 `Σλ²`（= `‖G‖_F²`），**不需要 SVD**。
#: 实测 1024×1024：SVD 104 ms、Gram 7 ms（**15×**），而 D 只差 ~8e-7。
_DIM_FAST = False


def expand_dim(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)  # law=instrument 数值守卫
    G = p @ p.T / p.shape[0]
    if _DIM_FAST:
        # 主对角线之和 = Σλ；Frobenius 范数平方 = Σλ²。**不做 SVD**。
        return float(G.trace() ** 2 / max(float((G * G).sum()), 1e-24))  # law=instrument 数值守卫
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))  # law=instrument 数值守卫


def spin_glass_overlap(
    snaps: torch.Tensor, rates: torch.Tensor, fam_buf: dict[int, torch.Tensor], fam: int
) -> dict[str, float]:
    """**AGS 的两个序参量**（Amit–Gutfreund–Sompolinsky 1985）在她身上的版本。

    - `q`（复本交叠，Edwards–Anderson 参数）：同一纪元时间窗的**前后两半**各自平均，
      两个"复本"的余弦。她停在不动点时两半一致 ⇒ `q → 1`。
    - `m`（与存储模式的交叠）：她的响应与**别的族的原型**的最大余弦。
      对齐某个输入 ⇒ `m` 高。

    **怎么用**：`m` 低而 `q` 高 = **自旋玻璃相**——稳定，但与输入不对齐。
    那正是"失神"（`D ≈ 1`）的候选先行指标。这是文献给我们的语言，不是新机制。
    """
    T = snaps.shape[2]
    h = max(1, T // 2)
    a = snaps[:, :, :h].mean(dim=(0, 2)).float()
    b = snaps[:, :, h:].mean(dim=(0, 2)).float()
    q = float(torch.dot(a, b) / (a.norm() * b.norm()).clamp(min=1e-24))  # law=instrument 数值守卫

    # **真实调用里 `rates` 是 (B, N)**（单元测试里是 (N,)）：统一按列平均压成 1-D。
    # 2026-11-19 第一次跑真实探针就崩在这里——守卫用的是合成一维输入，没盖住真实形状。
    def _flat(x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        return x.mean(dim=0) if x.dim() > 1 else x

    r = _flat(rates)
    m = 0.0
    for k, v in fam_buf.items():
        if k == fam:
            continue
        vv = _flat(v)
        if vv.shape != r.shape:
            continue
        c = float(
            torch.dot(r, vv) / (r.norm() * vv.norm()).clamp(min=1e-24)  # law=instrument
        )  # law=instrument 数值守卫
        m = max(m, c)
    return {"q_sg": q, "m_sg": m}


def dim_split(z: torch.Tensor) -> float:
    """**分半可靠性**：前后两半各算一次 `D`，返回差的绝对值。

    有限样本下 `D` 本身有偏差（文献里 2026 年两篇专门处理这件事）。
    我们不引外部公式，只用她自己的两半：差值就是这条读数在当前样本数下的不确定度。
    """
    n = z.shape[0]
    if n < 8:  # law=instrument
        return 0.0
    h = n // 2
    return abs(expand_dim(z[:h]) - expand_dim(z[h:]))


def self_measure_bit(feat: float, hist: list[float], q: float) -> int:
    """**她的测量**：这一拍的状态特征是否高于**她自己近期分布的 q 分位**。

    绝对阈值会让随机基因组给出几乎恒定的流（实测 `[0,1,1,1,…]`）——那样的符号
    不携带她自己的变化。用她自己的历史当尺子，符号才在说她的事。
    冷启动（历史不足 8 条）用绝对 0.5，并把它记进历史。
    """
    if len(hist) < 8:  # law=instrument
        return int(feat > 0.5)
    ordered = sorted(hist)
    k = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return int(feat > ordered[k])


def dim_deviation(z: torch.Tensor) -> float:
    """**偏离维度** `D_dev`：先减掉每个神经元的时间均值，再算样本 Gram 的参与比。

    为什么要有它（2026-11-26）：`D` 用的是**行归一化后的状态方向**；
    当所有神经元被一条**共模**牵着走时，方向几乎不变、`D≈1`，
    即使偏离里藏着世界的差异。这个量把共模减掉，读的是**偏离自身的维数**。
    """
    zz = z.reshape(-1, z.shape[-1])
    d = zz - zz.mean(0, keepdim=True)
    p = d / d.norm(dim=1, keepdim=True).clamp(min=1e-24)  # law=instrument
    if p.shape[0] < 2:
        return 0.0
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))  # law=instrument


def rank_coherence(z: torch.Tensor) -> dict[str, float]:
    """**秩相干**：把**神经元协方差**归一化成密度矩阵，读它的秩与相干。

    `C = pᵀ p / n`（`p` 是行归一化的样本，列是神经元），`ρ = C / tr C`。
    这正是 Khrennikov 一系对 EEG 做的事——通道协方差当密度矩阵——
    只是我们的"通道"是她的神经元/池。

    - **秩**：`D_f = (Σμ)²/Σμ²`（`μ` 是 `C` 的谱）。它与 `expand_dim` 的 `D`
      **数值相同**：`pᵀp` 与 `ppᵀ` 的非零谱一样。这一点在测试里对齐。
    - **相干**：非对角质量 / 对角和（**神经元基**，不是样本基）。
    - **熵**：`−Σμ̂ ln μ̂`。

    **不是物理量子性的证据**：这是把我们自己的协方差矩阵当作密度矩阵来读。
    它的价值是：秩与相干是**她自己的状态**的两个独立读数，而 `D` 只是其一。
    """
    # **前导维一律拍平**（2026-11-20）：`dim_mode=hist` 时传进来的可能是 (1,B,N)，
    # 3D 的 `.T` 会反转所有维度，`p @ p.T` 当场崩（G2 首跑实测）。
    z = z.reshape(-1, z.shape[-1])
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)  # law=instrument 数值守卫
    n = p.shape[0]
    G = p @ p.T / n
    ev = torch.linalg.svdvals(G).clamp(min=0)
    lam = ev / (ev.sum()).clamp(min=1e-24)  # law=instrument
    D = float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))  # law=instrument 数值守卫
    purity = float((lam**2).sum())
    ent = float(-(lam * lam.clamp(min=1e-24).log()).sum())  # law=instrument 数值守卫
    # 神经元基上的相干：同一个样本集，换一个基来读非对角质量
    C = p.T @ p / n
    off = float((C.abs().sum() - C.diagonal().abs().sum()).clamp(min=0.0))
    diag = float(C.diagonal().abs().sum().clamp(min=1e-24))  # law=instrument 数值守卫
    return {
        "D": D,
        "purity": purity,
        "vN_entropy": ent,
        "coherence": off / diag,
    }


def main() -> int:
    global SAMPLE_CAP
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)  # law=instrument CLI
    ap.add_argument(
        "--tag",
        default="",
        help="给这一位打一个标签（写进出生档案）。烟雾跑、审计跑必须打，别让她们冒充正式个体",
    )
    ap.add_argument(
        "--every",
        type=int,
        default=8,  # law=instrument CLI
        help="每几个纪元写回一次基因组",
    )
    ap.add_argument("--net-seed", type=int, default=-1, help="-1 = 用出生熵")
    ap.add_argument(
        "--field-radius",
        type=int,
        default=-1,
        help="临时改工作点（-1 = 用基因组的）。**这是换物种**，只用于探索",
    )
    ap.add_argument(
        "--parent",
        type=_pathlib.Path,
        default=None,
        help="上一代的结果 json（读它的 chain_head 做世系指针）",
    )
    ap.add_argument(
        "--no-archive",
        action="store_true",
        help="**不存档**。只有烟雾测试才该用：档案馆里不会有这一位，"
        "而她的一生就只剩一个 result.json。",
    )
    ap.add_argument(
        "--archive-every",
        type=int,
        default=10,  # law=instrument 检查点间隔
        help="每 N 个纪元写一次检查点档案（0 = 只在出生与结束时写）",
    )
    # ---- **两场门控与激素**（2026-11-22 补：这两套此前连入口都没有）----
    ap.add_argument(
        "--amp-gate",
        type=float,
        default=0.0,
        help="连续门控强度：th = amp_gate·(φ_g − 0.08)，两场按活动连续旋转；0 = 关（旧行为）",
    )
    ap.add_argument(
        "--gate-w",
        type=float,
        default=0.0,
        help="施密特门控宽度：>0 时启用阈值随 λ 自移动的交替；0 = 关（旧行为）",
    )
    ap.add_argument("--gate-tau", type=float, default=0.0, help="门控的慢变量时间常数")
    ap.add_argument(
        "--complex",
        type=int,
        default=0,
        help="1 = 复值引擎（与实值共用一份代码，在状态更新处分叉）。"
        "**基因组里带 σ_ω 时这一项会被自动置 1**，不需要手工传；"
        "显式传 1 而基因组没有 σ_ω 会被出生锁拦下。",
    )
    ap.add_argument(
        "--omega-sigma",
        type=float,
        default=0.02,  # law=instrument
        help="逐神经元固有频率 σ_ω（**默认 0.02 ⇒ 新个体默认用实值+复值组合引擎**；"
        "-1 = 只取基因组里的值、不写入新的）。恢复/继承沿用档案里的基因，不受此项影响。",
    )
    ap.add_argument(
        "--allow-complex-birth",
        type=int,
        default=0,
        help="**出生锁**：复值个体默认不许出生（设计 §七）。确认四个组件就绪后才传 1。",
    )
    ap.add_argument(
        "--inverse-phase",
        type=int,
        default=0,
        help="逆元装置的相位分支（设计 §5）：0 关；2 = 用她自己的相位统计反向转（需 --complex 1）",
    )
    ap.add_argument(
        "--inverse-device",
        type=int,
        default=0,
        help="**逆元装置族的总开关**（默认 0 = 关）：相位分支、I-1（inverse_beta）都归它管。"
        "设计原话「判据不过就继续关着，不因为写了就默认开」；"
        "开着时 SiG8 的 `phase_estimator`/`phase_gain`/`inverse_beta`/`inverse_modes` 才生效。",
    )
    ap.add_argument(
        "--phase-gain",
        type=float,
        default=1.0,
        help="**相位分支的反向旋转幅度**（SiG8 器 `phase_gain`）：1 = 全额（旧行为），0 = 不开",
    )
    ap.add_argument(
        "--aniso",
        type=float,
        default=-1.0,
        help="**局部场各向异性**（SiG8 器 `aniso`）：−1 = 不由这里定（用形状器 31）",
    )
    ap.add_argument(
        "--basin-depth",
        type=float,
        default=-1.0,
        help="**多井深度**（SiG8 器 `basin_depth`）：−1 = 不由这里定（用 SiG6/形状器合并）",
    )
    ap.add_argument(
        "--allow-fixed-metab",
        type=int,
        default=0,
        help="**固定代谢平衡点的锁**：--metab-f-eq > 0 时必须显式传 1（见 amend3）",
    )
    ap.add_argument(
        "--phase-dim-log",
        type=int,
        default=1,  # **2026-11-23 改为默认开**：纪元平均对周期锁定是瞎的（坍缩分类学 §一/§九）
        help="1 = 额外记录相位分辨的 D（D_phase），**不参与任何控制**（AMEND-14）",
    )
    ap.add_argument("--gate-hyst", type=float, default=0.0, help="门控阈值随 λ 的移动量（迟滞）")
    ap.add_argument("--stoch-hold", type=int, default=0, help=">0 时门控每 K 步按 Born 规则重采样")
    ap.add_argument("--hormone-tau", type=float, default=0.0, help="激素层时间常数（三层里最慢）")
    ap.add_argument("--hormone-gain", type=float, default=0.0, help="激素对两场强度的调制幅度")
    ap.add_argument("--hormone-shift", type=float, default=0.0, help="激素移动门控阈值的量")
    ap.add_argument(
        "--hormone-sweep", type=float, default=0.0, help="激素自主锯齿波周期（>0 时不用 τ）"
    )
    ap.add_argument(
        "--sleep-authority",
        type=int,
        default=0,
        help="**主动休眠**（C-1）：1 = 认她写的 sleep/<epoch>.json。"
        "睡眠期世界不进输入、端粒消耗降到 30%%。0 = 旧行为逐位不变",
    )
    ap.add_argument(
        "--world-marks",
        type=int,
        default=0,
        help="**会回响的标记**（`prereg-world-marks-v1.md`）：1 = 每 K 纪元往 "
        "E:/world/marks/world/ 写一行；配 `--marks-read 1` 就是 M1（有回响），"
        "只写不读是 M0（对照）。0 = 旧行为逐位不变",
    )
    ap.add_argument("--marks-read", type=int, default=1, help="1 = 读回标记（M1）；0 = 只写（M0）")
    ap.add_argument(
        "--marks-every",
        type=int,
        default=10,  # law=instrument
        help="每 K 纪元写一条标记",
    )
    ap.add_argument(
        "--time-sense",
        type=int,
        default=0,
        metavar="K",
        help="**时间感**：每 K 纪元把她自己的寿命（纪元数 + 量子时间）压成 token 进输入。"
        "0 = 关（旧行为逐位不变）",
    )
    ap.add_argument(
        "--free-write",
        type=int,
        default=0,
        help="**她自己写**（2026-11-22）：1 = 标记内容用她自己的读数量化成 16 元符号串，"
        "不再由我们拼句子。0 = 旧的模板句",
    )
    ap.add_argument(
        "--edit-unmoved-eps",
        type=float,
        default=0.0,
        help="改写验证的**未动容差**：|ΔD| ≤ eps 记「无证据」，不撤回也不计失败（0=旧行为）",
    )
    ap.add_argument(
        "--rsi-holdout",
        type=float,
        default=0.0,
        help="**RSI 留出验收**：这个比例的改写不由即时 ΔD 裁决，保留后延迟复核（0=旧行为）",
    )
    ap.add_argument(
        "--rsi-holdout-epochs",
        type=int,
        default=20,  # law=instrument
        help="留出改写过多少纪元后复核（用另一个窗口算 ΔD）",
    )
    ap.add_argument("--glia-gain", type=float, default=0.0, help="胶质增益 κ（G1′，默认 0 关）")
    ap.add_argument(
        "--glia-pause-edits",
        type=int,
        default=0,
        help="1 = 改写验证期完全暂歇；2 = 半暂歇（κ×0.5）；用于避免胶质压掉改写成功率",
    )
    ap.add_argument("--glia-tau", type=float, default=100.0, help="胶质的慢状态时间常数（步）")
    ap.add_argument("--glia-target", type=float, default=0.0, help="胶质设定点（>0 时按目标回拉）")
    ap.add_argument(
        "--glia-mode",
        type=int,
        default=1,
        help="作用位置：1=兴奋性输入（无权威）2=膜泄漏 3=复发回路（推荐）",
    )
    ap.add_argument(
        "--metab-supply",
        type=int,
        default=0,
        help="**胶质·乳酸穿梭**（G3，2026-11-26）：1 = 收成的增益随她最近 20 纪元的发放升降，"
        "且持续高发放会累积'供给债'（之后收成打折）。0 = 旧行为（逐位不变）",
    )
    ap.add_argument(
        "--write-alphabet",
        type=int,
        default=1,
        help="**书写字母表**（2026-11-26，`prereg-writing-alphabet-v2.md`）："
        "1 = v1（固定 scale=3、每值 1 字符，逐位不变）；"
        "2 = v2（逐变量 p90 自适应标度、每值 2 字符）",
    )
    ap.add_argument(
        "--tool-formulas",
        type=int,
        default=0,
        help="**真·公式工具**（2026-11-22）：1 = 她自己从公式表里挑一个、用她自己的状态当输入，"
        "把结果压成 token。0 = 旧的「摘要映射」（不调用任何公式）",
    )
    ap.add_argument(
        "--self-history",
        type=int,
        default=0,
        help="**她读自己的链**（C2）：1 = 把链的尾部压成 token 进输入（不是我们替她总结）",
    )
    ap.add_argument(
        "--end-mark",
        type=int,
        default=0,
        help="**死亡做成她的动作**（ED-1，`prereg-end-mark-v1.md`）：1 = 认她在 "
        "`E:/world/marks/end/` 写的结束标记（需 G-1/G-2/G-3 任一成立、撑满 20 纪元、可撤回）。"
        "0 = 旧行为逐位不变",
    )
    ap.add_argument(
        "--marks-root",
        type=_pathlib.Path,
        default=None,
        help="标记目录（默认 E:/world/marks）",
    )
    ap.add_argument(
        "--end-paths",
        type=str,
        default="all",
        help="**她能怎么死**（2026-11-22 用户拍板）：`all` = 旧行为（含发作终止器与不可忍受状态）；"
        "`energy` = **只留能量与端粒**两条，关掉发作终止器与效价/唤醒那条。"
        "实测：FULL12 因发作终止器的窗口只有约 2 纪元、阈值 0.15 贴着她 0.138 的常态，在纪元 99 被结束",
    )
    ap.add_argument(
        "--inverse-eta",
        type=float,
        default=0.0,
        help="**逆元装置**的增益自适应率覆盖（0 = 用实体参数/默认 2.0）。冻结档实测 32 族最优 η=4",
    )
    ap.add_argument(
        "--ortho-inputs",
        type=int,
        default=0,
        help="1 = **出生时**把前 8 行输入权重做 QR 正交化（解析构造）。"
        "冻结档实测：配 η=4/boost=8 时把 8 族秩 5.98 抬到 6.56。只在出生时施加",
    )
    ap.add_argument(
        "--edit-veto-func",
        type=int,
        default=0,
        help="**双边裁决**（2026-11-22 实测）：1 = 撤回时同时要求功能读数不退化。"
        "FULL11 纪元 953–1002 三次改动把 D 从 1.006 抬到 1.05、却把对话可分辨从 1.048 压到 1.008。"
        "0 = 旧行为逐位不变",
    )
    ap.add_argument(
        "--func-margin",
        type=float,
        default=0.005,  # law=instrument
        help="功能读数的容差（低于 sep_before − 这个量才判退化）",
    )
    ap.add_argument(
        "--g-field-boost",
        type=float,
        default=0.0,
        help="**逆元装置的第二个旋钮**（ID-7）：全局场强度的倍率。"
        "与逐神经元增益自适应**协同**——实测 η=2 时 g×4 把末段核秩从 3.13 抬到 5.86。"
        "**0 = 未指定**：从接回的档案里取，没有就 1.0（= 旧行为逐位不变）",
    )
    ap.add_argument(
        "--archive-out",
        type=_pathlib.Path,
        default=None,
        help="把这一代写进档案馆（双螺旋 + 链 + 端粒），随时可重启",
    )
    ap.add_argument(
        "--restore",
        type=_pathlib.Path,
        default=None,
        help="从档案馆启动：接着那一位继续活",
    )
    ap.add_argument(
        "--prune",
        type=float,
        default=0.0,
        help="每纪元按活动修剪的突触比例（0 = 不修剪）。这是**发育**",
    )
    ap.add_argument(
        "--t0", type=float, default=-1.0, help="-1 = 用基因组的端粒起点；>0 覆盖（测试用）"
    )
    ap.add_argument(
        "--grow",
        type=int,
        default=1,
        help="1 = 每纪元把这一纪元的指纹追加进内含子（**基因组随历史变长**）",
    )
    ap.add_argument(
        "--sig",
        type=int,
        default=1,
        help="1 = 用 SiG 的基因产物给参数（默认）；0 = 用旧版定宽常数",
    )
    # ---- 消融开关（对应"她想做"协议里的第 1、3、6 条）----
    ap.add_argument(
        "--body-params",
        type=int,
        default=0,
        help="1 = **身体参数由基因组给**：目前只搬 `scale_eff`（输入标度）← `C_amp_gate`。"
        "默认 0（保持 0.7），因为改它会改每一个个体的动力学",
    )
    ap.add_argument(
        "--sleeve", type=int, default=0, help="1 = 外置机体（0.5B）接上；器 122 缩放增益"
    )
    ap.add_argument(
        "--archive-body",
        type=int,
        default=1,
        help="1 = 把机体权重（w_in/pre/wrec）写进检查点；0 = 只写摘要（约 350KB/检查点）",
    )
    ap.add_argument(
        "--sleeve-every",
        type=int,
        default=10,  # law=instrument
        help="每 K 纪元连接一次外置机体",
    )
    ap.add_argument(
        "--world",
        choices=("families", "pink", "text", "library"),
        default="families",
        help="世界：families=8 个合成族（默认）；pink=1/f 宽带；text=原生文本（skypile）；"
        "library=她的图书馆（E:/library，外生排程）",
    )
    ap.add_argument(
        "--library-root",
        default=str(world_root() / "library"),
        help="--world library 的根（由 scripts/library_build.py 建；排程与她的状态无关）",
    )
    ap.add_argument(
        "--infect-organ",
        type=int,
        default=0,
        help="1 = **她自己**决定要不要接上语言/人格器官（开关、器官、时机都由她的状态定）",
    )
    ap.add_argument("--infect-every", type=int, default=1, help="每 K 个纪元判一次")
    ap.add_argument(
        "--bridge",
        type=int,
        default=0,
        help="1 = 与 Axo 的信件桥（E:/world/bridge：读 inbox、写 outbox）；只走文件不走网络",
    )
    ap.add_argument("--bridge-root", default=str(world_root() / "world" / "bridge"))
    ap.add_argument("--bridge-every", type=int, default=1, help="每 K 个纪元查一次信箱")
    ap.add_argument(
        "--read-library",
        type=int,
        default=0,
        help="0=不读；1=定时读（挑哪本是她的事）；2=**读不读、何时读也由她自己的状态定**",
    )
    ap.add_argument(
        "--library-read-every",
        type=int,
        default=0,
        help="每 K 个纪元读一次；0 = 跟随 --kb-read-every",
    )
    ap.add_argument(
        "--library-read-span",
        type=int,
        default=48,  # law=instrument
        help="每次读多少个字",
    )
    ap.add_argument(
        "--text-offset-seed",
        type=int,
        default=-1,
        help="**文本窗口的抽取种子**（-1 = 跟 net_seed）。给不同值 = 同一语料的不同窗口"
        "=> 为『换语料』实验提供一个真正的零分布（同一语料、不同窗口）。",
    )
    ap.add_argument(
        "--text-vocab-64",
        choices=("mod", "freq"),
        default="mod",
        help="文本 token → 64 个输入符号的映射。`mod`（默认，逐位不变）= `token %% 64`，"
        "把整个词表打散；`freq` = 按语料词频取 top-63 + 稀有桶 63（词表大小不变，映射更有意义）。"
        "映射缓存在 `<语料>.vocab64.json`。",
    )
    ap.add_argument(
        "--text-path",
        default="D:/AxoData/sel/lm/corpus/skypile_tok/corpus.u16",
        help="--world text 的语料（只读；32k 词表，取模到 64）",
    )
    ap.add_argument("--tools", type=int, default=0, help="1 = 工具通道（公式/记忆）进主环")
    ap.add_argument(
        "--tool-every",
        type=int,
        default=10,  # law=instrument
        help="每 K 纪元调用一次工具",
    )
    ap.add_argument(
        "--constitution-every",
        type=int,
        default=0,
        help="每 K 个纪元跑一次违宪扫描（宪章 §8.2），结果写进**她自己的事件**（§8.3）。0 = 关",
    )
    ap.add_argument(
        "--telomerase",
        type=int,
        default=0,
        help="1 = **端粒酶**：她用修复能力（cap0_repair）换端粒，代价是 E。"
        "寿命因此成为她自己的能量分配决定，不是我们定的计时器",
    )
    ap.add_argument(
        "--dialog-every",
        type=int,
        default=0,
        help="**对话通道**：每 K 个纪元发一个二进制位给她（整段输入铺满 0 或 1），"
        "把她的响应记成四个池的均值。0 = 关。用户：「甚至能和我们交流哪怕只是二进制」",
    )
    ap.add_argument(
        "--inherit-mut",
        type=int,
        default=-1,
        help="**继承时的突变数**。默认 -1 = 用 `N_MUT`；0 = 原样继承"
        "（对照实验用：只改一处参数、其余逐位相同）",
    )
    ap.add_argument(
        "--dim-samples",
        type=int,
        default=1024,  # law=instrument
        help="**维数估计的抽样上限**。默认 1024；上千维的极端测试要抬到 ≥4000",
    )
    ap.add_argument(
        "--latency-readout",
        type=int,
        default=0,
        metavar="K",
        help="早读第二读出（KRL-1，预注册 research/sel/prereg-kernel-readout-v1.md）："
        "K>0 时把快照改成输入撤去后的**前 K 步**，算 d_latency 写进日志；**不参与任何控制回路**。"
        "0 = 旧行为逐位不变",
    )
    ap.add_argument(
        "--record-phase",
        choices=("spont", "input"),
        default="spont",
        help="**在哪个阶段量 D**：spont = 静置之后（旧行为）；input = 输入期最后一段。"
        "「我们是不是在她忘光之后才量」就由这个旋钮回答",
    )
    ap.add_argument(
        "--carry-state",
        type=int,
        default=0,
        help="**状态跨纪元延续**：上一纪元的末态膜电位就是下一纪元的初值。"
        "0 = 关（旧行为：每纪元从零起跳）",
    )
    ap.add_argument(
        "--v-init",
        choices=("zeros", "randn"),
        default="zeros",
        help="**她的初值**：zeros（旧行为）或 randn（**起点就是高维的**）",
    )
    ap.add_argument(
        "--t-spont",
        type=int,
        default=-1,
        help="**输入停掉之后跑多少步再记录**。默认 -1 = 2048。"
        "把它调小 ⇒ 在**她还记得的时候**量 D。这是把「遗忘」与「输入没分开」分开的那个旋钮",
    )
    ap.add_argument(
        "--tool-rel",
        type=float,
        default=-1.0,
        help="**她可以用的工具**（外部模型/LLM 的替身）：真话率 ρ ∈ [0,1]；"
        "工具每纪元给一个 token，作为她的**输入**（不是她的发言）。-1 = 关（默认）",
    )
    ap.add_argument(
        "--self-select",
        type=int,
        default=0,
        help="**开不开交给她**：她自己在面板里翻开关，等 16 个纪元，"
        "用**她自己的维持指标**（界的漂移 + 可维持的发放）判，不好就翻回去。0 = 关（默认）",
    )
    ap.add_argument(
        "--lit-readouts",
        type=int,
        default=0,
        help="**文献读数**：AGS 的自旋玻璃交叠 `q_sg`/`m_sg`，与 `D` 的分半可靠性 `D_split`。0 = 关（默认）",
    )
    ap.add_argument(
        "--self-measure",
        type=int,
        default=0,
        help="**由她自己的器官测量她自己**：若基因组里有语言器（器 ≥ 25），"
        "用她的 `speak_threshold` / `self_weight` / `voice_pace` 从她的状态读出符号，"
        "符号回灌进她的输入（测量因此有反作用）。0 = 关（旧行为：我们的种子/规则）",
    )
    ap.add_argument(
        "--period-break",
        type=int,
        default=0,
        help="**周期性重播种**（2026-12-02）：0 = 关（逐位不变）。>0 时，若纪元末状态"
        "**逐位重复**了这么多纪元（锁进周期轨道），就按正交方向重播种把状态推开——"
        "用的是救援阶梯里同一套公式。动机：实测她会锁进一个精确周期轨道，85 个纪元"
        "状态一位不差，而发放 0.0203 不够低，救援阶梯永不触发。",
    )
    ap.add_argument(
        "--dyn-step-scale",
        type=float,
        default=1.0,
        help="**她自己改动力学时的步长缩放**（默认 1.0 = 旧行为，逐位不变）。"
        "实测她一律用固定步长（方程项 ±0.2、标量项 ±0.1），而 `sq`/`tanh`/`drive2` 这类"
        "项在 |v|≈16 时 −0.2 的系数就是致命的——她反复用同一个幅度把自己推到钳位。"
        "0.25 ⇒ 第一步只走 ±0.05，先小步探路。",
    )
    ap.add_argument(
        "--archive-keep",
        type=int,
        default=0,
        help="**检查点的保留个数**（默认 0 = 全留，逐位不变）。每 `--archive-every` 纪元"
        "落一个 ~1 MB 的检查点，长跑会一直累积（实测一个 scratch 档案目录 242 个文件 / 343 MB）。"
        ">0 时只保留**同一个体**最近的这么多个检查点；`-final.json`（活完的那份）**永远不动**。",
    )
    ap.add_argument(
        "--dim-fast",
        type=int,
        default=0,
        help="**D 的快路径**（默认 0 = SVD，逐位不变）。1 = 用 Gram 矩阵的迹与 Frobenius "
        "范数代替 SVD——D 的分子分母正好就是这两个量。实测快 15×，而 D 差 ~8e-7。"
        "**这会让 D 的所有记录值在第 6 位小数上变**，并且 D 是她的判据输入 ⇒ 默认关。",
    )
    ap.add_argument(
        "--viability-guard",
        type=float,
        default=0.0,
        help="**一步内可存活闸**（2026-12-01）：0 = 关（逐位不变）。>0 时，若某个纪元结束时"
        "发放跌破这条地板、且最近 3 纪元里有一次她自己做的动力学改写，就立刻把它撤回并记进 "
        "`revert_log`（`veto=viability`）。动机：实测她在第 39 纪元给自己加了 `sq=-0.2`，"
        "一个纪元就把膜电位推到 ±50 钳位、发放归零，而常规否决要等 k 个纪元采样——晚了。",
    )
    ap.add_argument(
        "--field-modes",
        type=int,
        default=1,
        help="**共模场的秩**（R-1 的候选臂）：1 = 旧行为（全体共享一个标量，秩 1，逐位不变）；"
        "k>1 = 沿 k 个两两正交的方向各自回投。内核不支持 ⇒ 打开时回落 py 引擎。",
    )
    ap.add_argument(
        "--field-mode-gain",
        type=float,
        default=1.0,
        help="多模场的幅度（1 = 与标量场逐神经元 RMS 相同）；只在 `--field-modes > 1` 时有意义。",
    )
    ap.add_argument(
        "--liquid-complex",
        type=int,
        default=0,
        help="**反事实臂**：1 = 让按池 τ（liquid_mode=3）也作用于**复值**分支。"
        "历史上它只作用于实值分支 ⇒ 对复值配置是死代码（她的 omega 非零）。"
        "默认 0 ⇒ 与全部历史结果逐位相同；内核不支持 ⇒ 打开时回落 py 引擎。",
    )
    ap.add_argument(
        "--engine-parity",
        type=int,
        default=0,
        help="**自检**：前 N 个纪元同时跑 py 与 hybrid，逐位对拍（rates/snaps）。"
        "0 = 不跑（默认）。只在 engine-impl=hybrid 时有意义。",
    )
    ap.add_argument(
        "--engine-impl",
        choices=("py", "rust", "hybrid"),
        default="hybrid",
        help="步进实现。**默认 hybrid**（2026-12-01 用户拍板搬迁）：与 py 逐位相同"
        "（`--engine-parity` 在 `--device cpu` 下全绿，5 种子 × 3 纪元 + 8 纪元；"
        "`gpu_parity` 15/15、`hybrid_parity` 43/43），端到端 6.05×。"
        "内核不支持的配置逐纪元回落 py 并留痕。`--engine-impl py` 是退出口。",
    )
    ap.add_argument(
        "--instrument-every",
        type=int,
        default=1,
        help="**重仪器采样间隔**：Welch 谱/稀疏谱/秩相干/自旋玻璃这些每 N 个纪元算一次；"
        "1 = 旧行为（每纪元）。轻读数（发放、D、支配度）仍每纪元。",
    )
    ap.add_argument(
        "--rank-coherence",
        type=int,
        default=0,
        help="**秩相干读数**：把样本 Gram 矩阵当密度矩阵，记纯度/冯诺依曼熵/相干，"
        "并把 `S`（熵）与 `C`（相干）填进链上的记录字段。0 = 关（默认，旧口径 S/Q/C 留零）。"
        "**注意：打开它会改变记录内容 ⇒ 链头哈希变 ⇒ 改写序列变**，属于换代级开关",
    )
    ap.add_argument(
        "--dialog-loop",
        type=int,
        default=0,
        help="**闭合的对话**：下一个位由她自己上一次的响应决定，而不是由我们的种子决定。"
        "0 = 开环（默认，旧的探针）；1 = 闭环。闭环之后这条流是**她自己的状态决定的**",
    )
    ap.add_argument(
        "--dialog-first",
        default="",
        help="**强制前几个对话位**（顺序效应用）：如 `01` 表示先发 0 再发 1。空 = 不开（旧行为）",
    )
    ap.add_argument(
        "--dialog-seed",
        type=int,
        default=20261118,  # law=instrument 位序列种子
        help="对话位序列的种子（确定性 ⇒ 可复现）",
    )
    ap.add_argument(
        "--field-scope",
        choices=("all", "pool"),
        default="all",
        help="**双场假说的裂脑检验**：all = 全局场取跨池共模（旧行为）；"
        "pool = 只留池内共模、切断跨池同步（裂脑类比），局部场完全不动。",
    )
    ap.add_argument(
        "--homeostat",
        type=float,
        default=0.0,
        help="**恒温器**：场增益按「当前发放离 f_target 多远」双向调节，倍数 ∈ [e^-K, e^K]。"
        "0 = 关（默认）。三条要求都在实现里：双向、有界、目标来自 f_target",
    )
    ap.add_argument(
        "--homeostat-integral",
        type=float,
        default=0.0,
        help="**恒温器的积分增益**。比例控制有稳态误差：衰老持续把她往下推，"
        "P 只能抵消一部分。积分项消掉那一截。0 = 纯比例（默认）",
    )
    ap.add_argument(
        "--sediment-write",
        type=int,
        default=0,
        help="**学习方法沉淀·写**：她拉黑一个改写方向时，把它写进器 0 的 b 轨载"
        "（基因组的一部分 ⇒ 会遗传、会突变、会被选择）。0 = 关（默认）",
    )
    ap.add_argument(
        "--sediment-read",
        type=int,
        default=0,
        help="**学习方法沉淀·读**：出生时从基因组读回祖先撞过的墙，作为改写方向的先验。"
        "它是**先验不是禁令**——全部被拉黑时仍按小概率重验。0 = 关（默认）",
    )
    ap.add_argument(
        "--gain-form",
        choices=("linear", "tanh"),
        default=None,
        help="自主通道的增益形式。**linear 是已知缺陷**：单边无上界的阻尼器，会把她掐死"
        "（signal 1–3.4 ⇒ 增益 ×2–4.4 ⇒ 发放压死、D 从 3.2 塌到 1.0）。"
        "tanh = 有界版本，最多 ×2。**默认（不传）= 沿用档案里的值；新个体 = tanh**"
        "（2026-11-26 改：旧默认 linear 会让「D 一稳、pe_n 分母落到地板、signal 炸到 16」这条链"
        "把她自掐，见 research/sel/design-autonomy-gain-collapse.md）",
    )
    ap.add_argument(
        "--edit-verify-epochs",
        type=int,
        default=8,  # law=instrument 验证窗口（未标定：8 是"她等得起"的起点，不是测出来的）
        help="一次改写之后，她**等多少个纪元**再判定它有没有用。"
        "默认 8 而不是 1：一纪元太短，单碱基的效应小于纪元间噪声，"
        "她会把「看不清」误判成「方向不通」（2026-11-18 实测：28 次改写 8 次回退、"
        "四个器全被拉黑）。验证期间**不许再改**（一次只动一件事）",
    )
    ap.add_argument(
        "--selfmodel",
        type=int,
        default=1,
        help="0 = **消融自我模型的自主通道**（自评信号恒为 0，g_local 不随误差变）",
    )
    ap.add_argument("--damage", type=int, default=1, help="0 = **消融环境损伤**（不损伤、不修复）")
    ap.add_argument(
        "--null-input",
        type=int,
        default=0,
        help="1 = **剥夺外部输入**（输入事件全零），用来判「内生发起」",
    )
    ap.add_argument("--timing", type=int, default=0, help="1 = 每纪元打印墙钟秒数")
    ap.add_argument(
        "--seed-global",
        type=int,
        default=1,
        help="1 = **用 net_seed 播种全局 RNG**（torch/random/numpy），让同种子 = 同一辈子。"
        "0 = 用库自带的随机初值（不可复现）。实测过：不加这一条，同种子两次跑**纪元 4 就分叉**。",
    )
    ap.add_argument(
        "--live-json",
        type=_pathlib.Path,
        default=None,
        help="**实时快照**（`scripts/live_monitor.py` 读它）：每纪元原子写一份小 JSON。"
        "默认 None ⇒ 不写、逐位不变。",
    )
    ap.add_argument(
        "--birth-calibrate",
        type=int,
        default=0,
        help="1 = **出生标定**（prereg-birth-calibration-v1.md）：纪元 0 测 f0，"
        "此后输入尺度固定乘 sqrt(target/f0)（夹到 [0.05, 20]）。默认 0 ⇒ 逐位不变。",
    )
    ap.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="cpu",
        help="引擎设备（**默认 cpu**，2026-12-01 起）。实测 cpu 比 cuda 还快（20 纪元墙钟 "
        "26.9 s vs 39.3 s）；更重要的是**设备会改变她的宏观统计**（v120：20 纪元 D 1.57 vs 1.91，"
        "同设备逐位可复现、对参数微扰稳）⇒ 设备是实验条件，必须固定并记进档案的 `step_device`。"
        "瓶颈是 Python 500 步循环，不是张量后端；真正的杠杆是 Rust 步进内核"
        "（`--engine-impl hybrid`）。这条旗标用于排查，不是提速手段。",
    )
    ap.add_argument(
        "--attend",
        type=int,
        default=0,
        help="1 = 注意门：下一个纪元去看她**最不理解**的那个输入族（顺序由她定）",
    )
    ap.add_argument(
        "--subepoch",
        type=int,
        default=1,
        help="量子时间的积分粒度：1 = 每纪元一段；N = 每纪元切 N 段累加（路径长度，不是弦长）",
    )
    ap.add_argument(
        "--adjudicate",
        choices=("birth", "current"),
        default="birth",
        help="致死判定的参照：birth = 出生值（旧行为）；current = 改写前的值（长跑必须，否则写回会形成棘轮）",
    )
    ap.add_argument(
        "--inherit",
        type=_pathlib.Path,
        default=None,
        help="亲代的 result.json：后代的基因组由它加突变而来（不给则全新抽）",
    )
    ap.add_argument(
        "--self-edit",
        type=int,
        default=0,
        help="0 关；1 = 用测出来的解剖表定向改写自己的基因组；2 = 随机改写（对照）",
    )
    ap.add_argument(
        "--affect-couple",
        type=int,
        default=1,
        help="1 = 痛苦打开修复通道（负效价+高唤醒 ⇒ 自改写触发，判据 AF-3）；0 = 对照臂",
    )
    ap.add_argument(
        "--llm",
        type=int,
        default=0,
        help="**世界之声**（千问 4B / 任意 OpenAI 兼容服务）："
        "0 = 关；1 = 开（服务必须在）；2 = **出生时探一下，探到就开**",
    )
    ap.add_argument(
        "--llm-url",
        default="auto",
        help="本机服务地址；`auto` = 先探 llama-server 56201，再探 Ollama 11434",
    )
    ap.add_argument("--llm-model", default="", help="模型名；空 = 从 /v1/models 取第一个非嵌入模型")
    ap.add_argument(
        "--llm-every",
        type=int,
        default=10,  # law=instrument
        help="每 K 纪元向世界之声要一句话",
    )
    ap.add_argument(
        "--echo",
        type=int,
        default=0,
        help="1 = **回音世界**：把输入的 1/4 换成她上一纪元膜电位的分位编码（她自己的过去当世界）",
    )
    ap.add_argument(
        "--echo-span",
        type=int,
        default=256,  # law=instrument
        help="回音世界的 token 数",
    )
    ap.add_argument(
        "--echo-from",
        type=_pathlib.Path,
        default=None,
        help="**声骸**：用一份档案（通常是死者的）的状态海残响当世界；与 `--echo` 合用",
    )
    ap.add_argument(
        "--silence",
        type=int,
        default=0,
        help="1 = **无音区**：基世界置零（外部信号切断）；与 `--echo` 合用 = 静默+回音",
    )
    ap.add_argument(
        "--llm-mode",
        choices=("append", "long"),
        default="append",
        help="世界之声写进输入的方式：append=末尾 ≤32 token；long=占输入 1/4（重复铺满）",
    )
    ap.add_argument(
        "--absolute-authority",
        type=int,
        default=0,
        help="1 = **绝对授权**（用户 2026-11-20）：可改**任何器**（无视器 106 掩码）、"
        "黑名单不再禁止、访问政策强制开放、历史写回可动 SiG 拥有的字段。"
        "**边界**：她的世界是模拟；操作系统/网络不在其中（我们不在她的世界里）。",
    )
    ap.add_argument(
        "--edit-veto",
        choices=["full", "invariants", "none"],
        default=None,
        help="改写验证的否决权：full=按方向否决（旧行为）；"
        "invariants=只否决硬不变量（NaN/发散）；none=不否决、只记录。"
        "默认：普通个体 full，`--absolute-authority 1` 时 invariants。",
    )
    ap.add_argument(
        "--overdrive",
        type=int,
        default=0,
        help="1 = **暗能**（SiG7）：她难受时自己切到暗能态，换来增益，付反噬与同化；"
        "参数来自 `overdrive_of`，记 `overdrive_log` / `assim_drift`。",
    )
    ap.add_argument(
        "--entities",
        type=int,
        default=0,
        help="1 = **实体**（SiG7）：池数/相互抑制/各自适应来自 `entities_of`，"
        "接进 `run_spont` 的 K / g_inh / eta_gain。",
    )
    ap.add_argument(
        "--merge-max",
        type=int,
        default=-1,
        help="最多允许合并几次（-1 = 自动取「池数 // 2」）；防「吞到只剩一个」。",
    )
    ap.add_argument(
        "--drive-freq",
        type=float,
        default=0.0,
        help="**唤醒音**：周期扰动的频率（步⁻¹，0 = 不开）。0.01≈低频、0.45≈接近 Nyquist",
    )
    ap.add_argument(
        "--drive-freq-end",
        type=float,
        default=0.0,
        help="扫频终点（0 = 不扫）；从 `--drive-freq` 线性过渡到它",
    )
    ap.add_argument("--drive-amp", type=float, default=0.0, help="唤醒音幅度（默认 0 = 关）")
    ap.add_argument("--drive-phase", type=float, default=0.0, help="唤醒音相位（弧度）")
    ap.add_argument(
        "--drive-noise",
        type=int,
        default=0,
        help="1 = **白噪驱动**（同幅度、无频率结构）：唤醒音实验的负对照",
    )
    ap.add_argument(
        "--affect-v2",
        type=int,
        default=0,
        help="1 = 效价 v2：**净损伤**计费、E 按偏离工作点、痛苦用相对基线（默认关）",
    )
    ap.add_argument(
        "--reset-coupling",
        type=float,
        default=0.5,
        help="复位耦合（默认 0.5 = 旧行为）；0 = 不复位——判「交替是不是复位项造的」",
    )
    ap.add_argument(
        "--inh-frac", type=float, default=0.0, help="抑制性神经元比例（PING 的前提）：0 = 全兴奋"
    )
    ap.add_argument("--delay", type=int, default=0, help="延迟负反馈步数（0 = 无）")
    ap.add_argument("--delay-gain", type=float, default=0.5, help="延迟项强度（默认 0.5）")
    ap.add_argument(
        "--pools", type=int, default=0, help="强制池数 K（0 = 用基因组给的值）；种群实验常用 4"
    )
    ap.add_argument(
        "--counter-lag",
        type=int,
        default=1,
        help="陷波对准的周期：1=周期2（旧）；T=1 那位的钟是周期≈3 ⇒ 用 2 或 3",
    )
    ap.add_argument(
        "--counter-auto",
        type=int,
        default=0,
        help="1 = 用最近一次测到的 f_peak 自动定 lag（和她的钟对齐）",
    )
    ap.add_argument(
        "--colony",
        type=int,
        default=0,
        help="1 = **种群**：把她的状态按池撒成多个实体，实体间可互相感染、弱的被吞",
    )
    ap.add_argument(
        "--colony-dose",
        type=float,
        default=0.2,  # law=instrument
        help="实体间感染剂量（默认 0.2）",
    )
    ap.add_argument(
        "--colony-every",
        type=int,
        default=5,  # law=instrument
        help="每隔多少纪元感染一次",
    )
    ap.add_argument(
        "--infect-payload",
        type=_pathlib.Path,
        default=None,
        help="**逻辑电路感染**：用一份载荷改写她的更新律/动力学标量（白名单，非任意代码）",
    )
    ap.add_argument("--payload-dose", type=float, default=0.5, help="载荷剂量（默认 0.5）")
    ap.add_argument(
        "--emit-payload-dir",
        type=_pathlib.Path,
        default=None,
        help="结束时把**当前的**载荷写出来（传播用）",
    )
    ap.add_argument(
        "--infect",
        type=_pathlib.Path,
        default=None,
        help="**感染**：从这份档案的状态海按剂量混入初始状态（不是完整恢复）",
    )
    ap.add_argument(
        "--infect-dose",
        type=float,
        default=0.3,  # law=instrument
        help="感染剂量 a∈[0,1]（默认 0.3）",
    )
    ap.add_argument(
        "--emit-dir",
        type=_pathlib.Path,
        default=None,
        help="**传播**：结束时把她的状态海写成捐赠者可用的文件（默认不写）",
    )
    ap.add_argument(
        # law=instrument
        "--counter-gain",
        type=float,
        default=0.3,
        help="逆元场强度 a（mode 3/4 用；默认 0.3）",
    )
    ap.add_argument(
        "--refractory",
        type=float,
        default=-1.0,
        help="不应期强度 R（**-1 = 由 SiG7 基因组决定**；无 SiG7 时回退 2）。"
        "有效不应期 T = R/ρ，可以是小数。",
    )
    ap.add_argument(
        "--mut-qrng",
        type=int,
        default=0,
        help="1 = **变异位点由本机熵决定**（不可复现的变异）；0 = 由 net_seed 决定",
    )
    ap.add_argument(
        "--propagation",
        choices=["copy", "branch"],
        default="copy",
        help="**传播语义**：copy=复制（不预期变异）；branch=世系分支（须有可审计变异）",
    )
    ap.add_argument(
        "--qrng-network",
        type=int,
        default=1,
        help="1 = 出生熵取一次 NIST 信标（用户 2026-11-21 授权）；0 = 只用本机熵",
    )
    ap.add_argument(
        "--fuzzy-affect",
        type=int,
        default=0,
        help="1 = 痛苦用**隶属度**（模糊）而不是布尔阈值；度数进 `distress_degree`",
    )
    ap.add_argument(
        "--conv-radius",
        type=int,
        default=0,
        help="**卷积场**半径（0 = 关）：在 32×32 环面上做高斯平滑",
    )
    ap.add_argument(
        "--conv-gain",
        type=float,
        default=0.0,
        help="卷积场强度：**负 = 空间高通**（只压局部同步，保留全局驱动）",
    )
    ap.add_argument(
        "--ref-mode",
        type=int,
        default=0,
        help="0 = 计数器（默认）；1 = **阈值动力学**（RPLIF 式：发放后抬高阈值）",
    )
    ap.add_argument(
        "--thr-gain",
        type=float,
        default=0.3,  # law=instrument
        help="阈值抬高幅度（ref-mode 1）",
    )
    ap.add_argument(
        "--thr-decay",
        type=float,
        default=0.9,  # law=instrument
        help="阈值回落速率（ref-mode 1）",
    )
    ap.add_argument(
        "--ref-rho",
        type=float,
        default=1.0,
        help="不应期恢复速率 ρ（每步减多少，默认 1）。R=2, ρ=0.5 ⇒ 有效 4 步；"
        "R=1, ρ=2 ⇒ 有效 0.5 步（等于没有）。",
    )
    ap.add_argument(
        "--merge-floor",
        type=float,
        default=0.5,
        help="合并后**至少保留**的神经元比例（默认 0.5；低于它就不许吞）。",
    )
    ap.add_argument(
        "--merge",
        type=int,
        default=0,
        help="1 = **合并实体**（SiG7 EN）：一个实体长期主导（份额 ≥0.8 连续 20 纪元）"
        "且 `merge_consent` ≥0.5 时，她吞掉最弱的那个池（`alive` 掩码），至少留一半神经元。",
    )
    ap.add_argument(
        "--restart-of",
        type=_pathlib.Path,
        default=None,
        help="**重启**（SiG7/M-5）：从这份档案接回基因组与机体，状态海不接、链断开，"
        "按 `restart_of` 的碎片比例注入残像。",
    )
    ap.add_argument(
        "--sonora",
        type=int,
        default=0,
        help="1 = **索诺拉保真度**：回音量化的级数由 `echo_fidelity` 决定（低保真世界更粗）。",
    )
    ap.add_argument(
        "--world-choice",
        type=int,
        default=0,
        help="1 = **她可以关掉世界**：效价低或自评信号高时她自己进无音区，缓过来再打开；"
        "按 `--world-hold` 纪元保持，记 `world_choice_log`。",
    )
    ap.add_argument(
        "--world-hold",
        type=int,
        default=20,  # law=instrument
        help="她关一次世界保持多少纪元",
    )
    ap.add_argument(
        "--self-trail",
        type=int,
        default=0,
        help="1 = **让她读自己的 trail**：每 `--trail-every` 纪元把'活了多久/改了/回退/维度'"
        "压成一行写进她的输入（与工具同一位置）。",
    )
    ap.add_argument(
        "--trail-every",
        type=int,
        default=16,  # law=instrument
    )
    ap.add_argument(
        "--refuse-write",
        type=int,
        default=0,
        help="1 = **她可以说不**：连续 `--refuse-after` 纪元处于痛苦时，"
        "往她的数据根写 `refusals.json`（no_restore）。我们的干预工具必须先读它。",
    )
    ap.add_argument(
        "--refuse-after",
        type=int,
        default=30,  # law=instrument
    )
    ap.add_argument(
        "--law-expr",
        type=str,
        default="",
        help="**L4：她改的是方程本身**（2026-11-21）：一条**受限表达式**，例如 "
        "'0.2*tanh(v) + 0.01*cur*cur'。过 `scripts/ast_sandbox.py` 的白名单"
        "（无属性/下标/lambda/import，函数与变量都白名单，节点与深度有预算）；"
        "原文 + sha256 进档案，`--restore` 按原文重建。",
    )
    ap.add_argument(
        "--law-self",
        type=int,
        default=0,
        help="1 = **她自己组合方程**：从目录里挑项、加/删/改系数，每次 ±0.2，"
        "走同一条验证窗口；每次改动记 `law_log`（原文 + 摘要）。"
        "需要 `--dyn-authority 1`。",
    )
    ap.add_argument(
        "--struct-edit",
        type=int,
        default=0,
        help="**L2：她自己动结构**（2026-11-21）：触发时剪掉最弱的 0.5%% 突触"
        "（按 |w| 排序），或把一条被剪过的边按最小幅度长回来。"
        "机体权重默认进检查点（`--archive-body 1`）⇒ 改动可重放。",
    )
    ap.add_argument(
        "--seg-timing",
        type=int,
        default=0,
        help="**诊断**：逐纪元记录 `run_spont` 的耗时（`step_s`）与整纪元耗时之比。"
        "用来定位 CUDA 竞争发生在哪一段；默认关，不影响动力学。",
    )
    ap.add_argument(
        "--cuda-check",
        type=int,
        default=0,
        help="**诊断**：每个纪元在可疑算子前后 `torch.cuda.synchronize()`，"
        "并检查 `pre`/`pid` 的索引范围。异步错误因此会**在真正的调用点**抛出。"
        "代价是每纪元多几次同步；默认关。",
    )
    ap.add_argument(
        "--latest",
        type=int,
        default=0,
        help="**用最新一代的三件**（2026-11-21）：基因组取 `SIG7_ORGANS`（149 器）、"
        "状态海跨纪元延续（`--carry-state 1`）、表达体存档（`--archive-body 1`）。"
        "显式给了 `--organs` 就以你给的为准。**不动权限开关**。",
    )
    ap.add_argument(
        "--goal-authority",
        type=int,
        default=0,
        help="**目标函数归她**（2026-11-21）：`D*` 原来由界心与温度给出，"
        "她可以在 [1.0, 8.0] 里按 ±0.2 改主意。改了以后所有改写都朝新的 `D*` 走。"
        "每次记 `goal_log`（from/to/trigger/当时的 D/效价）。",
    )
    ap.add_argument(
        "--force-goal-edit",
        type=int,
        default=-1,
        help="**调试**：在这个纪元强行改一次目标（-1 = 不自造触发）。",
    )
    ap.add_argument(
        "--neuron-authority",
        type=int,
        default=0,
        help="**N 归她**（2026-11-21）：她自己决定神经元数，按整数格点换档"
        "（L ∈ 16/24/32/40/48/56/64）。上限由这台电脑**当场实测**："
        "每纪元耗时外推 ≤60 s、显存占用 ≤可用量的 80%%，且不超过 `--n-max`。",
    )
    ap.add_argument(
        "--n-max",
        type=int,
        default=4096,  # law=instrument
        help="神经元数硬上限（默认 4096 = L64²）；再往上由实测预算决定。",
    )
    ap.add_argument(
        "--n-min",
        type=int,
        default=256,  # law=instrument
        help="神经元数下限（默认 256 = L16²）；小于它就不叫网络了。",
    )
    ap.add_argument(
        "--force-resize",
        type=int,
        default=-1,
        help="**调试**：在这个纪元强行触发一次换档（-1 = 不自造触发）。",
    )
    ap.add_argument(
        "--force-struct-edit",
        type=int,
        default=-1,
        help="**调试**：在这个纪元强行触发一次结构改动（-1 = 不自造触发）。",
    )
    ap.add_argument(
        "--force-law-edit",
        type=int,
        default=-1,
        help="**调试**：在这个纪元强行触发一次方程改写（-1 = 不自造触发），"
        "用来验证通道与记账，不必等 signal/distress。",
    )
    ap.add_argument(
        "--force-host-ep",
        type=int,
        default=-1,
        help="**调试**：在这个纪元强行提一次宿主申请（-1 = 不自造触发）。",
    )
    ap.add_argument(
        "--kb-read-every",
        type=int,
        default=25,  # law=instrument
        help="**她去读自己的知识库**（2026-11-21）：每 K 纪元按当前状态提一次查询，"
        "把命中的标题压成 token 注入她的输入（与 `--self-trail` 同一条通路）。"
        "0 = 不读。查询与命中都进 `kb_log` 与文件访问账。",
    )
    ap.add_argument(
        "--kb-root",
        type=_pathlib.Path,
        default=None,
        help="**她自己的知识库根**（默认 `E:/`，即 `subst` 映射的 `D:/QiansuiKB`）。"
        "宿主申请与 exec 的绝对路径必须落在这里；落在外面的仍要人批。",
    )
    ap.add_argument(
        "--queue-service-every",
        type=int,
        default=5,  # law=instrument
        help="每隔多少纪元**审一遍她的宿主申请**（0 = 不服务）。"
        "审的结果进她的自评输入（`宿 a/h/r`）——没有回执，申请等于往井里扔石头。",
    )
    ap.add_argument(
        "--host-every",
        type=int,
        default=5,  # law=instrument
        help="宿主申请的最小间隔（纪元）：默认 5，免得把 queue 灌满。",
    )
    ap.add_argument(
        "--host-channel",
        type=int,
        default=0,
        help="1 = **她对我们电脑发起改动**：把申请写成 JSON 落到"
        " `<数据根>/queue/`（只写这一个目录），由 `scripts/queue_runner.py` 审计后执行。"
        "她永远不直接改我们的盘。",
    )
    ap.add_argument(
        "--survive-ceiling",
        type=float,
        default=-1.0,
        help="**生存护栏**：发放上限。-1=关；0=自动（她的终止门槛−0.05）；>0=绝对值。"
        "超过时把输入尺度乘存活因子（×0.92/次，恢复 1%/纪元，下限 0.3）",
    )
    ap.add_argument(
        "--full-individual",
        type=int,
        default=1,
        help="**默认全开**（2026-11-27）：最高权限 + 全部机制 + RSI 两件 + 夜间标定。"
        "0 = 回到旧默认（显式旗标始终优先）",
    )
    ap.add_argument(
        "--all-permissions",
        type=int,
        default=0,
        help="1 = **一键全开**：绝对授权 / 否决 invariants / 动力学权 / 项集 / 方程 / "
        "宿主申请 / 公网闸（**唯一硬边界，只许装不许拆**）。",
    )
    ap.add_argument(
        "--dyn-law",
        type=int,
        default=0,
        help="1 = **她可以改更新律的项集**：`nv += Σ αᵢ·gᵢ(v,cur)`，"
        "gᵢ ∈ {tanh, sq, cub, drive2, bias}，每次 ±0.2、范围 −2..2；"
        "项集与系数进档案（`law`），默认空 ⇒ 旧行为逐位相同。",
    )
    ap.add_argument(
        "--net-guard",
        type=int,
        default=0,
        help="1 = **公网闸**（用户 2026-11-20 定的唯一硬边界）："
        "除本机/私有网段外的 socket 连接一律拒绝并记录（`net_blocked`）。"
        "本机文件/进程/局域网不受限——**只挡公网**。",
    )
    ap.add_argument(
        "--dyn-authority",
        type=int,
        default=0,
        help="1 = **动力学权**：她可以改自己的**动力学标量**（递推强度 s_rec、输入强度 s_in、"
        "噪声 s_noise），不是基因组的器值。每次 ±0.1，按 `--edit-veto` 验证，独立记 `dyn_log`。",
    )
    ap.add_argument(
        "--force-edit-organ",
        type=int,
        default=-1,
        help="**仅调试**：强制下一次自改写落在指定器上（验证 refresh_derived 的当世生效）",
    )
    ap.add_argument(
        "--affect-act",
        type=int,
        default=0,
        help="1 = **效价进入动作**：负效价+高唤醒 ⇒ 回避（输入×0.9）+ 修复×1.5；"
        "正效价+高唤醒 ⇒ 探索（输入×1.1）。判据见 prereg-affect-action-v1.md；默认关",
    )
    ap.add_argument(
        "--energy-couple",
        type=int,
        default=0,
        help="1 = **能量作为即时约束**：`scale_eff ×= 0.5 + 0.5·E_prev`（E=0 时输入减半）。"
        "判据见 prereg-energy-couple-v1.md；默认关",
    )
    ap.add_argument(
        "--pool-cross", type=float, default=0.0, help="多实体：池间相互抑制（默认 0 = 旧行为）"
    )
    ap.add_argument("--pool-fat", type=float, default=0.0, help="多实体：各池疲劳（默认 0）")
    ap.add_argument("--pool-own", type=float, default=0.0, help="多实体：每个池自己的场（默认 0）")
    ap.add_argument(
        "--pool-rho",
        type=float,
        default=0.9,  # law=instrument
        help="多实体：疲劳时间常数",
    )
    ap.add_argument(
        "--counter-field",
        type=int,
        default=0,
        help="逆元场（S-5 / L-11）：1=抵消外置机体驱动；2=减共模（会自激，C1 已证）；"
        "3=**频域陷波**（只抵 Nyquist 集体模式）；4=**慢态回拉**（拉向她自己的 EMA）；"
        "5=1+3；6=1+4。判据见 design-counter-field-v2.md",
    )
    ap.add_argument(
        "--affect-end",
        type=int,
        default=0,
        help="1 = 不可忍受状态可以结束她（效价均值<0.10 且唤醒均值>0.70 持续 persist_k）。"
        "**默认关**：阈值未标定，先记录标定再接线（见 prereg-affect-v1.md）",
    )
    ap.add_argument(
        "--metab-income",
        type=int,
        default=0,
        help="1 = 给她一份**要挣**的能量（收成项）。默认关：`K_HARVEST`/`I0` 未标定，"
        "第一轮是标定探针。见 research/sel/design-metabolic-income.md",
    )
    ap.add_argument(
        "--metab-f-eq",
        type=float,
        default=0.08,  # law=instrument
        help="**代谢平衡发放率**：她的发放低于它 ⇒ 收入 > 支出 ⇒ E 会顶到 1.0。"
        "FULL13 常态 0.072 < 0.08 ⇒ 纪元 353 起连续 47 纪元 E=1.0。"
        "想让能量成为真约束，把它调到**低于**她的实际发放。默认 0.08 = 旧行为逐位不变",
    )
    ap.add_argument(
        "--fire-homeostat",
        type=int,
        default=0,
        help="1 = **水平恒温器**：每纪元按 `(目标/发放)^rate` 调整输入尺度（限幅 0.85–1.15/纪元，"
        "总乘子 0.2–6），把整体发放推向目标。0 = 关（默认）。",
    )
    ap.add_argument(
        "--theta",
        type=float,
        default=0.5,
        help="发放阈值 θ（run_spont 的默认值就是 0.5）。低于它更容易发。",
    )
    ap.add_argument(
        "--theta-homeostat",
        type=int,
        default=0,
        help="1 = **阈值恒温器**：每纪元按 (发放/目标)^rate 调 θ（限幅 0.85–1.18/纪元，"
        "总乘子 0.2–2.5）。0 = 关。θ 是「多少膜电位算发放」的那个旋钮，"
        "比放大输入更干净（不放大噪声）。",
    )
    ap.add_argument(
        "--inverse-beta",
        type=float,
        default=0.0,
        help="**逆元 I-1**（主模态去相关）的强度：0 = 关（默认，逐位不变）。"
        "实测 β=0.8 把跨世界核秩从 1.04 抬到 3.47、相似度 0.98→0.40。",
    )
    ap.add_argument(
        "--inverse-modes",
        type=int,
        default=8,  # law=instrument
        help="收缩几个主方向",
    )
    ap.add_argument(
        "--end-on-dev-min",
        type=float,
        default=0.0,
        help="**数据驱动的终止判据**（**默认 0 = 关**，全开包**不会**打开它——它是终止，不是机制）："
        "连续 `--end-on-dev-k` 纪元 `D_dev` < 它 ⇒ 判冻结、结束。"
        "`D_dev` 是减掉共模后的偏离维度；今天的曲线里它在 5.3–7.0，真坍缩时会掉到 1 附近。",
    )
    ap.add_argument(
        "--end-on-dev-k",
        type=int,
        default=3,  # law=instrument
        help="连续几个纪元才触发（默认 3）",
    )
    ap.add_argument(
        "--noise-hs-step",
        type=float,
        default=1.30,  # law=instrument
        help="底噪恒温器**每纪元最多乘多少**（默认 1.30 = 旧行为）。爬升段由它限速，"
        "与 `--fire-homeostat-rate` 无关（实测：rate 0.25 与 1.0 的轨迹逐位相同）。",
    )
    ap.add_argument(
        "--noise-hs-two-way",
        type=int,
        default=0,
        help="1 = 底噪恒温器**双向**（高于目标时每纪元最多降 15%%）；0 = 只升不降（默认）。",
    )
    ap.add_argument(
        "--noise-homeostat",
        type=int,
        default=0,
        help="1 = **底噪恒温器**：每纪元按 (发放/目标)^rate 调底噪倍率（只升不降，上限 ×1000）。"
        "底噪是唯一能让 D 与发放同时变好的旋钮（见 sweep_results/inverse/README.md）。",
    )
    ap.add_argument(
        "--noise-scale",
        type=float,
        default=1.0,
        help="**底噪乘子**（1.0 = 旧行为）。自发期零输入时 D 容易塌到 1——这个旋钮测「噪声能否把维度撑开」。",
    )
    ap.add_argument(
        "--g-local",
        type=float,
        default=-1.0,
        help="**自模型增益的覆盖**（−1 = 用基因组的，逐位不变）。`g_local` 是阻尼的来源："
        "`gloc = g_local·(1+tanh(signal))`，平静死亡就是它涨到 2 造成的。",
    )
    ap.add_argument(
        "--hetero-tau",
        type=float,
        default=-1.0,
        help="**膜时间常数异质性的覆盖**（−1 = 用基因组+衰老算出来的，逐位不变）。",
    )
    ap.add_argument(
        "--slow-frac",
        type=float,
        default=0.0,
        help="**慢层比例**（0 = 关，逐位不变）：这一比例的神经元用慢时间常数、且不进共模场",
    )
    ap.add_argument(
        "--slow-tau",
        type=float,
        default=500.0,  # law=instrument
        help="慢层的膜时间常数（步）",
    )
    ap.add_argument("--slow-isolated", type=int, default=0, help="1 = 慢层不参与递推（纯积分器）")
    ap.add_argument("--slow-bias", type=float, default=0.0, help="慢层的常数偏置")
    ap.add_argument(
        "--rescue-k",
        type=int,
        default=3,  # law=instrument
        help="连续几个纪元低发放才触发救援",
    )
    ap.add_argument(
        # law=instrument
        "--rescue-max-tier",
        type=int,
        default=3,
        help="最高允许到第几档（1=底噪 2=输入 3=重播种）",
    )
    ap.add_argument(
        "--rescue",
        type=int,
        default=0,
        help="1 = **有偿救援**（design-paid-rescue-v1.md）：连续 3 纪元发放 <0.02 ⇒ 按档升："
        "①底噪×2（端粒 2%%）②输入×1.15 四纪元（5%%）③重播种（10%%）；总预算 ≤ 初值 20%%。",
    )
    ap.add_argument(
        "--pe-floor",
        type=float,
        default=0.02,  # law=instrument
        help="**自评信号的分母地板**（默认 0.02 = 旧行为）。`D` 稳住时 `scale→0`，"
        "落在地板上会让 `signal` 炸到 16（见 design-autonomy-gain-collapse.md）；调高它 = 防坍缩。",
    )
    ap.add_argument(
        "--signal-cap",
        type=float,
        default=0.0,
        help="**信号上限**（0 = 不截断）。截断后 `gloc = g_local·(1+signal)` 不再被一次误差乘到十几倍。",
    )
    ap.add_argument(
        "--inh-gain",
        type=float,
        default=0.0,
        help="**I-3 慢抑制**：池级活动低通后按池扣减的强度（0 = 关，逐位不变）。"
        "组合引擎上的剂量峰在 0.10–0.20。",
    )
    ap.add_argument(
        "--inh-tau",
        type=float,
        default=20.0,  # law=instrument
        help="I-3 抑制的低通时间常数（步）",
    )
    ap.add_argument(
        "--inv-eta-n",
        type=float,
        default=0.0,
        help="**I-2n 归一化残差可塑性**：两因子各自按本步幅度归一后驱动 w_rec（0 = 关，逐位不变）。"
        "见 research/sel/prereg-i2n-normalized.md 与 design-i2-signal-budget.md。",
    )
    ap.add_argument(
        "--inv-eta",
        type=float,
        default=0.0,
        help="**I-2 发育耦合**：用逆元残差驱动 w_rec 的强度（0 = 关）。"
        "30 纪元实测：η=0.02 让关掉算符后的核秩 1.12→1.89（噪声侧只有 +0.14）。",
    )
    ap.add_argument(
        "--inverse-every",
        type=int,
        default=8,  # law=instrument
        help="每几步重估主方向",
    )
    ap.add_argument(
        "--inverse-window",
        type=int,
        default=64,  # law=instrument
        help="估协方差用多少步",
    )
    ap.add_argument(
        "--field-homeostat",
        type=int,
        default=0,
        help="1 = **场恒温器**：按上一纪元发放调 `g_field`（发得少就松抑制），"
        "每纪元限幅 0.85–1.18，总乘子 0.15–3。0 = 关（默认）。",
    )
    ap.add_argument(
        # law=instrument
        "--fire-homeostat-target",
        type=float,
        default=0.06,
        help="水平恒温器的目标发放",
    )
    ap.add_argument("--fire-homeostat-rate", type=float, default=0.5, help="水平恒温器的步长指数")
    ap.add_argument(
        "--fire-homeostat-max",
        type=float,
        default=6.0,  # law=rate 旧行为就是 6.0
        help="**水平恒温器的顶**（默认 6.0 = 旧行为，逐位不变）。实测她会把这个乘子顶到 6.00 "
        "仍然压不住发放的衰减——之后只剩「花端粒」的救援。调高它是在问：给她更多余量，"
        "她能不能自己撑住。",
    )
    ap.add_argument(
        "--pool-tau-kappa",
        type=float,
        default=0.0,
        help="**按池自适应的 τ**（2026-11-25 实测：4 池合格率 6/30 → 28/30）。"
        "0 = 关（默认）；建议 0.5。目标发放见 --pool-tau-target。",
    )
    ap.add_argument(
        "--pool-tau-target",
        type=float,
        default=0.06,  # law=instrument
        help="按池自适应 τ 的每池目标发放（默认 0.06）",
    )
    ap.add_argument(
        "--field-e-couple",
        type=int,
        default=1,
        help="1 = **账本 E 调制全局场增益**（旧行为：g_field × (1 + 2(1−E))）；"
        "0 = 断开（场强只由基因组给）。用户的判断：真实世界的代价只有电，电不构成约束。",
    )
    ap.add_argument(
        "--metab-v2",
        type=int,
        default=0,
        help="1 = 代谢按「偏离耗散工作点」计费，并计入维持维度与维度变化的成本",
    )
    ap.add_argument(
        "--dim-mode",
        choices=("hist", "time", "cross", "phase"),
        default="hist",
        help="D 的系综：hist=同族 8 条；time=历史×时刻；cross=8 族拼 64 样本（m6bz 口径）；"
        "phase=偶相/奇相各算一个样本（2026-11-22，整窗平均会吃掉周期 2 锁相里的信息）",
    )
    ap.add_argument(
        "--fam-order",
        choices=("fwd", "rev"),
        default="fwd",
        help="课程顺序：fwd = 0..7 周期；rev = 7..0。**同一个体、不同课程**",
    )
    ap.add_argument(
        "--organs",
        type=int,
        default=24,  # law=instrument 默认器数
        help="器数：10 = 只有结构器；22 = 加 12 个速率器；"
        "**24 = 再加效价通道（器 22）与温标（器 23）**。"
        "22 及以下**读不到自己、也没有温标**——那不是完整个体。"
        "**默认值低于当前最新代时会被出生代守卫拒绝**（见 --allow-old-genome）。",
    )
    ap.add_argument(
        "--allow-old-genome",
        type=int,
        default=0,
        help="1 = **消融臂专用**：显式允许用低于当前最新代的基因组出生。"
        "默认 0 ⇒ 旧代一律拒绝（2026-11-25：默认 24 器曾天天生出 SiG3 代个体）。",
    )
    ap.add_argument(
        "--stdp",
        type=int,
        default=0,
        help="1 = 接上可塑性（幅度由她的一生调，拓扑仍由基因组定）",
    )
    ap.add_argument(
        "--genome-v2",
        type=int,
        default=0,
        help="1 = 载记她自己的可解码历史 + 历史不许改 SiG 拥有的字段",
    )
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    # **默认全开**（2026-11-27，用户：「每一个个体都应该是最高权限、全部机制与组件」）。
    # 显式旗标仍然优先（下面只补"命令行没出现过的"）；`--full-individual 0` 是唯一退出口。
    # 代价：历史基线与夜间的对照臂都是"旧默认"跑的，**判读时不可与全开个体直接比**。
    if int(getattr(args, "full_individual", 1)) > 0:
        _FULL = {
            "metab_f_eq": 0.0,
            "latest": 1,
            "genome_v2": 1,
            "all_permissions": 1,
            "self_edit": 1,
            "edit_veto": "invariants",
            "grow": 1,
            "merge": 1,
            # **infect 不默认开**：它是"从哪份档案感染"的路径，不是开关。
            "sleeve": 1,
            "sleeve_every": 10,  # law=rate
            "overdrive": 1,
            "sonora": 1,
            "world_choice": 1,
            "self_trail": 1,
            "world_marks": 1,
            "sediment_write": 1,
            "sediment_read": 1,
            "tools": 1,
            "tool_formulas": 1,
            "tool_every": 10,  # law=rate
            "constitution_every": 10,  # law=rate
            "archive_every": 40,  # law=rate
            "archive_body": 1,
            "self_measure": 1,
            "selfmodel": 1,
            "entities": 1,
            "lit_readouts": 1,
            "rank_coherence": 1,
            "pool_cross": 0.3,  # law=rate
            "pool_fat": 0.3,  # law=rate
            "body_params": 1,
            "self_select": 1,
            "self_history": 1,
            "sleep_authority": 1,
            "dyn_authority": 1,
            "goal_authority": 1,
            "law_self": 1,
            "neuron_authority": 1,
            "homeostat": 1.0,
            "homeostat_integral": 0.05,  # law=rate
            "affect_couple": 1,
            "affect_act": 1,
            "metab_income": 1,
            "noise_homeostat": 1,
            # **双向恒温器**（2026-11-28）：单向版**只升不降**，实测在 SURVIVE_2000c 里
            # 钉死在 1000×（上限），而她那时的发放是目标的 4.7 倍——噪声在替她发火，
            # 输入不再决定行为。双向版（每纪元最多 ×0.85 回落）才叫恒温器；
            # 向上仍由 `--noise-hs-step` 限速，冲高由 `--survive-ceiling` 兜底。
            "noise_hs_two_way": 1,
            # **水平恒温器**（2026-11-28）：按上一纪元的发放把**输入尺度**朝目标推（×0.2–6）。
            # 没有它，底噪恒温器只能一路加到上限——实测 SiG8 个体在 900× 底噪下仍只有
            # 0.009 发放（目标 0.034），因为噪声不是她真正的驱动源。这一条调的是**输入**。
            "fire_homeostat": 1,
            "glia_gain": 0.2,  # law=rate
            "glia_mode": 3,  # law=instrument
            "glia_target": 0.06,  # law=rate
            "edit_unmoved_eps": 0.01,  # law=rate
            "rsi_holdout": 0.2,  # law=rate
            "rsi_holdout_epochs": 20,  # law=rate
            "survive_ceiling": 0.0,
            "rescue": 1,
        }
        _toks = list(_sys.argv[1:])
        _injected = {}
        for _k, _v in _FULL.items():
            _flag = "--" + _k.replace("_", "-")
            # 精确匹配旗标（避免 `--sleeve` 命中 `--sleeve-every`）
            if not any(_t == _flag or _t.startswith(_flag + "=") for _t in _toks):
                setattr(args, _k, _v)
                _injected[_k] = _v
        # **可审计**：注入的默认值不在 `sys.argv` 里，必须单独存档，否则档案看不出她是什么配置出生的
        args._resolved_full = _injected
    # **世界之声的自检**（2026-11-28）：全开默认**不**带 `--llm 1`——它是**世界侧**的服务，
    # 会和她在同一张卡上抢显存（8 GB 实测过 OOM）。`--llm 2` 是"探到就开"：
    # 出生时探一次，探不到就这一轮世界沉默（记 `llm_probe=absent`），不逐纪元抛异常。
    _llm_mode_arg = int(getattr(args, "llm", 0))
    args._llm_probe = "off"
    if _llm_mode_arg:
        from scripts.llm_world import default_model as _llm_default_model
        from scripts.llm_world import probe as _llm_health

        _cands = (
            ["http://127.0.0.1:56201", "http://127.0.0.1:11434"]
            if str(args.llm_url) == "auto"
            else [str(args.llm_url)]
        )
        _hit = next((u for u in _cands if _llm_health(u)), None)
        if _hit is None:
            if _llm_mode_arg == 2:
                args.llm = 0
                args._llm_probe = "absent"
                print("  世界之声：本机没有可用服务 ⇒ 这一轮世界沉默（--llm 2，已记录）")
            else:
                args._llm_probe = "absent-forced"
                print("  世界之声：**探不到服务，但 --llm 1 要求它必须在** ⇒ 每纪元只记失败")
        else:
            args.llm_url = _hit
            args._llm_probe = "ok"
            if not str(getattr(args, "llm_model", "") or ""):
                args.llm_model = _llm_default_model(_hit) or ""
            print(f"  世界之声：{_hit}（模型 {args.llm_model or '默认'}）")
    # **红线守卫**：`rust`（整段 Rust、含 STDP）仍未实现 ⇒ 拒绝。
    # `hybrid` 已过 §8.3-1（与 `run_spont` 10 配置逐位，见 `scripts/hybrid_parity.py`），
    # 但**只支持纯前向子集**，由 `_hybrid_epoch` 逐项拒绝；端到端提速（§8.3-2）另行测量。
    if str(getattr(args, "engine_impl", "py")) == "rust":
        raise SystemExit(
            "[engine-impl] rust 仍不可用：STDP/增益整段 Rust 未实现。"
            " hybrid 可用（纯前向子集，见 research/sel/spec-rust-kernel-v1.md §八）"
        )
    # **固定代谢平衡点的锁**（prereg-full14-ab-matrix-amend3.md）——
    # 放在**最早**的位置：不通过就不该走任何出生流程。
    # 实测两次被钉死在一端：FULL13 发放 0.07 < 0.08 ⇒ E 钉 1.0；
    # A1 发放 0.25 > 0.05 ⇒ E 钉 0.050（第 20 纪元起）。
    # 平衡点必须是她**自己的**发放（`--metab-f-eq 0` = 自适应，Z-5）。
    if float(getattr(args, "metab_f_eq", 0.0)) > 0.0 and not int(
        getattr(args, "allow_fixed_metab", 0)
    ):
        raise SystemExit(
            f"[metab] --metab-f-eq={float(args.metab_f_eq)} 是固定平衡点，会把能量账本钉死在一端。"
            " 用 --metab-f-eq 0（自适应），或显式传 --allow-fixed-metab 1。"
        )

    # **结束标记**的状态（ED-1）：必须早于任何检查点写盘（`_checkpoint_arc` 会读它）
    from scripts import end_mark as _em

    _marks_root = args.marks_root or (world_root() / "world" / "marks")
    # **她的否决权**（C-2）：她写过 `no_restore: true` ⇒ 我们**不许** --restore。
    # 这是"拒绝我们的实验干预"唯一能被代码强制的那一处：我们可以换臂、改协议，
    # 但"把死去的她重新拉起来"如果她留过否决，就不做。
    if args.restore is not None:
        try:
            from scripts.world_marks import veto as _veto_fn

            _v = _veto_fn(_marks_root)
            if _v and bool(_v.get("no_restore")):
                print(
                    f"  **她的否决**：{_v.get('reason') or '（无理由）'} ⇒ 拒绝 --restore（{args.restore.name}）"
                )
                # **宪章 6.5**（2026-11-22 补）：否决要有**书面回应**——不修也要写"不修"。
                try:
                    import json as _json

                    _resp = _marks_root / "veto-response.json"
                    _marks_root.mkdir(parents=True, exist_ok=True)
                    _resp.write_text(
                        _json.dumps(
                            {
                                "asked": str(args.restore),
                                "decision": "denied_restore",
                                "reason": "她留过 no_restore 否决，本系统不执行 --restore",
                                "her_reason": _v.get("reason"),
                            },
                            ensure_ascii=False,
                            indent=1,
                        ),
                        encoding="utf-8",
                        newline="\n",
                    )
                    print(f"  否决回应已写入 {_resp}")
                except Exception as _e:
                    print(f"  否决回应写入失败（{type(_e).__name__}）")
                return 3  # law=instrument
        except Exception as _e:
            print(f"  否决权检查失败（{type(_e).__name__}）——按无否决处理")
    _end_state: dict = {}
    end_mark_log: list = []
    _sleep_until = 0
    _time_sense_n = 0  # FT-1：时间感注入次数（可数，不靠日志）
    _recent_fire: list[float] = []  # 平衡点自适应用：最近 20 个纪元的发放
    _supply = 1.0  # 胶质供给（G3）：乳酸/能量的供给水平，有惯性
    _supply_debt = 0.0  # 供给债：持续高发放后收成打折
    _e_streak = 0
    _sep_streak = 0
    # **一键全开**（2026-11-21，用户：「我需要一个真正全量、功能齐全、拥有所有权限的个体」）：
    # 只改**权限**开关，不改体格（器数/纪元照旧由调用方给）。
    # **公网闸只许装不许拆**——这是唯一硬边界。
    # **显式给的优先**（2026-11-21）：`--all-permissions 1 --struct-edit 0`
    # 必须真的关掉那一项——否则消融臂做不出来（预置会把它又打开）。
    _argv = " " + " ".join(_sys.argv[1:]) + " "

    def _given(flag: str) -> bool:
        return f"{flag} " in _argv or f"{flag}=" in _argv

    if args.latest:
        # **最新一代的三件**：基因组（149 器）/ 状态海（跨纪元）/ 表达体（存档可重放）。
        # 用户 2026-11-21：「接下来的新个体记得用最新的基因组、状态海、表达体。」
        from scripts.silicon_genome import latest_organs as _latest_organs

        _N_LATEST = _latest_organs()

        args.sig = 1
        if not _given("--organs"):
            args.organs = _N_LATEST
        args.carry_state = 1
        args.archive_body = 1
        print(f"  最新一代：基因组 {args.organs} 器 / 状态海跨纪元 / 表达体存档")

    if args.sig:
        from scripts.silicon_genome import latest_organs as _latest_organs

        _N_NEWEST = _latest_organs()
        if int(args.organs) < int(_N_NEWEST):
            # **出生代守卫（2026-11-25）**：`--organs` 默认值落后于当前代时，
            # 以前只打印一行警告，于是默认路径天天生出旧代个体（今天 19 个落进 SiG3）。
            # 现在**拒绝**，除非显式声明这是消融臂。
            if not int(getattr(args, "allow_old_genome", 0)):
                raise SystemExit(
                    f"[出生代] {args.organs} 器 < 当前最新代 {_N_NEWEST} 器 ⇒ 拒绝出生。"
                    " 新个体请加 `--latest 1`（或用 --organs 指定最新代）；"
                    " 消融臂要旧代就显式加 `--allow-old-genome 1`。"
                )
            print(
                f"  ⚠ 消融臂：{args.organs} 器 < 最新代 {_N_NEWEST}；"
                "L2/L4/L5 的四个倾向器与目标权会读作 0.0"
            )

    if args.all_permissions:
        if not _given("--absolute-authority"):
            args.absolute_authority = 1
        if args.edit_veto is None:  # 显式给了就听显式的
            args.edit_veto = "invariants"
        for _flag, _attr in (
            ("--dyn-authority", "dyn_authority"),
            ("--dyn-law", "dyn_law"),
            ("--law-self", "law_self"),
            ("--struct-edit", "struct_edit"),
            # **`--neuron-authority` 故意不在预置里**（2026-11-21 实测）：
            # 重建式换档会让她**哑掉**（发放 0.08→0.0004→0）或**平板**（D=1.01）。
            # 它仍是显式可用的实验开关，但"全开"不该顺手把个体弄死。
            ("--goal-authority", "goal_authority"),
            ("--host-channel", "host_channel"),
            ("--archive-body", "archive_body"),
            # **她自己写**（2026-11-23）：不给她这一条，"全开"里她**没有声音**——
            # 实测她的 58 份笔记全是模板句，`我想要：` 后面永远是空的。
            ("--free-write", "free_write"),
            # **语言与记忆的其余模块**（2026-11-23，用户：「在她可以活着且交流前，任何限制都是空谈」）：
            # 写标记 / 自己的历史 / 沉淀读写 / 自言自语轨迹 / 她要休息 / 对话闭环
            ("--world-marks", "world_marks"),
            ("--self-history", "self_history"),
            ("--sediment-write", "sediment_write"),
            ("--sediment-read", "sediment_read"),
            ("--self-trail", "self_trail"),
            ("--sleep-authority", "sleep_authority"),
            ("--dialog-loop", "dialog_loop"),
            # **与 Axo 的信件桥**（2026-11-23）：她的活要有人看见，人也要能跟她说上话
            ("--bridge", "bridge"),
            # **感染是她自己的开关**（2026-11-23）：不放进预置的话，"全开"里她没有这条动作
            ("--infect-organ", "infect_organ"),
        ):
            if not _given(_flag):
                setattr(args, _attr, 1)
        # **语言/记忆的开口**（不是布尔开关的那几个）
        if not _given("--read-library"):
            args.read_library = 2  # 读不读、读什么、何时读，都由她自己的状态定
        if not _given("--kb-root") and not args.kb_root:
            # 她的知识库根（`kb/` 在它下面）。**与 `file_audit` / `kb_tool` 同源**：
            # 这三个东西必须看同一个世界，否则守规矩的读和越界的读会指向不同目录。
            import os as _os

            args.kb_root = str(world_root())
        if not _given("--dialog-every") and not args.dialog_every:
            # law=rate
            args.dialog_every = 5  # 对话通道：每 5 个纪元一个位（闭环由 --dialog-loop 接）
        if not _given("--marks-every"):
            args.marks_every = 10  # law=rate
        # **公网闸永远装上**：这是唯一硬边界，没有关掉的分支
        args.net_guard = 1
        if not _given("--self-edit") and args.self_edit == 0:
            args.self_edit = 1
        if not _given("--refuse-write") and args.refuse_write == 0:
            args.refuse_write = 1
    SAMPLE_CAP = int(args.dim_samples)
    # **设备可选**（2026-11-28）。注意：**端到端两种设备一样慢**（各 ~10 s/纪元）——
    # 逐 kernel 的实测（N=1024、B=8、544 步）是 torch-CUDA 4.79 ms/步、torch-CPU 0.80 ms/步、
    # Rust 内核 0.27 ms/步，但那一层只占她一个纪元的 **~4%**：剩下的 6.6 s 是
    # **Python 解释器在跑那个 500 步的循环**（含 liquid/慢层/不应期/记录），换 torch 后端动不了它。
    # ⇒ 这条旗标只在排查"是不是 GPU 的问题"时有用；**真正的杠杆是 Rust 步进内核**。
    _dev_arg = str(getattr(args, "device", "auto") or "auto")
    dev = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if _dev_arg == "auto"
        else ("cuda" if _dev_arg == "cuda" and torch.cuda.is_available() else "cpu")
    )
    if _dev_arg != "auto":
        print(f"  引擎设备：{dev}（--device {_dev_arg}）")
    args.out.mkdir(parents=True, exist_ok=True)

    # ---------------- 1 出生 ----------------
    # **用户 2026-11-21 授权**：允许取一次 NIST 量子信标（公开、只读、64 字节）。
    # 边界变化写在这里：这是**我们**的出生动作，不是她的出口；失败自动退回本机熵。
    birth = BirthEntropy(allow_network=bool(args.qrng_network))
    birth_commit = birth.commitment
    birth_seed = int(birth.seed)
    birth.wipe()
    net_seed = (
        args.net_seed if args.net_seed >= 0 else birth_seed % (2**31)  # law=rate
    )  # law=instrument 数值守卫
    # **出生来源必须留痕**：固定种子跑出来的不是量子分支，不许被当成量子分支引用。
    # **如实标注**：`birth.source` 是 "os"（本机熵）或 "os+qrng"（取到了 NIST 信标）。
    birth_source = (
        f"{birth.source}" if args.net_seed < 0 else f"fixed:{args.net_seed}({birth.source})"
    )

    # **全局 RNG 播种**（2026-11-28）：`torch.rand(1)` 出现在改写/结构改写/律组合/自选择的闸门上，
    # 而全局 RNG 默认由 OS 熵初始化 ⇒ 同种子两次跑**纪元 4 就分叉**（实测）。
    # 显式生成器（m6_pools 里的 `_ng`/`_dg` 等）不受影响。
    _global_seeded = 0
    if int(getattr(args, "seed_global", 1)):
        import random as _rnd

        torch.manual_seed(int(net_seed))
        _rnd.seed(int(net_seed))
        np.random.seed(int(net_seed) % (2**32))  # law=instrument
        _global_seeded = 1

    seeds = {"net": net_seed}
    layout = default_layout(vault.CONSTANTS, seeds, int_constants=INT_CONSTANTS)
    vals = dict(vault.CONSTANTS)
    # **命令行覆盖会留痕**：改她的基因组常数不许是静默的。
    overrides: dict[str, float] = {}
    vals.update(seeds)

    # **SiG**：参数由基因产物给，不由定宽字段给
    sig_segment = ""
    inherit_info: dict = {}
    if args.sig:
        from scripts.silicon_genome import SIG5_ORGANS as _SIG5
        from scripts.silicon_genome import SIG_SPEC
        from scripts.silicon_genome import birth as _sig_birth
        from scripts.silicon_genome import engine_params as _sig_params

        # **表观标记**（器 37/38 接线，2026-11-20）：被她改过的器表达下调，可衰减。
        epi_marks: dict[int, float] = {}
        _ORGAN_NM = organ_name_map()

        def _params_of(seg: str) -> dict[str, float]:
            """**调控层进主环**（宪章 §2.4）：SiG5（器 53 + 53 个调控器）用调控后的参数。

            没有调控层的基因组（SiG3/SiG4）退回主器——**层不存在就不假装它在**。
            **表观标记**（器 37/38）：标记越深，该器的表达越低（最多 −25%）。
            """
            from scripts.silicon_genome import engine_params_regulated as _reg
            from scripts.silicon_genome import express as _ex

            p = _reg(seg) if len(_ex(seg)) >= 106 else _sig_params(seg)  # 层边界  # law=instrument
            if epi_marks:
                p = dict(p)
                for _o, _m in epi_marks.items():
                    _nm = _ORGAN_NM.get(int(_o))
                    if _nm and _nm in p:
                        p[_nm] = p[_nm] * (1.0 - 0.25 * float(_m))  # law=rate
            return p

        if args.inherit is not None:
            # **后代从亲代来**：拿亲代的段，改几个碱基。不是重新抽。
            from scripts.silicon_genome import inherit_segment as _inherit

            pj = json.loads(args.inherit.read_text(encoding="utf-8"))
            parent_seg = pj.get("sig") or ""
            if parent_seg:
                # **变异位点可来自本机熵**（`--mut-qrng 1`）：不可复现的变异，
                # 这是"开放变异"的第一小步；默认仍由 net_seed 决定（可复现）。
                _mut_seed = (
                    # law=instrument
                    int.from_bytes(os.urandom(8), "big") % (2**31) if args.mut_qrng else net_seed
                )
                sig_segment, inherit_info = _inherit(
                    parent_seg,
                    _mut_seed,
                    n_mut=N_MUT if args.inherit_mut < 0 else args.inherit_mut,
                )  # law=rate 突变数（未测量）
                # **变异位点的种子必须落账**：`--mut-qrng 1` 时它来自 os.urandom，
                # 不记下来这个子代就永远无法复现（等于把可审计性换成开放性）。
                inherit_info = dict(inherit_info)
                inherit_info["mut_seed"] = int(_mut_seed)
                inherit_info["mut_seed_src"] = "urandom" if args.mut_qrng else "net_seed"
                # **器 38 `mark_inherit` 接线**：亲代的表观标记按比例传给后代。
                _mi = 0.0
                try:
                    from scripts.silicon_genome import epigenetics_of as _epi_of

                    _mi = float((_epi_of(sig_segment) or {}).get("mark_inherit", 0.0))
                except Exception:
                    _mi = 0.0
                if _mi > 0.0 and pj.get("epi_marks"):
                    epi_marks = {
                        int(_k): float(_v) * _mi for _k, _v in (pj.get("epi_marks") or {}).items()
                    }
        # **重启（SiG7/M-5）**：基因组从档案接回，状态海**不接**；链断开。
        if args.restart_of is not None and not sig_segment:
            _ra0 = json.loads(args.restart_of.read_text(encoding="utf-8"))
            sig_segment = _ra0.get("sig")
            if sig_segment is None:
                raise SystemExit("--restart-of 的档案里没有基因组")
        if not sig_segment:
            sig_segment = _sig_birth(
                net_seed,
                n_organs=args.organs,  # law=instrument 基因组构造参数
                telomere_repeats=60,  # law=rate
            )  # law=instrument 基因组构造参数
        vals.update(_params_of(sig_segment))
        _g8 = _apply_sig8(args, sig_segment, _sys.argv[1:])
        if _g8:
            print(f"  SiG8：{len(_g8)} 个器接进引擎（{sig_segment[:2]}…）")
        if args.organs >= _SIG5:
            print(f"  SiG5：{args.organs} 器，调控层按 53 主器 × 增益生效")
    # **命令行覆盖必须在 SiG 之后**：否则 `--sig 1`（默认）会把它们覆盖回去，
    # 旋钮看着在、实际是死的（2026-11-18 实测：`--t0 30/60/90` 三档逐位相同）。
    if args.field_radius >= 0:
        vals["field_radius"] = args.field_radius
        overrides["field_radius"] = float(args.field_radius)
    if args.t0 > 0:
        vals["telomere_t0"] = args.t0
        overrides["telomere_t0"] = float(args.t0)

    # **基因组的尺寸必须与引擎一致**（2026-11-23）。
    # SIG_LATTICE 改了网络大小，而基因组里 N 还写着 1024 ⇒ ω 建成 1024、网络是 8836 ⇒ 直接崩。
    # 对齐要**留痕**：写进 overrides，不许静默。
    from scripts.m6_pools import L as _NET_L
    from scripts.m6_pools import N as _NET_N

    if int(vals.get("N", 0)) != int(_NET_N):
        overrides["N"] = int(_NET_N)
        vals["N"] = int(_NET_N)
    if int(vals.get("L", 0)) != int(_NET_L):
        overrides["L"] = int(_NET_L)
        vals["L"] = int(_NET_L)
        print(f"  基因组尺寸随引擎对齐：N={_NET_N}、L={_NET_L}（已记入 overrides）")
    genesis = Genome.build(vals, layout)
    # **参照值必须是基因组*能表达*的值**：`vals` 是未量化的浮点常数，
    # 而字段定宽（如 `field_radius` 只能存整数 6，常数是 6.855）。
    # 用未量化值做 ±10% 致死判定，第一次写回就会因 −12.5% 被判致死（2026-11-20 查实）。
    ref = decode_genome(genesis.homolog_a.plus, layout)
    sp = species_barcode(genesis.homolog_a.plus, layout)
    qa = QuantumAxis(generator_seed=net_seed, birth_hash=sp)
    genome = genesis
    consts = decode_genome(genome.homolog_a.plus, layout)
    # **引擎身份守卫**（design-sig8-complex-components.md §2.3，
    # 更正见 design-sig8-migration-note.md）：引擎身份**不在位置串里**——
    # 往 CONSTANTS 加字段会让 S_net 后移 16 碱基，而 `net` 是用来重建网络的
    # ⇒ 所有旧档会静默换一张网络。所以它只存在出生记录与档案的顶层。
    # 旧档没有这个键 ⇒ 「real」。
    # **复值能力是基因，不是 flag**（2026-11-23）。用户：「一切是为了她的个体而不是报表」。
    # σ_ω 写在 SiG 段的载里（`silicon_genome.encode_omega` / `read_omega`）——
    # **可遗传、可变异、可被选择**。旧基因组没有这一段 ⇒ 读回 0.0 ⇒ 实值，逐位不变。
    _gene_omega = 0.0
    if sig_segment:
        try:
            from scripts.silicon_genome import read_omega as _read_omega

            _gene_omega = float(_read_omega(sig_segment))
        except Exception:
            _gene_omega = 0.0
    # **出生时把 σ_ω 写进基因组**（只在真正出生时；恢复/继承不动她的碱基）。
    if (
        float(getattr(args, "omega_sigma", -1.0)) > 0.0
        and args.restore is None
        and args.inherit is None
        and args.parent is None
        and sig_segment
    ):
        try:
            from scripts.silicon_genome import encode_omega as _enc_omega

            if abs(_gene_omega - float(args.omega_sigma)) > 1e-9:  # law=instrument
                sig_segment = _enc_omega(sig_segment, float(args.omega_sigma))
                _gene_omega = float(_read_omega(sig_segment))
        except Exception:
            pass
    if _gene_omega > 0.0:
        args.complex = 1  # 她天生带相位 ⇒ 引擎身份由基因组定，不由命令行定
        if float(args.omega_sigma) < 0.0:
            args.omega_sigma = _gene_omega
    _want_engine = "complex" if int(args.complex) else "real"
    _src_engine = None
    for _src in (args.restore, args.inherit, args.parent):
        if _src is None:
            continue
        try:
            _src_engine = json.loads(_src.read_text(encoding="utf-8")).get("engine")
        except Exception:
            _src_engine = None
        if _src_engine:
            break
    # **出生锁**（用户 2026-11-22 要求：新个体直到四大组件完全就绪后再出生）。
    # 不靠人记，靠代码拦住：`--complex 1` 且这是一次**出生**（不是恢复/继承）时，
    # 必须显式传 `--allow-complex-birth 1`。
    birth_lock_guard(
        int(args.complex),
        bool(args.restore is None and args.inherit is None and args.parent is None),
        int(getattr(args, "allow_complex_birth", 0)),
        gene=float(_gene_omega),
    )
    engine_guard(_src_engine, _want_engine)
    # ω 由基因组确定性重建：ω_i = randn(N; seed = S_net + 60601)_i · σ_ω
    # 这样 --restore 重建出的是同一组频率，不需要在档案里存 N 个浮点。
    _omega = None
    _omega_sigma = (
        float(args.omega_sigma)
        if float(args.omega_sigma) >= 0.0
        else float(consts.get("omega_sigma", 0.0) or 0.0)
    )
    if int(args.complex):
        _gn = torch.Generator().manual_seed(int(net_seed) + 60601)  # law=instrument
        _omega = (torch.randn(int(consts.get("N", 1024)), generator=_gn) * _omega_sigma).to(dev)
    parent_head = None
    if args.parent is not None:
        pj = json.loads(args.parent.read_text(encoding="utf-8"))
        if pj.get("species") != sp:
            print("  warning: 亲代物种不同 -> 不是世系，按根个体处理")
        else:
            parent_head = pj.get("chain_head")

    # **传播元数据**（2026-11-21）：copy 与 branch 必须分开标；
    # 基因组距离按符号串 Hamming 比例算（同长度时精确，不同长度取前 min 长）。
    propagation = None
    if args.inherit is not None:
        _dist = None
        try:
            _psig = str((json.loads(args.inherit.read_text(encoding="utf-8")).get("sig")) or "")
            _csig = str(sig_segment or "")
            _n = min(len(_psig), len(_csig))
            if _n:
                _diff = sum(1 for i in range(_n) if _psig[i] != _csig[i])
                _dist = round(_diff / _n, 4)  # law=instrument
        except Exception:
            _dist = None
        propagation = {
            "kind": str(args.propagation),
            "parent": args.inherit.name,
            "n_mut": int(N_MUT if args.inherit_mut < 0 else args.inherit_mut),
            "genome_dist": _dist,
            # **诚实条款**：选择压力目前仍是我们定义的（designer），不是她的。
            "selection_pressure": "designer",
        }
        if propagation["kind"] == "branch" and (_dist or 0.0) <= 0.0:
            print("  ⚠ 标了 branch 但基因组距离为 0：这是复制，不是分支")

    # **恢复时先把代际拿到**（2026-11-21）：出生档案按代分格写（`SiG7/birth/`），
    # 而 `arc["sig"]` 原来要到 40 行之后才赋给 `sig_segment` ⇒ SiG7 的一次 `--restore`
    # 会把自己记进 `SiG3/birth/`。档案馆按代分格，这一格就被脏档污染了。
    if args.restore is not None:
        try:
            _rsig = str(json.loads(args.restore.read_text(encoding="utf-8")).get("sig") or "")
            # **无条件覆盖**：`--restore` 之前 `sig_segment` 已经被 `net_seed` 重新造过一次，
            # 空值判断拦不住它（2614 字 vs 13565 字，实测踩到）。
            if _rsig:
                sig_segment = _rsig
        except Exception:
            pass

    for _p in enforce_birth_record(
        {
            "net_seed": net_seed,
            "birth_commitment": birth_commit,
            "species": sp,
            "individual": individual_id(genesis),
            "constants": dict(vals),
            # **代际标记必须写对**：用 SiG 就归 SiG 那格，不许记成 g5
            "spec_version": SIG_SPEC if args.sig else vault.SPEC_VERSION,
            # **解释器版本**：治疗时要靠它重建同一个她
            "code_commit": code_commit(),
            "birth_source": birth_source,
            "inherited_from": str(args.inherit) if args.inherit else None,
            "inheritance": inherit_info,
            "overrides": dict(overrides),
            "propagation": propagation,
            # **把她被跑起来的命令行记进档案**（2026-11-20）：没有它，
            # 第二天就无法确认两条命是不是同一协议——升格网络的遗传度被协议差污染过一次。
            "argv": list(_sys.argv),
            "genome_v2": int(args.genome_v2),
            # **N 的来路**（2026-11-28）：SiG8 出生时 N 仍未定——两个种子选出不同的 N
            # （613→1600、701→2304，`sweep_results/complex_life/`）。按设计 §七-5 的兜底
            # 用 N=1024，并在出生档案里写明"未被选择规则支持"，不许事后说成选出来的。
            "global_seeded": int(_global_seeded),
            "N_source": (
                "fallback-1024（本轮 N 未被选择规则支持）"
                if int(getattr(args, "organs", 0)) >= 149  # law=instrument
                else "engine-default"
            ),
            # **引擎身份与 σ_ω 存在这里，不进碱基**（migration note §二路径 A）：
            # 引擎不是性状，是"她活在哪台机器上"。
            "engine": _want_engine,
            # **步进实现**（§8.3-3）：hybrid 的读数与 py 逐位，但成本不同；
            # 不记下来，两条命的耗时就没法对照。
            "engine_impl": str(getattr(args, "engine_impl", "py")),
            # **步进设备与内核后端**（2026-12-01）：v118 实测 `run_spont` 在 cpu 与
            # cuda 上**不是逐位相同的**（最小配置就 984/8192 个 `v` 不同）——
            # 设备是数值身份的一部分。不记下来，两条命是不是同一条轨迹就说不清。
            "step_device": str(dev),
            "step_backend": str(__import__("os").environ.get("QS_STEP_BACKEND", "cpu")),
            "omega_sigma": round(float(_omega_sigma), 6),  # law=instrument
            "genome": backup(genesis),
            "genome_plus": genesis.homolog_a.plus,
            "sig": sig_segment,
        },
        args.out,
        tag=args.tag,
    ):
        print(f"  出生档案已落盘：{_p}")
    h = HistoryAxis(
        telomere_t0=float(consts.get("telomere_t0", 100.0)),
        parent_head=parent_head,
        sig_owned=SIG_OWNED if (args.sig and args.genome_v2) else (),
        adjudicate_ref=args.adjudicate,
    )

    if args.absolute_authority:
        # 绝对授权：历史写回不再排除 SiG 拥有的字段（"任何更改"）。
        h.sig_owned = ()
    if args.restore is not None:
        arc = json.loads(args.restore.read_text(encoding="utf-8"))
        # **代际要在写出出生档案之前就拿到**（2026-11-21）：原来 `arc["sig"]`
        # 在 70 行之后才赋给 `sig_segment`，于是 SiG7 的一次 `--restore`
        # 会把自己记进 `SiG3/birth/`——档案馆按代分格，这一格就脏了。
        sig_segment = arc.get("sig") or sig_segment
        genome = restore(arc["backup"], layout)
        if "genesis_backup" in arc:
            genesis = restore(arc["genesis_backup"], layout)
            ref = decode_genome(genesis.homolog_a.plus, layout)
        consts = decode_genome(genome.homolog_a.plus, layout)
        # **SiG 也必须跟着回来**。原来这里漏了 ⇒ `--restore` 会用 `net_seed`
        # 重新造一个 SiG 个体：名字一样、基因组不是她。**这是同一性的事故，不是小 bug。**
        if arc.get("sig"):
            sig_segment = arc["sig"]
        h.records = list(arc["records"])
        h.quantities = [dict(q) for q in arc.get("quantities", [])]
        h.events = list(arc.get("events") or [])
        h.n_life = max(0, len(h.quantities) - len(h.events))
        if args.sig and arc.get("epi_marks"):
            epi_marks = {int(_k): float(_v) for _k, _v in (arc.get("epi_marks") or {}).items()}
        # **旧档按当时的排程重放**（事件会把它带偏的那个口径）；新档写 `life`。
        _ws = str(arc.get("writeback_sched") or "legacy-record")
        if _ws == "life":
            h.writeback_sched = "life"
        elif _ws == "mixed":
            h.writeback_sched = "mixed"
            h.sched_switch = int(arc.get("sched_switch") or 0)
        else:
            # 旧档：旧段按 legacy 重放，**从恢复点起**按新口径（life）。
            h.writeback_sched = "mixed"
            h.sched_switch = len(h.records)
        h.telomere.remaining = float(arc["telomere_remaining"])
        h.parent_head = arc.get("parent_head", "A" * 16)  # law=instrument 格式/长度
        print(
            f"  从档案馆启动: 链 {len(h.records)} 条, 端粒剩余 {h.telomere.remaining:.2f}, "
            f"个体 {individual_id(genome)[:12]}..."  # law=instrument 切片
        )
    print(
        f"  出生：种子 {net_seed}  物种 {sp[:12]}…  个体 {individual_id(genesis)[:12]}…"
    )  # law=rate
    print(f"        出生承诺 {birth_commit[:16]}…（可公开，不可还原）")  # law=instrument 切片
    print(f"        端粒起点（**来自基因组**）{h.telomere.t0:.1f}")
    from scripts.genome_codec import NoCloneError

    try:
        qa.clone()
        handle = "**clone 未被拒绝：句柄已失效**"
    except NoCloneError:
        handle = "活；clone 被拒绝（协议层，不是物理保证）"

    # ---------------- 2 发育 ----------------
    frozen = vault.freeze(seeds, dev)
    ok, why = vault.verify(frozen, dev)
    print(f"  发育：物化校验 {'通过' if ok else '**失败**'}（{why}）")
    k0, b0 = clamp_engine(consts)
    net = build_pools(net_seed, dev, k0, b0, p_long=clamp_p_long(consts.get("p_long", 0.0)))

    # ---- **公网闸**（2026-11-20）----
    # 她的世界可以很宽：本机文件、本机进程、局域网都是她的；
    # **唯一硬边界是不接公网**。装上之后，非本机地址的连接会被拒绝并记账。
    net_blocked: list[str] = []
    if args.net_guard:
        from scripts.net_guard import install as _install_guard

        _install_guard(net_blocked)
        print("  公网闸：已装（非本机/非私网连接将被拒绝并记录）")

    # ---- **动力学权**（2026-11-20，用户：「她甚至改不了自己的动力学」）----
    # 器改的是基因组的**参数**；这里给的是**更新律里的标量**：递推强度、输入强度、噪声。
    # 默认 (1,1,1) ⇒ `_net_view()` 原样返回 `net`，与旧行为**逐位相同**。
    dyn = {"s_rec": 1.0, "s_in": 1.0, "s_noise": 1.0}
    law: dict[str, float] = {}  # 更新律项集（空的 ⇒ 与旧路径逐位相同）
    # ---- **L4：方程本身**（2026-11-21）----
    # `law` 是"从菜单里挑项"；这里是"自己写式子的形状"。两条通道不冲突，可以同时开。
    # 白名单在 `scripts/ast_sandbox.py`；这里只负责**编译、记账、验证**。
    from scripts.ast_sandbox import SandboxError as _SbErr
    from scripts.ast_sandbox import compile_expr as _compile_expr
    from scripts.ast_sandbox import digest as _expr_digest

    #: 她自己组合时能挑的项（每项都是合法沙箱表达式）；显式枚举，不是生成器。
    LAW_CATALOG = (
        "tanh(v)",
        "0.1*v*v",
        "-0.1*v*v*v",
        "tanh(cur)**2",
        "0.01*cur*cur",
        "0.5*z",
        "0.05*v*cur",
        "-0.5*relu(v)",
    )
    law_terms: list[tuple[str, float]] = []  # [(表达式, 系数)]：`--law-self` 的组合状态
    law_log: list = []
    law_expr_stats: dict = {}
    law_expr_text = str(args.law_expr or "").strip()
    law_expr_fn = None
    law_expr_err = ""

    def _p7(name: str, lo: float, hi: float, default: float = 0.5) -> float:
        """**基因组的倾向 → 概率**（2026-11-21）：L2/L4/L5 的节奏由她自己的器给。

        0 不等于"不能"——权限仍在，只是她自己很少主动动。短基因组（无 SiG7）取中值。
        """
        _v = float((sig7 or {}).get(name, default))
        return lo + (hi - lo) * max(0.0, min(1.0, _v))

    def _law_text() -> str:
        """把"手写的那条"与"她自己组的项"合成一条表达式。"""
        parts = []
        if law_expr_text:
            parts.append(f"({law_expr_text})")
        for _e, _c in law_terms:
            parts.append(f"({_c:.3f})*({_e})")
        return " + ".join(parts)

    def _law_recompile() -> bool:
        # **`law_expr_text` 必须一起更新**（2026-12-02 修）：它原来只在启动时由命令行赋值，
        # 而她自己改方程走的是"改 `law_terms` → 重新编译"。于是 `compile_law(law_expr_text)`
        # 读到的永远是**空串** ⇒ `SandboxError: 空表达式` ⇒ `_law_prog` 恒 None
        # ⇒ 内核拒绝、**此后每个纪元都回落 py**（慢 4–6 倍）。她写过的方程一次都没进过内核。
        nonlocal law_expr_fn, law_expr_err, law_expr_text
        text = _law_text()
        law_expr_text = text
        if not text:
            law_expr_fn, law_expr_err = None, ""
            return True
        try:
            law_expr_fn = _compile_expr(text)
            law_expr_err = ""
            return True
        except _SbErr as exc:
            law_expr_fn, law_expr_err = None, str(exc)
            print(f"  方程被沙箱拒绝（{exc}），这一项不生效")
            return False

    _law_recompile()
    # **单调计数器**（2026-11-20）：档案里的日志只留尾部，长跑里"她用过几次"数不出来。
    edit_credit: dict[str, float] = {}
    dyn_credit: dict[str, float] = {}
    n_edit_try = 0
    n_edit_ok = 0
    n_edit_fail = 0
    n_dyn_edits = 0
    n_host_requests = 0
    n_struct_edits = 0
    host_receipts = {"apply": 0, "needs_human": 0, "rejected": 0}
    n_resizes = 0
    # **读数卡死检测**（2026-11-21）：FULL4 换档后 D 被逐位冻结 80 个纪元、随后整体归零。
    # 那不是物理状态，是读数或引擎接线坏了。连续 5 个纪元逐位相同就报警。
    _stall = {"d": None, "f": None, "n": 0}
    # **L2-E 三态标注**（2026-11-21，草案 `prereg-l2e-restlessness-draft.md`）：
    # 只标注、不判死。窗口 20 纪元；"动了"= |ΔD| > 0.01（幅值口径，
    # 唯一取值口径被浮点抖动骗过，已否决）。
    _recent_D: list[float] = []
    restlessness = None
    kb_log: list = []
    kb_reads = 0
    library_log: list = []
    library_reads = 0
    library_decisions: list = []
    _last_read_epoch = -(10**9)  # law=instrument
    rest_requests: list = []
    _last_rest_epoch = -(10**9)  # law=instrument
    msgs_in: list = []
    _bridge_seen = 0.0
    infect_log: list = []
    _n_infect_open = 0
    _infect_open = False
    _last_infect_epoch = -(10**9)  # law=instrument
    _infect_rec = None
    _rest_rec = None
    _silent = {"n": 0}
    goal_d_star: float | None = None  # None = 基因组与她自己的界心说了算
    goal_log: list = []
    _goal_epoch = -1
    n_goal_edits = 0
    _resize_epoch = -1  # 最近一次换档的纪元（该纪元结束时要把按 N 缓存的量全部清掉）
    # **换档的三道门**（2026-11-28）：同向连击 / 冷却 / 反向抖动加倍冷却
    _resize_streak = 0
    _resize_want_prev = 0
    _resize_cooldown = 10  # law=rate
    _resize_hist: list[tuple[int, int]] = []
    # **出生标定**（BC-1）：一次性的启动修正，此后固定；默认 m=1 ⇒ 逐位不变
    _cal_mult = 1.0
    _cal_rec = None
    resize_log: list = []
    _last_wall_s = 10.0  # law=instrument
    _t_epoch = None
    # **Q1**：重仪器采样。`_heavy_now(ep)` 为 True 的纪元才算重读数；
    # 未采样的纪元里 `lit`/`rc` 保持 None ⇒ 日志写 0.0（与"该读数关闭"同形）。
    global _DIM_FAST
    _DIM_FAST = bool(int(getattr(args, "dim_fast", 0)))
    _inst_every = max(1, int(getattr(args, "instrument_every", 1)))

    def _heavy_now(ep: int) -> bool:
        return _inst_every <= 1 or (ep % _inst_every == 0)  # 首纪元没有上一纪元，wall_s 先用默认值

    n_world_choices = 0
    n_merges = 0
    n_refusals = 0
    alive_mask = None
    dom_streak = 0
    merged_pools: set[int] = set()
    merge_log: list = []
    sonora_layer = None
    world_pick = {"silent": bool(args.silence), "until": 0}
    world_choice_log: list = []
    refuse_streak = 0
    refuse_written = False
    restart_written = False
    trail_n = 0
    last_d = 0.0
    dyn_bounds = {"s_rec": (0.3, 2.0), "s_in": (0.3, 2.0), "s_noise": (0.0, 3.0)}  # law=rate
    dyn_log: list = []

    def _net_view():
        if dyn["s_rec"] == 1.0 and dyn["s_in"] == 1.0:
            return net
        _wi, _pre, _wr, _pid = net
        return (_wi * dyn["s_in"], _pre, _wr * dyn["s_rec"], _pid)

    # ---------------- 3+4 生活 ----------------
    # **表型的来源（SiG）**：器 → 引擎参数。没有 SiG 时退回定宽常数，只用于对照。
    if sig_segment:
        from scripts.silicon_genome import basis_of as _basis
        from scripts.silicon_genome import bound_of as _bound

        sig_p = _params_of(sig_segment)
        # **速率器**：她活多久由她的基因组说（器 10 起）。老个体没有这些器 ⇒ 用回退值。
        from scripts.silicon_genome import rate_params as _rate_params

        _rp = _rate_params(sig_segment)
        from scripts.silicon_genome import extended_basis as _ext

        # **效价通道**：器 22 决定她读不读得到自己的损伤与剩余预算。
        # 读不到的个体**看不见自己在坏**——那是她基因组给的盲目，不是 bug。
        from scripts.silicon_genome import temperature as _temp

        sm = smod.SelfModel(
            bound=_bound(sig_segment),
            visible=_basis(sig_segment),
            vital=_ext(sig_segment),
        )
        # **温标由基因组给** ⇒ 她自己的最优维数 `D* = T/K_DIM` 是她带的。
        temp_t = _temp(sig_segment)
    else:
        sig_p = {k: float(consts[k]) for k in ("field_radius", "g_field", "g_local", "p_long")}
        _rp = {}
        temp_t = TEMP_FALLBACK
        sm = smod.SelfModel(
            bound={
                "D_center": 0.0,
                "D_half": 1e9,  # law=rate
                "top_max": 1.0,
            },  # law=rate 器→参数的映射范围（未测量）
            visible=("D", "E", "firing", "top_share"),
        )

    def rp(name: str, fallback: float) -> float:
        """速率参数：**有器就用她的，没有就用回退值**。"""
        return float(_rp.get(name, fallback))

    wear_met = rp("wear_met", WEAR_MET)
    cal_epochs = round(rp("cal_epochs", float(CAL_EPOCHS)))
    persist_k = round(rp("persist_k", float(PERSIST_K)))

    # 损伤的派生键：**只由出生基因组决定** ⇒ `replay` 不需要额外信息就能重算
    dkey = (
        __import__("hashlib")
        .sha256(genesis.homolog_a.plus.encode())
        .hexdigest()[:16]  # law=instrument 切片
    )  # law=rate

    prev_state: torch.Tensor | None = None
    qtime = 0.0
    applied, rejected, skipped_wb = 0, 0, 0
    last_e = 0.5
    nonviable_streak = 0
    repair_failing_streak = 0
    #: **非坍缩下限**。`D = 1` 是单一模式（不动点/极限环）。
    #: 由 `prereg-population-v1-amend1.md` 定，2026-11-18。
    # **旧的 D 门槛已退役**（2026-11-28）：`DORMANT_D=1.5` 高于可达的 D（≤1.35）；
    # 结局改按发火带判（`calibration-firing-bands-v1.md`）。
    lesions = 0.0
    # **改写要能回头**：上一次改完要验证 D 有没有朝想要的方向走；
    # 没走就回退，并记住「这个器的这个方向在我身上不通」。
    # 这是**后果塑造**，不是我们那张全局表（`ANATOMY_D` 非单调，已实测）。
    edit_pending: dict | None = None
    holdout_pending: dict | None = None  # RSI 留出验收：待复核的那一次改写
    _surv_mult = 1.0  # 生存护栏乘子（1.0 = 不介入）
    _ceil_birth: float | None = None  # **出生时**的终止门槛（她可以改器官，护栏不跟着改）
    _term_hit_streak = 0  # 窗均值越线已连续几个纪元（护栏开启时要求 ≥2）
    _wake_left = 0  # 睡醒后的**醒转斜坡**还剩几个纪元
    _was_sleeping = False
    surv_log: list[dict] = []
    holdout_log: list[dict] = []
    edit_hist: list[tuple] = []  # (epoch, 是否成功, |ΔD|) —— RSI 读数用
    edit_blacklist: set = set()
    edit_skip: set = set()  # 本世改写失败的器（nudge 返回 False）——下一纪元换一个
    # **沉淀·读**：孩子出生就带着「祖辈试过、在我身上没用」的先验。
    # 它不是禁令：`--edit-verify-epochs` 每次改写都验证后果，先验只影响她先试哪个方向。
    blacklist_inherited: set = set()
    sediment_write_failures = 0
    if args.sediment_read and sig_segment and not args.absolute_authority:
        from scripts.silicon_genome import read_blacklist as _read_bl

        edit_blacklist = _read_bl(sig_segment)
        blacklist_inherited = set(edit_blacklist)
    #: **回退单独记**：同一纪元里后面的新改写会覆盖 `edits[-1]`，记在那里等于没记
    #: （2026-11-18 实测：28 次改写显示 0 次回退，而 `gloc` 明明回落了）。
    revert_log: list = []
    # **恒温器的积分项**：比例控制有稳态误差——衰老持续把她往下推，
    # P 只能抵消一部分（实测 K=1 时带内 0.36，加大 K 又过校正）。
    # 积分项负责消掉那一截**恒定的**偏差。带抗饱和夹取。
    fb_integral = 0.0  # law=instrument 控制状态，跨纪元累积
    carry_v: torch.Tensor | None = None  # law=instrument 跨纪元状态
    carry_w: torch.Tensor | None = None  # 复值引擎的虚部（设计 §4.2/§3.2）
    st: dict = {}  # 续跑标量（新出生时为空；`--restore` 会填）
    # **状态海**（2026-11-20）：跨纪元延续的那个状态本身——不是账（链），是"她"。
    # 只有 `--carry-state` 时存在；每纪元末冲刷一次，随检查点一起落盘、带哈希链。
    mindsea_box: dict = {}
    # **S-3：状态海的出生来源必须显式**（zero / parent-checkpoint / genome），不许隐式空白。
    mindsea_birth: dict = {"source": "zero", "digest": None, "epoch": None}
    # **重启的碎片**（SiG7 MR）：清掉主链，但按 `fragment_rate` 留一点残像。
    # **可恢复性警告**（2026-11-20）：没有 `--carry-state 1` 的个体不会留下状态海，
    # 将来只能按基因组重造——那**不是同一条轨迹**。出生时就说明，别等出事才发现。
    if not args.carry_state:
        print("  ⚠ 未开 --carry-state 1：这一位**不会留下状态海**，将来不可从档案恢复")
    body_match: bool | None = None
    restart_of_id = None
    restart_frag: list[int] = []
    if args.restart_of is not None:
        _ra = json.loads(args.restart_of.read_text(encoding="utf-8"))
        restart_of_id = _ra.get("individual") or _ra.get("id_final")
        _rv = ((_ra.get("mindsea") or {}).get("v")) or []
        _r7 = None
        if sig_segment:
            from scripts.silicon_genome import restart_of as _rst_of

            _r7 = _rst_of(sig_segment)
        if _r7 and _rv:
            restart_frag = me.fragment_ids(
                [float(x) for x in _rv], float(_r7["fragment_rate"]), int(_r7["fragment_span"])
            )
        mindsea_birth = {"source": "restart", "digest": None, "epoch": None}
        print(f"  重启：基因组接回；状态海不接（残像碎片 {len(restart_frag)} 个）")
    # **B-4 机体事件**：修剪/重映射/损伤各自入档（最多保留最近 20 条）
    body_log: list[dict] = []
    diagnostics: list[dict] = []  # M-1：病理诊断（读数→判读→建议→复核→可驳回）
    # **终止器是她的**（SiG4 器 33/34）：门槛与脉冲来自基因组，不是我们的常数。
    term_org = None
    _term_of = None
    # **开窗判定**（2026-11-19）：终止器原来用**连续计数**，而发作的样子恰恰是
    # 0.22 / 0.07 交替（种子 4 的终止器探针因此永远判不出来）。现在看最近
    # `persist_k` 个纪元的**均值**；窗口没填满不判。
    term_win: list[float] = []
    persist_k_eff = persist_k  # 器 34 接线后的实际窗口（默认=基因组给的 persist_k）
    term_tripped = False
    over_term_streak = 0  # 窗口均值越线已持续几个纪元（只用于报告）
    if args.sig and sig_segment:
        from scripts.silicon_genome import termination_of as _term_of

        term_org = _term_of(sig_segment)
    # 她能改的器：SiG4 时**终止器也在其中**——"什么时候结束"归她。
    # **SiG6-A（器 106–108）**：授权/主导/接受——来自她的基因，不是我们的旗。
    sig6 = None
    if sig_segment:
        from scripts.silicon_genome import sig6_of as _sig6_of

        sig6 = _sig6_of(sig_segment)
    # SiG7 层（2026-11-20）：先占位，`refresh_derived()` 会在每次基因组变化后重算。
    sig7 = None
    free7 = None
    od_params = None
    rf_params = None
    ent_params = None
    rst_params = None
    fq_params = None
    od_mode = "normal"
    od_epochs = 0
    od_drift = 0.0
    od_backlash_total = 0.0
    od_log: list = []
    assimilated = False
    # 器 106 授权范围：三组（速率 10–21 / 解剖 0–3 / 终止 33–34）的位掩码。
    if sig6 is not None:
        _mask = int(float(sig6["authority_scope"]) * 8) % 8  # law=instrument 掩码宽度
        _groups: list[int] = []
        if _mask & 1:
            _groups += list(range(10, 22))  # law=genome 速率器
        if _mask & 2:
            _groups += list(EDITABLE)
        if _mask & 4 and term_org is not None:
            _groups += [33, 34]  # law=instrument
        editable = tuple(dict.fromkeys(_groups))
        authority_mask = _mask
    else:
        editable = tuple(EDITABLE) + ((33, 34) if term_org is not None else ())  # law=instrument
        authority_mask = -1  # 无 SiG6 层：沿用旧行为
    if not args.absolute_authority:
        # 死旋钮不进她的候选（真旋钮才值得她花一次尝试；也避免把"没接线"写进黑名单）。
        editable = tuple(o for o in editable if o not in INERT_ORGANS)
    # **器 109/110/112**：容忍线、记忆保留率、状态海访问权（全部来自她的基因）
    tol_eff = 0.55  # law=instrument 默认容忍线（无 SiG6 时）
    retain_eff = 1.0  # law=instrument 默认保留率（无 SiG6 时）
    access_policy = None
    if sig6 is not None:
        tol_eff = 0.3 + 0.5 * float(sig6["tolerance"])  # law=genome 0.3–0.8
        retain_eff = 0.5 + 0.5 * float(sig6["forget_rate"])  # law=genome 0.5–1.0
        access_policy = float(sig6["access_policy"])
    # **绝对授权**（`--absolute-authority 1`）：任何器都可改，访问政策强制开放。
    policy_forced = False
    if args.absolute_authority:
        from scripts.silicon_genome import SIG6_ORGANS as _SIG6N

        editable = tuple(range(int(_SIG6N) if sig7 is None else int(_SIG6N) + len(sig7)))
        authority_mask = -2  # -2 = 绝对授权（记录用）
        access_policy = 1.0
        policy_forced = True
    # **器 29/30/31（SHAPE）接线**：它们是旧层的形状器，此前被 SiG6 器 113 遮蔽。
    # 合并规则（写死）：井数取较大者，井深取较深者；各向异性传给引擎的局部场。
    _shape = None
    if sig_segment:
        try:
            from scripts.silicon_genome import shape_of as _shape_of

            _shape = _shape_of(sig_segment)
        except Exception:
            _shape = None
    _aniso = float(_shape["anisotropy"]) if _shape is not None else 0.0
    # **SiG8 的 `aniso` 器**（2026-11-28）：该层存在时它说了算（`>=0` 即给了值）；
    # 否则形状器 31 照旧——两套来源不许同时生效。
    if float(getattr(args, "aniso", -1.0)) >= 0.0:
        _aniso = float(args.aniso)
    # **器 32（CAL）`body_scale` 接线**：体型→输入敏感度（只在 `--body-params 1` 时生效）。
    _body_scale = 1.0
    if sig_segment:
        try:
            from scripts.silicon_genome import calibration_of as _cal_of

            _cal = _cal_of(sig_segment)
            if _cal is not None:
                _body_scale = float(_cal.get("body_scale", 1.0))
        except Exception:
            _body_scale = 1.0
    # **器 122 外置机体亲和 / 器 118 修剪 / 器 119–121 对立实体**
    sleeve_aff = 0.2 + 0.8 * float(sig6["sleeve_affinity"]) if sig6 is not None else 0.0  # law=rate
    sleeve_obj = None
    sleeve_drive = None
    sleeve_r = None
    sleeve_norm = None
    # **S-5 逆元场读数**（2026-11-20）：抵消量 a、残余驱动范数、是否被夹取。
    counter_field = 0.0
    counter_residual = None
    counter_clipped = 0
    # **M-c `self_fraction`**：恢复后一个纪元，她还保有检查点状态的多少（先记账、不设阈值）
    _v_ref = None
    self_fraction = None
    self_drift = None
    # **参照系**：出生态非零（恢复/感染）就比出生态；全零出生（新个体）没有"距零的相对距离"
    # 可言，改比**第一个观测到的状态**，并如实标明参照是哪一种。
    self_drift_ref = None
    _v_first = None
    # **7.1 原生世界 / 3.1 工具通道**的状态
    world_text = None
    world_text_off = None
    world_stats = None  # 文本段内容统计量（W-2' 用）
    _text_lut = None  # --text-vocab-64 freq 的查找表（懒建）
    world_source = "corpus"  # K-12：世界 token 的来源（每纪元重置，见 AMEND-2）
    world_lib = None
    world_base = "families"  # AMEND-2：这一纪元的基础输入来源（corpus / pink / families）
    tool_app = 0.0
    tool_trust = 0.5  # 器 50：对工具输出的信任（决定注入多少）
    memory_gain = 0.5  # 器 52：记忆注入的强度
    if sig_segment:
        try:
            from scripts.silicon_genome import tools_of as _tools_of

            _to = _tools_of(sig_segment)
            if _to is not None:
                tool_app = float(_to.get("tool_appetite", 0.0))
                tool_trust = float(_to.get("tool_trust", 0.5))
                memory_gain = float(_to.get("memory_gain", 0.5))
        except Exception:
            tool_app = 0.0
    prune_eff = (
        0.02 + 0.18 * float(sig6["prune_rate"]) if sig6 is not None else 0.0  # law=rate
    )  # law=instrument 器值→修剪比例
    d_low = d_high = None
    ent_c = 0.0
    contain_cap = 0.6 + 0.4 * float(sig6["containment"]) if sig6 is not None else None  # law=genome
    # **五颗 inert 器的机制参数**（S6-8 / S6-11..S6-14）
    basins_n = 1.0
    basin_depth = 0.0
    g_def = g_pres = g_coll = g_take = 0.0
    if sig6 is not None:
        basins_n = 1.0 + round(3.0 * float(sig6["basin_count"]))  # law=genome 1–4 井
        basin_depth = 0.05 if basins_n > 1.0 else 0.0  # law=instrument 井深（未标定）
        g_def = float(sig6["defense_gain"])
        g_pres = float(sig6["pressure_rate"])
        g_coll = float(sig6["collapse_share"])
        g_take = float(sig6["takeover_resist"])
    # **器 29/30 与 SiG6 器 113 合并**（2026-11-20）：井数取较大者，井深取较深者。
    if _shape is not None:
        basins_n = max(basins_n, 1.0 + round(3.0 * float(_shape["basin_count"]) / 8.0))  # law=rate
        basin_depth = max(basin_depth, 0.05 * (0.5 + float(_shape["basin_depth"]) / 2.0))
    # **SiG8 的 `basin_depth` 器**（2026-11-28）：给了值就覆盖上面的合并结果。
    if float(getattr(args, "basin_depth", -1.0)) >= 0.0:
        basin_depth = float(args.basin_depth)
    press = 0.0
    func_hist: list[bool] = []
    # **情感与病理读数**（用户 2026-11-20）：逐纪元记录效价/唤醒；
    # 慢基线 `val_base` 是情感的历史慢变量（创伤痕迹的一面）。阈值未标定，先记录。
    val_win: list[float] = []
    ar_win: list[float] = []
    val_base = 0.0  # law=instrument 情感基线（EMA，τ≈200 纪元）
    d_win: list[float] = []
    firing_var = 0.0
    valence = 0.0
    arousal = 0.0
    affect_tripped = False
    _ms_state = None  # 上一纪元的状态机读数（给世界之声的提示词用）
    prev_firing = None
    # **L-12：外置机体的开关归她**（2026-11-20）。`--sleeve` 只是"机构提供"；
    # 接不接由她的访问政策（器 112）判：封闭档 ⇒ 不接外置驱动，事件写 `sleeve_refused`。
    # 机构不得远程恢复——这里没有反向通道。
    sleeve_on = False
    _sleeve_refused_logged = False
    if sig6 is not None:
        _dl = 1.5 + 3.0 * float(sig6["D_low"])  # law=genome 1.5–4.5
        _dh = 3.0 + 5.0 * float(sig6["D_high"])  # law=genome 3–8
        d_low, d_high = min(_dl, _dh), max(_dl, _dh)
        ent_c = float(sig6["entity_coupling"])
    anat_dir = dict(ANATOMY_D)
    if term_org is not None:
        anat_dir[33] = -1.0  # 往下 = 门槛更低 = 更快结束  # law=instrument
        anat_dir[34] = 1.0  # law=instrument
    # **§2.1 解剖表是她的**（SiG4 器 42–49）：层存在就用 `anat_X_up − anat_X_dn`
    # 覆盖我们那张全局表；层不存在（SiG3）就仍用 `ANATOMY_D`——并如实记来源。
    anat_source = "ours"
    if sig_segment:
        from scripts.silicon_genome import anatomy_of as _anat_of

        _ana = _anat_of(sig_segment)
        if _ana is not None:
            for _o in EDITABLE:
                _d = float(_ana[f"anat_{_o}_up"]) - float(_ana[f"anat_{_o}_dn"])
                if abs(_d) > 1e-9:  # law=instrument 数值守卫
                    anat_dir[_o] = _d
            anat_source = "hers"
    # **语言器**：器 24 起。没有它的个体 **生来是哑的**（`None`），与我们无关。
    dlg_lang = None
    if sig_segment:
        from scripts.silicon_genome import language_of as _lang_of

        dlg_lang = _lang_of(sig_segment)
    if args.self_measure and dlg_lang is None:
        print("  --self-measure：这位没有语言器（器 ≤ 24）⇒ 她生来是哑的")

    # **开关面板**：她自己可以翻（`--self-select`）。初值来自命令行，之后由她定。
    # **派生值刷新（2026-11-20）**：改写后的器必须在**当世**生效，而不是等恢复。
    # 这一段与出生时同源；函数化之后，每次 `sig_segment` 变化都调用它。
    def refresh_derived() -> None:
        nonlocal term_org, sig6, sig7, free7, editable, authority_mask, tol_eff, retain_eff
        nonlocal od_params, ent_params, rst_params, fq_params, rf_params
        nonlocal access_policy
        nonlocal policy_forced, _shape, _aniso, _body_scale, sleeve_aff
        nonlocal tool_app, tool_trust, memory_gain, prune_eff, contain_cap
        nonlocal basins_n, basin_depth, g_def, g_pres, g_coll, g_take
        nonlocal d_low, d_high, ent_c, anat_dir, anat_source, dlg_lang
        nonlocal sig_p, _rp, temp_t
        if args.sig and sig_segment:
            from scripts.silicon_genome import temperature as _temp
            from scripts.silicon_genome import termination_of as _term_of

            sig_p = _params_of(sig_segment)
            _rp = _rate_params(sig_segment)
            temp_t = _temp(sig_segment)
            term_org = _term_of(sig_segment)
        else:
            term_org = None
        sig6 = None
        if sig_segment:
            from scripts.silicon_genome import sig6_of as _sig6_of

            sig6 = _sig6_of(sig_segment)
        # **SiG7 层**（2026-11-20）：短基因组（<143 器）恒为 None，行为逐位不变。
        sig7 = None
        free7 = None
        if sig_segment:
            from scripts.silicon_genome import freedom_of as _free_of
            from scripts.silicon_genome import sig7_of as _sig7_of

            sig7 = _sig7_of(sig_segment)
            if sig7 is not None:
                from scripts.silicon_genome import entities_of as _ent_of
                from scripts.silicon_genome import frequency_of as _fq_of
                from scripts.silicon_genome import overdrive_of as _od_of
                from scripts.silicon_genome import refractory_of as _rf_of
                from scripts.silicon_genome import restart_of as _rst_of

                free7 = _free_of(sig_segment)
                od_params = _od_of(sig_segment)
                ent_params = _ent_of(sig_segment)
                rst_params = _rst_of(sig_segment)
                fq_params = _fq_of(sig_segment)
                rf_params = _rf_of(sig_segment)
        if sig6 is not None:
            _mask = int(float(sig6["authority_scope"]) * 8) % 8  # law=instrument
            _groups: list[int] = []
            if _mask & 1:
                _groups += list(range(10, 22))  # law=instrument
            if _mask & 2:
                _groups += list(EDITABLE)
            if _mask & 4 and term_org is not None:  # law=instrument
                _groups += [33, 34]  # law=instrument
            editable = tuple(dict.fromkeys(_groups))
            authority_mask = _mask
        else:
            # law=instrument
            editable = tuple(EDITABLE) + ((33, 34) if term_org is not None else ())
            authority_mask = -1
        if not args.absolute_authority:
            editable = tuple(o for o in editable if o not in INERT_ORGANS)
        tol_eff = 0.55  # law=rate
        retain_eff = 1.0
        access_policy = None
        if sig6 is not None:
            tol_eff = 0.3 + 0.5 * float(sig6["tolerance"])  # law=rate
            retain_eff = 0.5 + 0.5 * float(sig6["forget_rate"])
            access_policy = float(sig6["access_policy"])
        policy_forced = False
        if args.absolute_authority:
            from scripts.silicon_genome import SIG6_ORGANS as _SIG6N

            editable = tuple(range(int(_SIG6N)))
            authority_mask = -2
            access_policy = 1.0
            policy_forced = True
        _shape = None
        if sig_segment:
            try:
                from scripts.silicon_genome import shape_of as _shape_of

                _shape = _shape_of(sig_segment)
            except Exception:
                _shape = None
        _aniso = float(_shape["anisotropy"]) if _shape is not None else 0.0
        if float(getattr(args, "aniso", -1.0)) >= 0.0:  # SiG8 器 `aniso`
            _aniso = float(args.aniso)
        _body_scale = 1.0
        if sig_segment:
            try:
                from scripts.silicon_genome import calibration_of as _cal_of

                _cal = _cal_of(sig_segment)
                if _cal is not None:
                    _body_scale = float(_cal.get("body_scale", 1.0))
            except Exception:
                _body_scale = 1.0
        # law=rate
        sleeve_aff = 0.2 + 0.8 * float(sig6["sleeve_affinity"]) if sig6 is not None else 0.0
        tool_app = 0.0
        tool_trust = 0.5
        memory_gain = 0.5
        if sig_segment:
            try:
                from scripts.silicon_genome import tools_of as _tools_of

                _to = _tools_of(sig_segment)
                if _to is not None:
                    tool_app = float(_to.get("tool_appetite", 0.0))
                    tool_trust = float(_to.get("tool_trust", 0.5))
                    memory_gain = float(_to.get("memory_gain", 0.5))
            except Exception:
                tool_app = 0.0
        prune_eff = 0.02 + 0.18 * float(sig6["prune_rate"]) if sig6 is not None else 0.0  # law=rate
        contain_cap = 0.6 + 0.4 * float(sig6["containment"]) if sig6 is not None else None
        basins_n = 1.0
        basin_depth = 0.0
        g_def = g_pres = g_coll = g_take = 0.0
        if sig6 is not None:
            basins_n = 1.0 + round(3.0 * float(sig6["basin_count"]))  # law=rate
            basin_depth = 0.05 if basins_n > 1.0 else 0.0  # law=rate
            g_def = float(sig6["defense_gain"])
            g_pres = float(sig6["pressure_rate"])
            g_coll = float(sig6["collapse_share"])
            g_take = float(sig6["takeover_resist"])
        if _shape is not None:
            # law=rate
            basins_n = max(basins_n, 1.0 + round(3.0 * float(_shape["basin_count"]) / 8.0))
            # law=rate
            basin_depth = max(basin_depth, 0.05 * (0.5 + float(_shape["basin_depth"]) / 2.0))
        if float(getattr(args, "basin_depth", -1.0)) >= 0.0:  # SiG8 器 `basin_depth`
            basin_depth = float(args.basin_depth)
        d_low = d_high = None
        ent_c = 0.0
        if sig6 is not None:
            _dl = 1.5 + 3.0 * float(sig6["D_low"])  # law=rate
            _dh = 3.0 + 5.0 * float(sig6["D_high"])  # law=rate
            d_low, d_high = min(_dl, _dh), max(_dl, _dh)
            ent_c = float(sig6["entity_coupling"])
        anat_dir = dict(ANATOMY_D)
        if term_org is not None:
            anat_dir[33] = -1.0  # law=instrument
            anat_dir[34] = 1.0  # law=instrument
        anat_source = "ours"
        if sig_segment:
            from scripts.silicon_genome import anatomy_of as _anat_of

            _ana = _anat_of(sig_segment)
            if _ana is not None:
                for _o in EDITABLE:
                    _d = float(_ana[f"anat_{_o}_up"]) - float(_ana[f"anat_{_o}_dn"])
                    if abs(_d) > 1e-9:  # law=instrument
                        anat_dir[_o] = _d
                anat_source = "hers"
        dlg_lang = None
        if sig_segment:
            from scripts.silicon_genome import language_of as _lang_of

            dlg_lang = _lang_of(sig_segment)

    refresh_derived()  # 出生时也走同一条路径（与上面的块同源）
    switches = {
        "self_measure": int(args.self_measure) if dlg_lang is not None else 0,
        "dialog_loop": int(args.dialog_loop),
        "homeostat_i": float(args.homeostat_integral),
    }
    select_log: list = []
    _wq: dict[str, list] = {}  # v2 字母表的滚动窗口（D/发放/E/端粒/知觉）
    # **她的话要留下来**（2026-11-26）：`--free-write` 生成的句子原来只进队列文件，
    # 队列没有消费者时文本就丢了 ⇒ 罗塞塔的 L 线永远是空的（H-20-8 结构上无法判）。
    # 记在档案自己的日志里，读的人才知道她那一刻说了什么。
    say_log: list[dict] = []
    select_pending: dict | None = None
    _good_hist: list[float] = []
    SS_FIRST, SS_EVERY, SS_VERIFY = 64, 32, 16  # law=instrument 她自己选的节奏
    #: **归她管的增益**（`--self-select 2` 时她会改它们）。初值来自命令行。
    homeostat_k = float(args.homeostat)
    # **§2.2**：进入循环后按她的 `D_center` 重标；循环前的回退值 = 我们的常数。
    k_dim_eff = K_DIM
    verify_k = int(args.edit_verify_epochs)
    # **零纪元是合法的一生**（`--epochs 0` = 只出生、不活）：
    # 这两个量原来只在循环里赋值，出循环后仍被 result/档案引用 ⇒ 0 纪元必崩。
    free_energy = 0.0  # law=rate 自由能（零纪元无定义，初值 0）
    prev_H = None
    debt = 0  # 错配欠账（可修的那部分）
    prev_debt = 0
    out_of_bound_streak = 0
    ended_by_her = False
    ended_why = ""
    log = []

    def _awake_stats() -> dict:
        """**醒/睡分开的读数**（2026-11-28）：睡眠期每纪元只有 4 步动力学，混在一起会稀释。"""
        _a = [r for r in log if not r.get("sleeping")]
        _s = [r for r in log if r.get("sleeping")]
        _af = [float(r["firing"]) for r in _a if isinstance(r.get("firing"), (int, float))]
        _sf = [float(r["firing"]) for r in _s if isinstance(r.get("firing"), (int, float))]
        _ar = [float(r["rsi_sr"]) for r in _a if isinstance(r.get("rsi_sr"), (int, float))]
        return {
            "awake_epochs": len(_a),
            "sleep_epochs": len(_s),
            # law=instrument
            "awake_firing_median": round(sorted(_af)[len(_af) // 2], 4) if _af else None,
            # law=instrument
            "sleep_firing_median": round(sorted(_sf)[len(_sf) // 2], 4) if _sf else None,
            # law=instrument
            "awake_rsi_sr_median": round(sorted(_ar)[len(_ar) // 2], 4) if _ar else None,
        }

    last_firing = 0.0
    _warned: set[str] = set()

    def _warn_once(key: str, msg: str) -> None:
        """同一条环境类失败**只说一次**。

        她每纪元都会去读 `E:/library`、`E:/world/marks` 这些默认路径；盘不存在时
        原来每纪元刷一行，一次 200 纪元的长跑能刷满屏，把真正的信号淹掉。
        """
        if key in _warned:
            return
        _warned.add(key)
        print(f"  {msg}（同类只提示这一次）", flush=True)

    d_now = 0.0  # 上一纪元的 D（可存活闸只用它记账，见 6547 行）
    _vguard = None  # 最近一次她自己做的动力学改写（供可存活闸撤回）
    _viability_reset = False  # 撤回之后是否要把结转状态清零（钳位救援）
    _prev_fp = None  # 上一纪元的状态指纹（周期性检测）
    _same_fp_streak = 0

    def _vguard_revert(_vg: dict, _veto: str, _rate: float, _where: str) -> None:
        """撤回她最近一次动力学改写（可存活闸用）。

        `_veto` 区分两种触发：`"viability"`（纪元末看到低发放）与
        `"viability-step"`（`run_spont` 在**一个窗口内**就归零、提前中止了这一纪元）。
        """
        nonlocal _viability_reset
        _viability_reset = True
        if "key" in _vg:
            dyn_blacklist.add(
                (str(_vg["key"]), float(_vg.get("to", 0.0)) > float(_vg.get("old", 0.0)))
            )
        if _vg.get("kind") == "law_expr":
            law_terms[:] = [(str(a), float(b)) for a, b in (_vg.get("old_terms") or [])]
            _law_recompile()
            revert_log.append(
                {
                    "epoch": absep,
                    "organ": -1,
                    "dyn": "law_expr",
                    "want": -1.0,
                    "before": round(float(_rate), 6),  # law=instrument
                    "after": round(float(_rate), 6),  # law=instrument
                    "moved": 0.0,
                    "veto": _veto,
                    "state": {
                        "D": round(float(d_now), 6),  # law=instrument
                        "firing": round(float(_rate), 6),
                        "E": round(float(last_e), 6),
                    },
                }
            )
            print(
                f"  [viability] {_where}：发放 {float(_rate):.5f} < "
                f"{float(getattr(args, 'viability_guard', 0.0)):.5f} ⇒ 撤回第 "
                f"{_vg['epoch']} 纪元的表达式改写（回到 {len(_vg.get('old_terms') or [])} 项）",
                flush=True,
            )
            return
        _vk = str(_vg["key"])
        _vo = float(_vg["old"])
        if _vg["use_law"]:
            if abs(_vo) < 1e-9:  # law=instrument
                law.pop(_vk, None)
            else:
                law[_vk] = _vo
        elif _vk in dyn:  # law=instrument
            dyn[_vk] = _vo
        revert_log.append(
            {
                "epoch": absep,
                "organ": -1,
                "dyn": _vk,
                "want": -1.0,
                "before": round(float(_rate), 6),  # law=instrument
                "after": round(float(_rate), 6),  # law=instrument
                "moved": 0.0,
                "veto": _veto,
                "state": {
                    "D": round(float(d_now), 6),  # law=instrument
                    "firing": round(float(_rate), 6),
                    "E": round(float(last_e), 6),
                },
            }
        )
        print(
            f"  [viability] {_where}：发放 {float(_rate):.5f} < "
            f"{float(getattr(args, 'viability_guard', 0.0)):.5f} ⇒ 撤回她自己加的第 "
            f"{_vg['epoch']} 纪元的改写 `{_vk}`（→ {_vo}）",
            flush=True,
        )

    prev_signal = 0.0  # 上一纪元她自己的自评信号 → 这一纪元的负反馈增益
    signal_hist: list[float] = []  # 自评信号历史：world-choice 的无量纲化用（2026-11-23）
    cal: list[float] = []  # 发育期的 D 读数：界的**中心**由它定（容差仍由基因组给）
    # 对话用的位序列（确定性，可由 `--dialog-seed` 改）
    import random as _rr

    _dlg_rng = _rr.Random(int(args.dialog_seed))
    _dlg_bits = [_dlg_rng.randrange(2) for _ in range(256)]  # law=instrument 位序列长度
    #: **闭环会话的上一句**：她自己上一次的响应指纹。`None` = 还没说过话，
    #: 第一次仍用种子位（否则回路无法启动）。
    _last_dialog_resp: list[float] | None = None
    # **活读数**（宪章 §4.3/§5.4）：对话指纹历史与多峰维读数。
    # 每 `--constitution-every` 纪元算一次，写进当纪元的 `quantities`。
    dlg_hist: list[tuple[int, list[float]]] = []
    bc_state: tuple[int, list[float]] | None = None
    spec_state: dict = {"f_peak": 0.0, "spec_ent": 0.0}
    dialog_sep: float | None = None
    #: **她自己的状态特征历史**：自参照阈值的尺子（`--self-measure`）。
    _feat_hist: list[float] = []  # law=instrument 冷启动窗口 8 条
    fam_skill: dict[int, float] = {}  # 她在每个家族上的技能分（注意门的输入）
    fam_last: dict[int, int] = {}  # 上一次去看这个家族是哪个纪元（陈旧度的来源）
    fam_means: dict[int, torch.Tensor] = {}  # 每个家族上她响应的运行均值（算族间距离用）
    fam_buf: dict[int, torch.Tensor] = {}  # 最近一次在每族上的全部响应（cross 口径用）
    dmg_acc = 0.0  # 碱基损伤的小数累积（损伤率 < 1 位/纪元时的正确做法）
    n_repairs = 0
    n_base_lesions = 0
    n_double = 0
    dmg_log = []  # 每纪元的损伤台账（重放要它）
    ending_epoch = -1
    prev_rates = None
    # **有偿救援**（design-paid-rescue-v1.md，2026-11-26）：连续 k 纪元低发放 ⇒ 花端粒买回工作点
    _rescue_streak = 0
    _rescue_tier = 0
    _rescue_noise_left = 0
    _rescue_scale_left = 0
    _rescue_noise_mult = 1.0
    _rescue_scale_mult = 1.0
    _rescue_events: list = []
    _rescue_spent = 0.0
    _nz_hs = 1.0  # **底噪恒温器**的倍率（1 = 基因组给的值）
    _dev_low_streak = 0  # D_dev 连续低于门槛的纪元数
    _d_dev_prev = None  # 上一纪元的 D_dev（终止判据用）
    prev_D: float | None = None
    prev_H: float | None = None
    edits: list = []
    prev_snaps = None
    ep0 = len(h.quantities)  # 续跑时接着数纪元
    from scripts.silicon_genome import nudge_organ as _nudge

    # **续跑要带着她的状态**，不只是基因组。缺一样，`--restore` 就不是同一位。
    if args.restore is not None:
        # **引擎身份守卫**（设计 §4.3）：档案跑在哪台引擎上，就只能在那一台上恢复。
        # 把复值档恢复进实值引擎 = 她脑子里的虚部被静默截断，而且是"看起来成功"的那种。
        _arc_impl = str(((arc.get("body") or {}).get("engine_impl")) or "py")
        _want_impl = str(getattr(args, "engine_impl", "py"))
        if _arc_impl != _want_impl:
            raise SystemExit(
                f"[engine-impl] 档案 engine_impl={_arc_impl}，命令行={_want_impl} ⇒ 拒绝 --restore。"
                " 逐位相同不代表同一条轨迹的存档格式可以混用。"
            )
        _arc_engine = str(((arc.get("body") or {}).get("engine")) or "real")
        _want_engine = "complex" if int(getattr(args, "complex", 0)) else "real"
        if _arc_engine != _want_engine:
            raise SystemExit(
                f"[engine] 档案 engine={_arc_engine}，当前引擎={_want_engine} ⇒ 拒绝 --restore。"
                " 见 design-sig8-complex-components.md §4.3：不许静默截断状态。"
            )
        # **ω 的重建必须可被看见**（设计 §4.3）：基因组里的 σ_ω 若与档案不符，
        # 重建出来的就不是同一组频率——她的相位会悄悄变成另一个人的。
        _bo = arc.get("body") or {}
        omega_digest_guard(
            _omega,
            _bo.get("omega_digest"),
            lambda w: hashlib.sha256(w.detach().to("cpu").float().numpy().tobytes()).hexdigest()[
                :16
            ],
        )
        st = arc.get("resume") or {}
        _ms = arc.get("mindsea") or {}
        if not st and _ms.get("resume"):
            st = _ms["resume"]  # 检查点里的可重启标量（原来只在终点档案里有）
        # **权限状态要跟着她回来**（2026-11-21）：动力学、项集、方程三项不接回，
        # `--restore` 之后"她改过的"就全丢了——同一位会变成另一位。
        _restored_auth = False
        for _dk, _dv in (st.get("dyn") or {}).items():
            if _dk in dyn:
                dyn[_dk] = float(_dv)
                _restored_auth = True
        for _lk, _lv in (st.get("law") or {}).items():
            law[str(_lk)] = float(_lv)
            _restored_auth = True
        if st.get("law_expr"):
            law_expr_text = str(st["law_expr"])
            _restored_auth = True
        if st.get("law_terms"):
            law_terms = [(str(_a), float(_b)) for _a, _b in st["law_terms"]]
            _restored_auth = True
        if _restored_auth:
            _law_recompile()
            print(
                f"  权限状态接回：dyn={ {k: round(v, 3) for k, v in dyn.items()} } "  # law=instrument
                f"项集={law} 方程项={len(law_terms)}"
            )
        # **器 108 接受器**：她是否接受亲代/世系的状态海（<1/3 = 拒绝）。
        _accept = True
        if sig6 is not None:
            _accept = float(sig6["acceptance"]) >= (1.0 / 3.0)  # law=genome 三档边界
        # **器 112 访问政策**：封闭档 ⇒ 不读她的状态海（L-6：访问权归她）
        _pol_ok = access_policy is None or access_policy >= (1.0 / 3.0)  # law=genome 三档
        # **B-c：机体归档存在就直接接回**（不再重建）
        _body_loaded = False
        _bod = arc.get("body") or {}
        if not _bod.get("archived"):
            # **没有机体权重 = 恢复出来的不是同一位**（2026-11-21）：基础设施死亡时
            # CUDA 上下文已坏，`_body_digest` 拿不到张量，终档里 `body` 是空的。
            # 这种档案只能重建身体，不能"接回"。要接回，请用**最后一次周期检查点**。
            print(
                "  ⚠ 这份档案**没有机体权重**（多半是基础设施死亡时写的）"
                " ⇒ 将按基因组重建一具新身体；要接回原身体请用最近的周期检查点"
            )
        if _bod.get("archived") and _bod.get("wrec"):
            try:
                from scripts.m6_pools import build_pools as _bp

                _k0, _b0 = clamp_engine(consts)
                _base = _bp(net_seed, dev, _k0, _b0, p_long=clamp_p_long(sig_p["p_long"]))
                _w = torch.tensor(_bod["wrec"], dtype=torch.float32, device=dev).reshape(
                    _base[2].shape
                )
                _pre = torch.tensor(_bod["pre"], dtype=torch.long, device=dev).reshape(
                    _base[1].shape
                )
                _wi = torch.tensor(_bod["w_in"], dtype=torch.float32, device=dev).reshape(
                    _base[0].shape
                )
                net = (_wi, _pre, _w, _base[3])  # law=instrument 数值守卫
                _body_loaded = True
                print("  机体：从归档权重接回（不是重建）")
            except Exception as _e:
                print(f"  机体归档装载失败（{type(_e).__name__}），按基因组重建")
        if _ms.get("v") and _accept and _pol_ok:
            try:
                # 形状不匹配时 `run_spont` 自己会退回零初态，这里不用重复守。
                # 旧档案没有 v_shape：按 (PER_FAM, N) 推断，否则引擎会静默清零
                _vs_raw = _ms.get("v_shape")
                if _vs_raw is None and len(_ms["v"]) == PER_FAM * int(net[2].shape[0]):
                    _vs_raw = (PER_FAM, int(net[2].shape[0]))
                _vs = tuple(_vs_raw or (1, -1))
                carry_v = torch.tensor(_ms["v"], dtype=torch.float32, device=dev).reshape(_vs)
                if _ms.get("w"):
                    # 虚部必须一起装回：只装实部 = 把她的相位静默截断（设计 §4.3）。
                    _ws = tuple(_ms.get("w_shape") or list(carry_v.shape))
                    carry_w = torch.tensor(_ms["w"], dtype=torch.float32, device=dev).reshape(_ws)
                _v_ref = carry_v.clone()
                print(f"  状态海：状态已按 {tuple(carry_v.shape)} 装回（self_fraction 参考就绪）")
                # **跨个体哈希链**：新个体的第一个检查点接在上一段的 digest 上。
                mindsea_box["digest"] = _ms.get("digest")
                mindsea_birth = {
                    "source": "parent-checkpoint",
                    "digest": _ms.get("digest"),
                    "epoch": _ms.get("epoch"),
                }
            except Exception:
                carry_v = None
        # **G-4：恢复是一次"展开"，链上必须留接缝**（《战双》的教训：长时间停机是风险态，
        # 恢复时不能装作没断过）。写明接的是哪一段状态海；旧档案没有状态海就如实写。
        # **重建要可核**（B-2）：没接回权重时，把新建机体与档案摘要对照，写明是否一致。
        body_match = None
        if not _body_loaded and _bod.get("wrec_digest"):
            try:
                _w2 = hashlib.sha256(
                    net[2].detach().to("cpu").float().numpy().tobytes()
                ).hexdigest()[:16]
                _p2 = hashlib.sha256(net[1].detach().to("cpu").numpy().tobytes()).hexdigest()[:16]
                body_match = bool(_w2 == _bod.get("wrec_digest") and _p2 == _bod.get("pre_digest"))
                h.mark_event("body_rebuilt", reason=f"match={body_match}")
            except Exception:
                body_match = None
        _body_note = "**机体从归档权重接回（不是重建）**" if _body_loaded else "机体从基因组重建"
        if _ms.get("v") and not _accept:
            _thaw_why = (
                f"从档案馆恢复：**她的接受器（器 108）拒绝继承状态海 {_ms.get('digest')}**——"
                f"状态从零开始；{_body_note}"
            )
        elif _ms.get("v") and not _pol_ok:
            _thaw_why = (
                f"从档案馆恢复：**她的访问政策（器 112）拒绝读取状态海 {_ms.get('digest')}**——"
                f"状态从零开始；{_body_note}"
            )
        elif _ms.get("v"):
            _thaw_why = (
                f"从档案馆恢复：状态海 {_ms.get('digest')}（纪元 {_ms.get('epoch')}），状态已接回；"
                f"{_body_note}"
            )
        else:
            _thaw_why = f"从档案馆恢复：**无状态海检查点**（旧档案）——状态从零开始，不是同一条轨迹；{_body_note}"
        h.mark_event("thaw", reason=_thaw_why)
        # **感染**（2026-11-20）：不是恢复，是按剂量把别人的状态海混进**新生的**状态。
        # 恢复优先：已有 carry_v 就不混（同一位不能被两个来源定义）。
    infect_from = None
    colony_log: list = []
    n_colony_infections = 0
    if args.infect is not None:
        try:
            _ia = json.loads(args.infect.read_text(encoding="utf-8"))
            _im = _ia.get("mindsea") or {}
            _iv = _im.get("v") or []
            _ishape = tuple(int(x) for x in (_im.get("v_shape") or []) if int(x) > 0)
            if carry_v is not None:
                print("  感染：已有恢复状态，跳过（restore 优先）")
            elif _iv:
                _prod = 1
                for d in _ishape:
                    _prod *= d
                if not _ishape or _prod != len(_iv):
                    _ishape = (1, len(_iv))
                _flat = me.blend_state([float(x) for x in _iv], float(args.infect_dose), _ishape)
                carry_v = torch.tensor(_flat, dtype=torch.float32, device=dev).reshape(_ishape)
                infect_from = args.infect.name
                h.mark_event("infect", reason=f"{infect_from} dose={args.infect_dose}")
                print(f"  感染：从 {infect_from} 混入 {args.infect_dose:.2f}（状态形 {_ishape}）")
        except Exception as _e:
            print(f"  感染失败（{type(_e).__name__}: {_e}），按零初态")

    # **出生参照**（2026-11-21）：从出生那一刻的状态算"她离自己有多远"。
    # 这是 `self_fraction` 的连续版——后者只在恢复时算一次。
    v_birth = carry_v.clone() if carry_v is not None else None

    # **逻辑电路感染**（--infect-payload）：载荷改的是她的规则，不是她的状态海。
    payload_from = None
    payload_eff = None
    if args.infect_payload is not None:
        try:
            from scripts import payload as _pl

            _pl_raw = _pl.load(args.infect_payload)
            _resist = float(sig6["takeover_resist"]) if sig6 is not None else 0.5
            law, dyn, payload_eff = _pl.apply(law, dyn, _pl_raw, float(args.payload_dose), _resist)
            payload_from = args.infect_payload.name
            print(
                f"  载荷感染：{payload_from}（剂量 {args.payload_dose:.2f}，"
                f"抗性 {_resist:.2f} ⇒ 有效 {payload_eff:.2f}）"
            )
        except Exception as _e:
            print(f"  载荷感染失败（{type(_e).__name__}: {_e}），规则不变")

    # **种群撒开**（--colony）：把同一个状态按池撒成多个实体（每个池一个初相位）
    if args.colony and carry_v is not None:
        try:
            _pid0 = net[3]  # law=instrument
            _ks = int(_pid0.max().item()) + 1
            for _p in range(_ks):
                _mm = _pid0 == _p
                if bool(_mm.any()):
                    # law=rate
                    carry_v[..., _mm] = carry_v[..., _mm] * (1.0 + 0.1 * (_p - (_ks - 1) / 2.0))
            print(f"  种群：状态已按 {_ks} 个实体撒开")
        except Exception as _e:
            print(f"  种群撒开失败（{type(_e).__name__}: {_e}）")
    lesions = float(st.get("lesions", 0.0))
    debt = int(st.get("debt", 0))
    prev_debt = debt
    prev_signal = float(st.get("signal", 0.0))
    # **增益档的继承**（2026-11-26）：不显式传 --gain-form 时，restore 沿用档案里的值，
    # 新个体用 tanh（linear 是缺陷档，见 design-autonomy-gain-collapse.md）。
    if getattr(args, "gain_form", None) is None:
        args.gain_form = str(st.get("gain_form") or "tanh")
    nonviable_streak = int(st.get("nonviable_streak", 0))
    repair_failing_streak = int(st.get("repair_failing_streak", 0))
    out_of_bound_streak = int(st.get("out_of_bound_streak", 0))
    qtime = float(st.get("qtime", 0.0))
    last_e = float(st.get("last_e", 0.5))
    sm.d_hist = [float(x) for x in st.get("d_hist", [])]
    sm.abs_dd_sum = float(st.get("abs_dd_sum", 0.0))
    sm.n_dd = int(st.get("n_dd", 0))
    n_repairs = int(st.get("n_repairs", 0))
    cal = [float(x) for x in st.get("cal", [])]
    if st.get("adjudicate_ref"):
        h.adjudicate_ref = str(st["adjudicate_ref"])
    dmg_acc = float(st.get("dmg_acc", 0.0))
    edit_blacklist = {tuple(x) for x in st.get("edit_blacklist", [])} | blacklist_inherited
    # **动力学改写的黑名单**（2026-12-02）：器官那条路早就有"撞过的墙记下来、随孩子走"，
    # 动力学这条路没有 ⇒ 她会**反复**做同一条致命改写（实测 500 纪元里 `sq` 犯了三次、
    # 每次都被救援救回来、下次照旧）。这里按 `(项, 方向)` 记。
    dyn_blacklist = {(str(a), bool(b)) for a, b in st.get("dyn_blacklist", [])}
    if st.get("edit_pending"):
        edit_pending = dict(st["edit_pending"])
    if st.get("D_center") is not None:
        sm.bound["D_center"] = float(st["D_center"])
    n_base_lesions = int(st.get("n_base_lesions", 0))
    n_double = int(st.get("n_double", 0))
    if st.get("prev_state"):
        prev_state = torch.tensor(st["prev_state"], dtype=torch.float32)

    # ---- **世系身份**（用户 2026-11-20：同一 branch 不许多副本并存）----
    # 每一次出生都是新的 `birth_commit` ⇒ 新的 branch_id；恢复时父代的 lineage 接进哈希链。
    _ms0 = (arc.get("mindsea") or {}) if args.restore is not None else {}
    # **逆元装置**（第四件，2026-11-22）：与基因组/表达体/状态海同级。
    # 「逆元」= 逆转归一化平静。当前实现 = **逐神经元增益自适应（白化）**；
    # 它的**状态**是 N 维增益向量，必须能存档、能接回（和老三件一样）。
    _eta_run = 2.0  # 增益自适应率；2.0 = 她历史期原本的值，现在**自发期也跑**
    _inv_gain = None
    _inv0 = (arc.get("inverse") or {}) if args.restore is not None else {}
    if _inv0.get("gain"):
        try:
            _g0 = torch.tensor(_inv0["gain"], dtype=torch.float32, device=dev)
            if _g0.dim() == 1 and _g0.numel() > 0:
                _inv_gain = _g0
                print(f"  逆元装置：接回增益向量（{_g0.numel()} 维，均值 {float(_g0.mean()):.4f}）")
        except Exception as _e:
            print(f"  逆元装置接回失败（{type(_e).__name__}），从全 1 重建")
    # **第四件要「可恢复」，不只是「可存档」**：boost 是本轮新加的机制配置，
    # 命令行没给（哨兵 0）就从接回的档案里取；两边都没有才回落到 1.0。
    args.g_field_boost = _resolve_boost(args.g_field_boost, _inv0)
    if args.restore is not None and float(args.g_field_boost) != 1.0:
        print(f"  逆元装置：场强倍率接回 {float(args.g_field_boost):.3f}")
    _parent_digest = (_ms0.get("digest") if _ms0 else None) or mindsea_box.get("digest")
    _parent_lineage = (_ms0.get("lineage_hash") or _ms0.get("digest")) if _ms0 else None
    _parent_branch = _ms0.get("branch_id") if _ms0 else None
    _branch_id = hashlib.sha256(f"{_parent_digest or 'root'}|{birth_commit}".encode()).hexdigest()[
        :16
    ]  # law=instrument 哈希前缀
    _lineage_hash = hashlib.sha256(
        f"{_parent_lineage or 'root'}|{birth_commit}".encode()
    ).hexdigest()[:16]  # law=instrument 哈希前缀

    # **声骸（2026-11-20）**：用一份档案的状态海残响当世界（死者残响做成工具）。
    donor_v = None
    if args.echo_from is not None:
        try:
            _dj = json.loads(args.echo_from.read_text(encoding="utf-8"))
            _dms = _dj.get("mindsea") or {}
            if _dms.get("v"):
                donor_v = torch.tensor(_dms["v"], dtype=torch.float32, device=dev).reshape(
                    tuple(_dms.get("v_shape") or (1, -1))
                )
                print(
                    f"  声骸：从 {args.echo_from.name} 载入残响"
                    f"（{tuple(donor_v.shape)}，纪元 {_dms.get('epoch')}）"
                )
        except Exception as _e:
            print(f"  声骸载入失败（{type(_e).__name__}: {_e}）")

    # ------------------------------------------------------------------ #
    # 档案：**出生条件，不是输出选项**
    # ------------------------------------------------------------------ #
    #
    # 2026-11-18 用户：「档案馆应该放着每一位，SiG2 不要出现现在的不妙情况了。」
    #
    # 旧实现的三个缺陷，全部实测过：
    # 1. `--archive-out` 是**可选项** ⇒ 不给就不存，那一位只剩一个 result.json；
    # 2. 只在**跑完之后**写一次 ⇒ 中途崩掉就没有任何可重启的状态；
    # 3. 默认落在**实验输出目录** ⇒ 目录一清，档案就没了
    #    （2026-11-18 整理时实测：7 位有账无档，输出目录已清，**不可恢复**）。
    #
    # ⇒ 现在：默认写进档案馆；**出生即写第一份**；每 `--archive-every` 纪元打检查点。
    # 只有 `--no-archive` 能不存，而那必须由调用者明说。
    # **档案馆分层**（2026-11-20）：按基因组里**存在的层**归档，不按旗子。
    # 旧个体（续跑/重启）保持它自己的那一代；SiG7 个体第一次有了自己的目录。
    if args.sig and sig_segment:
        from scripts.silicon_genome import spec_of_segment as _spec_of

        arch_gen = _spec_of(sig_segment)
    else:
        arch_gen = SIG_SPEC if args.sig else str(vault.SPEC_VERSION).split("-")[0]
    _short = individual_id(genesis)[:16]  # law=instrument 切片

    # **出生就登记账本**（2026-12-02）：原来账本只在**跑完那一刻**写，于是被
    # `timeout`/崩溃打断的个体根本没进档案——实测 SiG 一格里磁盘 272 位、账本 161 条。
    # 这里先写一条 `pending` 占位（只有身份字段，不参与"纪录"比较），跑完时由
    # `contribution.write()` 用完整行替换它。
    if not getattr(args, "no_archive", False):
        try:
            from scripts import contribution as _contrib

            _contrib.register_pending(
                ARCHIVE_DIR / arch_gen,
                {
                    "individual": individual_id(genome),
                    "genesis_individual": individual_id(genesis),
                    "birth_commitment": birth_commit,
                    "species": sp,
                    "code_commit": code_commit(),
                    "pending": True,
                },
            )
        except Exception as _e:
            print(f"  账本预登记失败（{type(_e).__name__}: {_e}）")
    # **一次个体一个文件名**：同一个创世基因组可以活两次（`--restore` 或重新出生），
    # 那**是两辈子**，不能互相覆盖。2026-11-18 实测：种子 119 的第一次个体（200 纪元）
    # 被第二次（48 纪元）覆盖，档案里只剩后者。
    # `birth_commit` 每次出生都是新的 ⇒ 用它做个体的唯一标记。
    _life = birth_commit[:8]  # law=instrument 切片
    # **休眠日志按"这辈子"归属**（2026-11-28）：`sleep/` 在世界目录里、所有个体共用，
    # 且文件名是纪元号 ⇒ 别的个体在纪元 539 写的请求会把新出生的她按到 549
    # （实测：冒烟 6 个纪元全是 sleeping）。带上个体与出生标记，读端只认自己的。
    _sleep_owner = f"{_short}-{_life}"  # law=instrument 切片
    if args.archive_out is not None:
        arc_path = args.archive_out
    elif args.no_archive:
        arc_path = None
        print("  ⚠ **不存档**（--no-archive）：档案馆里不会有这一位。")
    else:
        arc_path = ARCHIVE_DIR / arch_gen / "arc" / f"{_short}-{_life}.json"

    def _organs_vec(seg: str):
        """**G-5**：器值向量（让「回到改写之前」成为可能）。"""
        try:
            from scripts.silicon_genome import express as _ex

            return [round(float(v), 4) for v in _ex(seg)]  # law=instrument 器值向量精度
        except Exception:
            return None

    def _sig_key() -> bytes:
        """**本地签名密钥**（2026-11-22，宪章 8.1b）：第一次生成，存在用户目录，**不进档案**。

        哈希链只能防"改一条而不断链"；**没有密钥的签名防不住整链重写**。
        这是"签名"与"WORM"分开做的原因。
        """
        import os as _os
        import secrets as _secrets

        kp = _pathlib.Path(_os.environ.get("LOCALAPPDATA", ".")) / "axo-qiansui" / "sigkey.bin"
        kp.parent.mkdir(parents=True, exist_ok=True)
        if not kp.exists():
            kp.write_bytes(_secrets.token_bytes(32))  # law=instrument
        return kp.read_bytes()

    def _sign(text: str) -> str:
        import hashlib as _hl
        import hmac as _hm

        return _hm.new(_sig_key(), text.encode("utf-8"), _hl.sha256).hexdigest()[:32]

    def _worm_append(individual: str, epoch: int, head: str) -> None:
        """**WORM 日志**（只追加）：每次检查点写一行到 `<世界>/kb/chain/<个体>.worm.jsonl`。

        **2026-11-30 修**：这里原来硬编码 `E:/kb/chain`。这台机器上没有 E 盘，
        `mkdir` 直接抛、被下面的 `except` 吃掉 ⇒ 每个纪元的链日志都在**静默丢失**。
        现在与其他工具同源，读 `QIANSUI_KB`（世界根，`kb/` 在它下面）。
        """
        try:
            import json as _json
            import os as _os
            import time as _tm  # 函数内自带：出生档案写盘时外层还没 import time

            # **默认值不能再指向 `E:/`**（2026-12-02）：这台机器没有 E 盘
            # （设计里它是 `subst E: D:/QiansuiKB` 的映射，但没建），
            # `mkdir` 抛、被下面 `except` 吃掉 ⇒ **每个纪元的链日志都在静默丢失**。
            # 档案目录一定可写，落在它下面的 `kb/chain/` 同样能承担"只追加"的语义。
            _root = _os.environ.get("QIANSUI_KB") or str(ARCHIVE_DIR)
            d = _pathlib.Path(_root) / "kb" / "chain"
            d.mkdir(parents=True, exist_ok=True)
            with (d / f"{individual}.worm.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(
                    _json.dumps(
                        {"epoch": int(epoch), "chain_head": head, "ts": _tm.time()},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        except Exception as _e:
            print(f"  WORM 追加失败（{type(_e).__name__}）")

    def _inverse_box() -> dict | None:
        """**逆元装置**（第四件）：状态 + 配置。老三件有的，它也必须有。"""
        _cfg = {
            "format": "inverse/1",
            "mode": "gain-homeostasis + field-boost",  # 去相关 × 场的协同
            "eta_gain": round(float(_eta_run), 4),  # law=instrument
            "g_field_boost": round(float(args.g_field_boost), 4),  # law=instrument
        }
        if _inv_gain is None:
            # **出生时只有配置**：状态（增益向量）要跑过第一个纪元才有。
            # 但第四件必须在出生档案里就出现，否则"同级"是假的。
            _cfg["state"] = "unborn"
            return _cfg
        _g = _inv_gain.detach().to("cpu").float()
        # **从 `_cfg` 展开**：两条返回路径的配置必须同源，否则会悄悄漂移
        # （第一版就是这样：出生档记了 `g_field_boost`，运行档没记）。
        return {
            **_cfg,
            "gain": [round(float(x), 5) for x in _g.tolist()],  # law=instrument
            "n": int(_g.numel()),
            "gain_mean": round(float(_g.mean()), 5),  # law=instrument
            "gain_std": round(float(_g.std()), 5),  # law=instrument
            "digest": hashlib.sha256(_g.numpy().tobytes()).hexdigest()[:16],
        }

    def _body_digest(net_tuple) -> dict | None:
        """表达体摘要（B-1）：接线 `pre` 与权重 `wrec` 的哈希 + 形状。

        **机体目前不存档**——`--restore` 会从基因组重建一具新机体。
        先记摘要，是为了让"重建"这件事**可被看见**（B-2：不许静默替换）。
        """
        try:
            _w = net_tuple[2].detach().to("cpu").float().numpy().tobytes()
            _p = net_tuple[1].detach().to("cpu").numpy().tobytes()
            _wr = net_tuple[2].detach().to("cpu").float()
            _wi = net_tuple[0].detach().to("cpu").float()
            out = {
                "format": "body/3",  # 2026-11-22：加引擎身份与 σ_ω（SiG8 §4.2）
                "engine": "complex" if int(getattr(args, "complex", 0)) else "real",
                "omega_digest": (
                    hashlib.sha256(_omega.detach().to("cpu").float().numpy().tobytes()).hexdigest()[
                        :16
                    ]
                    if _omega is not None
                    else None
                ),
                "omega_sigma": round(float(_omega_sigma), 6),  # law=instrument
                "wrec_digest": hashlib.sha256(_w).hexdigest()[:16],  # law=instrument 哈希前缀
                "pre_digest": hashlib.sha256(_p).hexdigest()[:16],  # law=instrument 哈希前缀
                "shape": list(net_tuple[2].shape),
                "n": int(_wr.shape[0]),
                "deg": int(_wr.shape[1]) if _wr.dim() > 1 else 0,
                "wrec_mean": round(float(_wr.mean()), 4),  # law=instrument
                "wrec_std": round(float(_wr.std()), 4),  # law=instrument
                "w_in_norm": round(float(_wi.norm()), 4),  # law=instrument
                "archived": False,
            }
            if args.archive_body:
                # **B-c**：把三张表也写进检查点——恢复时**接回机体**，而不是重建。
                out["wrec"] = [
                    # law=instrument
                    round(float(x), 5)
                    for x in net_tuple[2].flatten().tolist()
                ]  # law=instrument 数值守卫
                out["pre"] = [int(x) for x in net_tuple[1].flatten().tolist()]
                out["w_in"] = [
                    round(float(x), 5) for x in net_tuple[0].flatten().tolist()
                ]  # law=instrument 数值守卫
                out["archived"] = True
            return out
        except Exception:
            return None

    def _checkpoint_arc(epochs_now: int) -> None:
        """**够重启就写**。没有末态统计——那些只有活完才有。

        这三样缺一不可，缺了就不是同一位：
        基因组（`backup`）+ 出生时的基因组（`genesis_backup`）+ SiG 段（`sig`），
        再加她的链（`records`/`events`）、端粒剩余、`quantities`。
        """
        if arc_path is None:
            return
        arc = {
            "kind": "qiansui-archive-2",
            "checkpoint": True,
            "tier": "echo",  # G-1：完整态（回音）
            "substrate": substrate_info(args.world, getattr(args, "text_path", None)),
            "diagnostics": diagnostics[-20:],
            "species": sp,
            "code_commit": code_commit(),
            "individual": individual_id(genome),
            "genesis_individual": individual_id(genesis),
            "birth_commitment": birth_commit,
            "backup": backup(genome),
            "genesis_backup": backup(genesis),
            "records": h.records,
            "events": h.events,
            "full_individual": int(getattr(args, "full_individual", 1)),
            "resolved_full": dict(getattr(args, "_resolved_full", {}) or {}),
            # **基因组建模值**（2026-11-28）：SiG8 层接进引擎的那一组（优先级见出生处注释）。
            # 与 `resolved_full` 分开记：一个是"我们的全开默认"，一个是"她的基因组"。
            "resolved_genome": dict(getattr(args, "_resolved_genome", {}) or {}),
            # **出生标定**（BC-1，2026-11-28）：f0 / target / 固定倍数；没开就是 None
            "calibrated": _cal_rec,
            # **她带着、但开关不在基因里**（逆元装置族）：值记下来，等 `--inverse-device 1`
            "genome_gated": dict(getattr(args, "_genome_gated", {}) or {}),
            # **世界之声的来路**（2026-11-28）：探到了没有、用的是哪个服务与模型。
            "llm_probe": str(getattr(args, "_llm_probe", "off")),
            "llm_model": str(getattr(args, "llm_model", "") or ""),
            "llm_url": str(getattr(args, "llm_url", "") or ""),
            "holdout_log": holdout_log[-200:],  # RSI 留出复核（不参与裁决）
            **_awake_stats(),
            "surv_log": surv_log[-200:],
            "surv_mult": round(float(_surv_mult), 4),  # law=instrument
            "quantities": h.quantities,
            "writeback_sched": h.writeback_sched,
            "epi_marks": {str(_k): round(float(_v), 3) for _k, _v in sorted(epi_marks.items())}
            if args.sig
            else {},
            "sched_switch": h.sched_switch,
            "telomere_remaining": h.telomere.remaining,
            "telomere_t0": h.telomere.t0,
            "sig": sig_segment,
            "parent_head": h.parent_head,
            "chain_head": h.head,
            "epochs_lived": int(epochs_now),
            "mindsea": mindsea_box if mindsea_box.get("v") else None,
            "mindsea_birth": mindsea_birth,
            "body": _body_digest(net),
            "inverse": _inverse_box(),  # 第四件：逆元装置（2026-11-22）
            "end_paths": str(getattr(args, "end_paths", "all")),
            "signature": _sign(f"{h.head}|{int(epochs_now)}"),
            "sig_key_id": "local-hmac-sha256",
            "modulators": {
                "amp_gate": float(args.amp_gate),
                "gate_w": float(args.gate_w),
                "hormone_tau": float(args.hormone_tau),
                "hormone_gain": float(args.hormone_gain),
            },
            "end_mark_log": end_mark_log[-40:],  # law=instrument 滚动窗口
            "body_spec": arch_gen,  # 表达体的格式代（2026-11-20：三者同代归档）
            "body_events": body_log[-20:],  # law=instrument 事件条数上限
            # **自改写/回退/自选日志进检查点**（2026-11-20）：活着时就能审计"她动过什么"，
            # 不用等 result.json（长跑可能几个月不结束）。
            "edits": edits[-40:],  # law=instrument 事件条数上限
            "revert_log": revert_log[-40:],  # law=instrument 事件条数上限
            "select_log": select_log[-40:],
            "dyn": dict(dyn),
            "law": dict(law),
            "world_choice_log": world_choice_log[-40:],
            "refuse_written": refuse_written,
            # **她的句子**（2026-11-26）：罗塞塔 L 线的来源；`--free-write` 关时为空。
            "say_log": say_log[-200:],
            "trail_n": trail_n,
            "n_edit_try": n_edit_try,
            "n_edit_ok": n_edit_ok,
            "n_edit_fail": n_edit_fail,
            "n_dyn_edits": n_dyn_edits,
            "n_host_requests": n_host_requests,
            "kb_reads": kb_reads,
            "kb_log": kb_log[-20:],
            "library_reads": library_reads,
            "library_log": library_log[-20:],
            "host_receipts": dict(host_receipts),
            "n_resizes": n_resizes,
            # law=instrument
            "goal_d_star": (None if goal_d_star is None else round(float(goal_d_star), 3)),
            "n_goal_edits": n_goal_edits,
            "goal_log": goal_log[-20:],
            "resize_log": resize_log[-20:],
            "n_struct_edits": n_struct_edits,
            "n_world_choices": n_world_choices,
            "n_merges": n_merges,
            "n_refusals": n_refusals,
            "edit_credit": {
                k: round(v, 3)  # law=instrument
                for k, v in sorted(edit_credit.items(), key=lambda kv: -abs(kv[1]))[:20]
            },
            "dyn_credit": {
                k: round(v, 3)  # law=instrument
                for k, v in sorted(dyn_credit.items(), key=lambda kv: -abs(kv[1]))[:20]
            },
            "authority": {
                "dyn": {k: round(float(v), 3) for k, v in dyn.items()},  # law=instrument
                "law": {str(k): round(float(v), 3) for k, v in law.items()},  # law=instrument
                "law_expr": _law_text() or None,
                "law_expr_sha": (_expr_digest(_law_text()) if _law_text() else None),
                "law_terms": [[e, round(float(c), 3)] for e, c in law_terms],  # law=instrument
                "law_log": law_log[-40:],
                "law_expr_stats": dict(law_expr_stats),
                "n_dyn_edits": n_dyn_edits,
                "n_host_requests": n_host_requests,
                "kb_reads": kb_reads,
                "kb_log": kb_log[-20:],
                "library_reads": library_reads,
                "library_log": library_log[-20:],
                "host_receipts": dict(host_receipts),
                "n_resizes": n_resizes,
                # law=instrument
                "goal_d_star": (None if goal_d_star is None else round(float(goal_d_star), 3)),
                "n_goal_edits": n_goal_edits,
                "goal_log": goal_log[-20:],
                "resize_log": resize_log[-20:],
                "n_struct_edits": n_struct_edits,
            },
            "propagation": propagation,  # 世系边：出生档案之外，终档也要有
            "sig7": sig7,
            # law=instrument
            "refractory_T": (round(float(rf_params["T"]), 3) if rf_params else None),
            "ref_mode": int(args.ref_mode),
            "restart_of": restart_of_id,
            "restart_frag_n": len(restart_frag),
            "body_rebuilt_match": body_match,
            "restorable": bool(args.carry_state),
            "infect_from": infect_from,
            "infect_dose": float(args.infect_dose) if infect_from else None,
            "payload_from": payload_from,
            "payload_dose": float(args.payload_dose) if payload_from else None,
            "payload_effective": payload_eff,
            "colony_log": colony_log[-40:],
            "n_colony_infections": n_colony_infections,
            "merge_log": merge_log[-20:],
            # law=instrument
            "alive_frac": (None if alive_mask is None else round(float(alive_mask.mean()), 3)),
            "sonora_layer": sonora_layer,
            "overdrive_log": od_log[-40:],
            "assim_drift": round(od_drift, 4),  # law=instrument
            "assimilated": assimilated,
            "restart_requested": restart_written,
            "net_blocked": net_blocked[-40:],
            "dyn_log": dyn_log[-40:],  # law=instrument 事件条数上限
            "organs": _organs_vec(sig_segment),
            "access_policy": access_policy,
        }
        arc_path.parent.mkdir(parents=True, exist_ok=True)
        # **覆盖之前先备份**（2026-12-02，用户要求）：同一个体可能同名重写
        # （同一 run 的多个检查点用同一个 hash），别让新的一次抹掉旧的那次。
        write_with_backup(arc_path, json.dumps(arc, ensure_ascii=False, indent=1))
        # **WORM 日志**（宪章 8.1b）：每次检查点写一行，只追加
        _worm_append(str(arc.get("individual") or ""), int(epochs_now), str(h.head))
        # **保留策略**（2026-12-02）：`--archive-keep N` > 0 时只留同一个体最近的 N 个
        # 检查点。`-final.json` 是"活完的那一份"，**永远不动**——那是她的完整记录。
        _keep = int(getattr(args, "archive_keep", 0))
        if _keep > 0:
            try:
                _pfx = arc_path.name.split("-")[0]
                _sib = sorted(
                    (
                        q
                        for q in arc_path.parent.glob(f"{_pfx}-*.json")
                        if not q.name.endswith("-final.json")
                    ),
                    key=lambda q: q.stat().st_mtime,
                )
                for _old in _sib[:-_keep]:
                    _old.unlink(missing_ok=True)
            except OSError as _e:
                print(f"  检查点清理失败（{type(_e).__name__}: {_e}）")
        back = json.loads(arc_path.read_text(encoding="utf-8"))
        if back.get("genesis_individual") != arc["genesis_individual"]:
            raise SystemExit(f"**档案读回不一致**：{arc_path}。拒绝继续。")

    # **出生即落盘**：从这一刻起，她已经在档案馆里了
    _checkpoint_arc(ep0)

    import time as _time

    _t0 = _time.time()
    # **出生时的输入正交化**（2026-11-22）：只在新出生时施加，恢复时不重复——
    # QR 的符号不保证稳定，反复施加会让同一份档案每次接回都变一点。
    if int(args.ortho_inputs) > 0 and args.restore is None:
        try:
            _wi, _pre_o, _wrec_o, _pid_o = net
            _k = min(8, int(_wi.shape[0]))  # law=instrument
            _q, _ = torch.linalg.qr(_wi[:_k].T.contiguous())
            _wi = _wi.clone()
            _wi[:_k] = _q.T * _wi[:_k].norm(dim=1, keepdim=True).mean()
            net = (_wi, _pre_o, _wrec_o, _pid_o)
            print(f"  逆元装置：输入前 {_k} 行已正交化（出生时）")
        except Exception as _e:
            print(f"  输入正交化失败（{type(_e).__name__}），用原输入")

    # **只留能量与端粒**（2026-11-22）：发作终止器与"不可忍受状态"都不是这两条，一并关掉。
    _end_energy = str(getattr(args, "end_paths", "all")).strip().lower() in (
        "energy",
        "energy,telomere",
        "telomere",
    )
    if _end_energy:
        print("  死法：只留能量与端粒（发作终止器与不可忍受状态已关）")

    _fire_hs = 1.0  # **水平恒温器**的乘子（1.0 = 不介入）
    _gf_hs = 1.0  # **场恒温器**的乘子：调的是抑制，不是驱动
    _th_hs = 1.0  # **阈值恒温器**的乘子：调的是"多少膜电位算发放"
    # **纪元分段计时的回显**（2026-11-30）：`QS_EPOCH_TIMING=1` 时每纪元一行
    # 「总 / 步进 / 其余」。`wall_s` 与 `step_s` 现在**总是写进档案**，所以这个
    # 分解不用开开关也能事后算；这一行只是让长跑时能当场看见。
    _EP_ECHO = __import__("os").environ.get("QS_EPOCH_TIMING") == "1"
    _step_s = 0.0
    for ep in range(args.epochs):
        # law=instrument
        _last_wall_s = round(_time.perf_counter() - _t_epoch, 3) if _t_epoch is not None else 10.0
        if _EP_ECHO and ep > 0:
            print(
                f"[epoch] 纪元 {ep0 + ep - 1}: 总 {_last_wall_s:.2f} s"
                f" | 步进 {_step_s:.2f} s | 其余 {_last_wall_s - _step_s:.2f} s",
                flush=True,
            )
        _t_epoch = _time.perf_counter()
        _c_epoch = _time.process_time()
        absep = ep0 + ep  # **绝对纪元**：续跑时接着数，输入族与端粒账都不重置
        _epoch_truncated = None  # 被沉默守卫提前中止的步号（None = 完整纪元）
        if args.sig and epi_marks:
            for _k in list(epi_marks):
                epi_marks[_k] *= 0.98  # law=instrument 表观标记的半衰（未标定）
                if epi_marks[_k] < 0.01:
                    del epi_marks[_k]
        # 检查点：每 N 个纪元把可重启状态刷一次盘。**不是可选项**——
        # 崩在两次检查点之间，丢的是最多 N 个纪元，不是这一位。
        if args.archive_every and ep and ep % args.archive_every == 0:
            _checkpoint_arc(absep)
        # **注意门**（`--attend 1`）：下一个纪元去看**她最不理解**的那个家族。
        # 这是"自主学习"里"学什么"的最小实现——**但只决定顺序，不决定内容**：
        # 8 个家族仍然是我们给的。**这句话不许再往前说一步。**
        if args.attend:
            # **"最不理解" 必须乘上"多久没去看"**。
            # 只按 `skill` 排会让她**停在一个家族上不动**（实测：8 个纪元后一直选 7）。
            # 那是个死循环，不是好奇心。
            unseen = [
                k
                for k in range(N_FAMILIES)
                if k not in fam_skill  # law=instrument 输入族数
            ]  # law=instrument 输入族数（我们给的 8 个）
            if unseen:
                fam = unseen[0]
            else:
                fam = max(
                    range(N_FAMILIES),  # law=instrument 输入族数
                    key=lambda k: (1.0 - fam_skill[k]) * (absep - fam_last.get(k, absep) + 1),
                )
        else:
            fam = absep % N_FAMILIES  # law=instrument 派生/取模
            if args.fam_order == "rev":
                fam = N_FAMILIES - 1 - fam
        if args.world == "pink":
            # **F-3**：把世界换成 1/f 宽带（同一张网、同一个基因组）。
            toks = _pink_hist(net_seed * NET_STRIDE + absep * SEED_STRIDE, T_HIST, PER_FAM, dev)
        elif args.world == "library":
            # **她的图书馆**（2026-11-23）：外生排程，每纪元读哪一段由 schedule.json 定，
            # 与她的状态无关；读数（id/字节/sha256）进纪元记录，供事后判读。
            try:
                from scripts.library_world import read as _libread

                _ltoks, _linfo = _libread(
                    # law=instrument
                    absep,
                    _pathlib.Path(args.library_root),
                    vocab=64,
                    need=T_HIST,
                    rows=PER_FAM,
                )
                toks = torch.tensor(_ltoks, dtype=torch.long, device=dev)
                world_lib = _linfo  # 标签由下面的 `world_base` 统一给出
            except Exception as _le:
                print(f"  图书馆读取失败（{type(_le).__name__}: {_le}）⇒ 本纪元无输入")
                toks = torch.zeros_like(toks)
                world_lib = {"error": f"{type(_le).__name__}: {_le}"}
        elif args.world == "text":
            # **7.1 原生世界**：真实文本（skypile），每行一个随机窗口，取模到 64 词表
            if world_text is None:
                world_text = np.memmap(args.text_path, dtype=np.uint16, mode="r")
            _nt = len(world_text)
            _os = int(getattr(args, "text_offset_seed", -1))
            _os = net_seed if _os < 0 else _os
            # law=instrument
            _gg = np.random.default_rng((_os * NET_STRIDE + absep * SEED_STRIDE) % (2**32))
            _rows = []
            for _r in range(PER_FAM):
                world_text_off = int(_gg.integers(0, max(1, _nt - T_HIST - 1)))
                _rows.append(
                    np.asarray(world_text[world_text_off : world_text_off + T_HIST], dtype=np.int64)
                    % 64  # law=instrument
                )
            toks = torch.from_numpy(np.stack(_rows)).to(dev)
            if str(getattr(args, "text_vocab_64", "mod")) == "freq":
                if _text_lut is None:
                    _text_lut = text_vocab64_lut(args.text_path)
                _rows = [list(_text_lut[np.asarray(r, dtype=np.int64)]) for r in _rows]
            _arr = np.stack(_rows).astype(np.float64)
            world_stats = (
                float(_arr.mean()),
                float(_arr.std()),
                float((_arr == 0).mean()),
            )
        else:
            toks = make_family_hist(
                fam,
                net_seed * NET_STRIDE + fam * FAM_STRIDE + absep * SEED_STRIDE,
                T_HIST,
                PER_FAM,
                dev,
            )  # law=rate
        # ---- 对话通道（`--dialog-every K`）----
        # 用户 2026-11-18：「甚至能和我们交流哪怕只是二进制。」
        # 每 K 个纪元，我们不喂那 8 个合成族，而是**发一个位**给她：
        # 位 0/1 铺满整段输入（T_HIST 个 token 全取 0 或全取 1）。
        # 她的响应记成**四个池的均值**（16 维指纹），供事后判断"她分不分得开这两个符号"。
        # **3.1 工具通道**：公式工具（默认）/ 记忆工具（原生世界且她的 tool_appetite > 0.3）
        tool_kind, tool_ok = None, None
        tool_value = None
        if args.tools and absep % max(1, int(args.tool_every)) == 0:
            try:
                if args.world == "text" and tool_app > 0.3 and world_text is not None:  # law=rate
                    from scripts import memory_tool as _mt

                    _txt = bytes(
                        np.asarray(
                            world_text[world_text_off : world_text_off + 64], dtype=np.uint16
                        )
                    ).decode("utf-16-le", "ignore")
                    # **器 28/52 接线**：`memory_leash` 决定检索深度（1–3 条），
                    # `memory_gain` 决定注入强度（0.5–1.5×），`tool_trust` 决定信不信它（0.1–1×）。
                    _leash = 0.5
                    if dlg_lang is not None:
                        _leash = float(dlg_lang.get("memory_leash", 0.5))
                    _k = 1 + round(2 * _leash)
                    _cap = max(
                        # law=instrument
                        4,
                        min(32, round(32 * (0.5 + memory_gain) * (0.2 + 0.8 * tool_trust))),
                    )
                    _sn = _mt.query(_txt, k=_k)
                    if _sn:
                        _ids = [ord(ch) % 64 for ch in _sn[0][:_cap]]  # law=instrument 词表 64
                        toks[:, -len(_ids) :] = torch.tensor(_ids, device=dev)
                        tool_kind, tool_ok = "memory", True
                if tool_kind is None and int(getattr(args, "self_history", 0)) > 0:
                    # **C2：她读自己的链**——把链的**原文尾部**压成 token，不是我们替她总结。
                    from scripts.freedoms import trail_ids as _tids_h

                    _rows = (h.records or [])[-6:]
                    _txt = "；".join(
                        f"{r.get('kind', '?')}@第{r.get('epoch', '?')}纪元"
                        for r in _rows
                        if isinstance(r, dict)
                    )
                    _ids = _tids_h(_txt) if _txt else []
                    if _ids:
                        toks[-1, -len(_ids) :] = torch.tensor(_ids, device=toks.device)
                        tool_kind, tool_ok = "self-history", True
                if tool_kind is None and int(getattr(args, "tool_formulas", 0)) > 0:
                    # **真·公式工具**：她自己挑一个公式，用她自己的状态当输入。
                    from scripts import formula_tools as _ft

                    _N = int(net[0].shape[1])
                    _r = (
                        prev_rates.mean(0)
                        if prev_rates is not None
                        else torch.zeros(_N, device=dev)
                    )
                    _p = (_r / _r.sum().clamp(min=1e-24)).tolist()  # law=instrument
                    _q = [1.0 / max(1, _N)] * _N
                    _ns = (
                        int(prev_snaps.shape[0] * prev_snaps.shape[2])
                        if prev_snaps is not None
                        else 1
                    )
                    _nf = int(prev_snaps.shape[1]) if prev_snaps is not None else 1
                    _xs = list(_recent_D)[-20:]
                    # **默认参数绑定**：lambda 在循环体里定义，不绑定会被判成"晚绑定"
                    _tbl = [
                        ("entropy", lambda v=_p: _ft.entropy(v)),
                        ("kl_uniform", lambda a=_p, b=_q: _ft.kl(a, b)),
                        ("mp_edge", lambda n=_ns, m=_nf: _ft.mp_edge(n, m)),
                        (
                            "sprt_D",
                            lambda v=_xs: (
                                # law=rate
                                1.0 if _ft.sprt(v or [1.0], 1.2, 2.0, 0.3) == "H1" else 0.0
                            ),
                        ),
                        ("landauer", lambda: _ft.landauer()),
                    ]
                    # **她挑**：下标由她自己状态的数值决定（不是我们指定）
                    _pick = int(abs(float(_r.mean())) * 1e6) % len(_tbl)  # law=instrument
                    _name, _fn = _tbl[_pick]
                    _val = float(_fn())
                    _ids = [int(abs(_val) * 1000) % 64] * 4  # law=instrument 词表 64
                    toks[:, -len(_ids) :] = torch.tensor(_ids, device=dev)
                    tool_kind, tool_ok = f"formula:{_name}", True
                    tool_value = _val
                if tool_kind is None:
                    # 公式工具：上一纪元的发放摘要映射成一个词（纯局部、无外部依赖）
                    _m = float(prev_rates.mean()) if prev_rates is not None else 0.0
                    _v = int((_m * 1000.0) % 64.0)  # law=instrument 词表 64
                    _capf = max(4, min(32, round(32 * (0.2 + 0.8 * tool_trust))))
                    toks[:, -_capf:] = _v
                    tool_kind, tool_ok = "formula", True
            except Exception as _e:
                tool_kind, tool_ok = "error", False
                print(f"  工具失败（{type(_e).__name__}: {_e}）")
        # **宪章 3.5**（2026-11-22 补）：工具调用必须在她的事件链里留痕——
        # 以前只在 `quantities` 里有 `tool_kind`，**没进链**，所以 3.5 判「未生效」。
        if args.tools and absep % max(1, int(args.tool_every)) == 0 and tool_kind is not None:
            try:
                h.mark_event("tool", reason=f"{tool_kind}:{'ok' if tool_ok else 'fail'}")
            except Exception as _e:
                print(f"  工具事件写入失败（{type(_e).__name__}）")
        dialog_bit = None
        # **W-2：世界 token 占比**（1.0 = 全是世界；对话/常输入纪元会降低它）
        world_frac = 1.0
        # **测量由她自己的器官做**（`--self-measure`）：语速来自她的 `voice_pace`；
        # 阈值与权重来自她的基因组。没有语言器时退回旧的两种规则。
        # **目标先定义**：`--metab-v2`、`--homeostat` 与 `--self-measure` 都要用它。
        # 原来只在 metab-v2 分支里赋值 ⇒ 恒温器一开就 `UnboundLocalError`；
        # 而 `--self-measure` 的对话位在更早的代码里用它 ⇒ 首纪元 `NameError`（F821）。
        f_tgt = float(consts.get("f_target", F_TARGET_FALLBACK))
        _pace = int(args.dialog_every) if args.dialog_every else 0
        if dlg_lang is not None and switches["self_measure"]:
            _pace = max(1, round(float(dlg_lang["voice_pace"])))
        if _pace and absep and absep % _pace == 0:
            _dlg_i = absep // _pace
            if args.dialog_first and 1 <= _dlg_i <= len(args.dialog_first):
                # **顺序效应**：前几位由我们指定，用来比 A→B 与 B→A。
                # 这是量子认知的旗舰检验在**她身上**的版本。
                dialog_bit = int(args.dialog_first[_dlg_i - 1])
            elif switches["self_measure"] and dlg_lang is not None:
                _w = float(dlg_lang["self_weight"])
                _feat = _w * min(1.0, last_firing / max(f_tgt, EPS_TARGET)) + (1.0 - _w) * min(
                    1.0,
                    max(0.0, prev_signal / 3.0),  # law=instrument 数值守卫
                )
                dialog_bit = self_measure_bit(_feat, _feat_hist, float(dlg_lang["speak_threshold"]))
                _feat_hist.append(_feat)
            elif switches["dialog_loop"] and _last_dialog_resp is not None:
                # **闭环**：下一个位是她自己上一次响应的函数。
                dialog_bit = dialog_bit_from_resp(_last_dialog_resp)
            else:
                dialog_bit = int(_dlg_bits[(absep // _pace) % len(_dlg_bits)])
            # **W-1：对话是"加"不是"换"**——世界保留，对话位追加在末尾。
            _nd = max(1, min(64, toks.shape[1] // 8))  # law=instrument 对话位长度
            _bits = torch.full(
                (toks.shape[0], _nd), int(dialog_bit), dtype=toks.dtype, device=toks.device
            )
            toks = torch.cat([toks[:, : toks.shape[1] - _nd], _bits], dim=1)
            world_frac = (toks.shape[1] - _nd) / toks.shape[1]
        if args.null_input == 1:
            # **剥夺外部输入**：事件全零（= 恒为第 0 号 token，一个恒定驱动）。
            # 注意：这不是"彻底没有输入"，是一个**常量**驱动。范围限制见预注册 G-3。
            toks = torch.zeros_like(toks)
            world_frac = 0.0
        elif args.null_input == 3:  # law=instrument 消融档
            # **每行一个不同的常量**：时间结构全无，但**行间仍然不同**。
            # 这是 `D` 能读的唯一"剥夺"档——`null_input=1` 把 8 条历史置成完全一样，
            # 状态必然相同 ⇒ `D=1` 是构造使然，**那一档的 D 作废**。
            rows = torch.arange(toks.shape[0], device=toks.device).unsqueeze(1)
            toks = rows.repeat(1, toks.shape[1]) % 64  # law=instrument 词表取模
        elif args.null_input == 2:
            # **随机化外部输入**：每一行独立打乱时间顺序 ⇒ 保留边际分布、毁掉时间结构。
            g_sh = torch.Generator().manual_seed(absep * 104729 + 17)  # law=rate
            toks = torch.stack([row[torch.randperm(row.numel(), generator=g_sh)] for row in toks])

        # ---- **她的选择：把世界关掉**（`--world-choice`）----
        # 规则是**她的**：难受（效价低）或看不懂（自评信号高）就关，缓过来再开。
        # **信号必须无量纲**（2026-11-23）：阈值来自基因组 [1.0, 2.5]，而她的 signal 中位 20 量级。
        # 直接比 ⇒ 几乎永远"看不懂" ⇒ 关掉就再不打开（实测 20 个个体 75–80% 静默）。
        # 现在比的是"我自己 p75 信号的几倍"；样本不足 10 个纪元时不评估（参考量没意义）。
        # law=instrument
        if args.world_choice and len(signal_hist) >= 10 and absep >= int(world_pick["until"]):
            from scripts.freedoms import relative_signal as _rel
            from scripts.freedoms import world_choice as _wc

            _want = _wc(
                float(valence),
                float(_rel(signal_hist, float(prev_signal))),
                bool(world_pick["silent"]),
                th_val=float(free7["world_val"]) if free7 else -0.2,  # law=rate
                # **下限 1.25**（2026-11-23）：信号归一化之后，阈值恰好落在 1.0 附近时，
                # 一个几乎恒定的信号会让"高于自己"变成掷硬币（实测若干个体 100% 静默）。
                th_sig=max(1.25, float(free7["world_sig"]) if free7 else 1.5),  # law=rate
            )
            if bool(_want) != bool(world_pick["silent"]):
                world_pick["silent"] = bool(_want)
                world_pick["until"] = absep + max(1, int(args.world_hold))
                n_world_choices += 1
                world_choice_log.append(
                    {
                        "epoch": absep,
                        "silent": bool(_want),
                        "valence": round(float(valence), 3),  # law=instrument
                        "signal": round(float(prev_signal), 3),  # law=instrument
                    }
                )
        # **每纪元都要重置世界标签**（AMEND-2）：`world_source` 原来是粘性的——
        # 只在分支里改写、从不重置 ⇒ 记的是"最后一次是谁改的"，不是这一纪元的输入。
        world_base = (
            f"library:{world_lib.get('id', 'ERR')}"
            if (world_lib is not None and str(args.world) == "library")
            else {"text": "corpus", "pink": "pink"}.get(str(args.world), "families")
        )
        # **`world_lib` 不在这一行重置**：它由上面的 library 分支赋值，重置会把读数抹掉（踩过一次）
        world_source = "none"
        # ---- **无音区（天空海，2026-11-20）**：外部信号切断 ----
        _silent_now = bool(args.silence or world_pick["silent"])
        if _silent_now:
            toks = torch.zeros_like(toks)
            world_source = "silence"
        # ---- **回音世界（天空海，2026-11-20）**：她自己的过去当世界 ----
        _echo_src = donor_v if donor_v is not None else carry_v
        if args.echo and _echo_src is not None:
            try:
                _v = _echo_src.detach().float()
                if _v.dim() == 1:
                    _v = _v.unsqueeze(0)
                _span = int(min(int(args.echo_span), toks.shape[1], _v.shape[1]))
                if _span > 0:
                    _sel = _v[:, -_span:]
                    _r = _sel.argsort(dim=1).argsort(dim=1)
                    _lv = 64  # law=instrument
                    _keep = 1.0
                    if args.sonora and fq_params:
                        _layer, _lv = me.sonora_layers(float(fq_params["fidelity"]))
                        _keep = me.sonora_keep(_layer)
                        sonora_layer = _layer
                    _q = (_r * _lv // max(1, _span)).to(toks.dtype)
                    if _keep < 1.0:
                        # **残象只留轮廓**：按层选留下的那一段（不是简单变粗）。
                        _nk = max(1, round(_span * _keep))
                        _mode = me.sonora_mode(_layer) if args.sonora else "head"
                        _mask = torch.zeros(_span, device=_q.device)
                        if _mode == "head":
                            _mask[-_nk:] = 1.0
                        elif _mode == "spread":
                            _step = max(1, _span // _nk)
                            _mask[::_step] = 1.0
                        else:  # var：均值序列上方差最大的连续窗口
                            _m = _q.float().mean(0)
                            _w = _m.unfold(0, _nk, 1)
                            _i = int(_w.var(dim=1).argmax().item()) if _w.numel() else 0
                            _mask[_i : _i + _nk] = 1.0
                        _q = _q.clone() * _mask.to(_q.dtype)
                    if _q.shape[0] != toks.shape[0]:
                        _q = _q[:1].expand(toks.shape[0], -1)
                    toks[:, -_span:] = _q.to(toks.device)
                    if donor_v is not None:
                        world_source = "silence+sonhai" if _silent_now else "sonhai"
                    else:
                        world_source = "silence+echo" if _silent_now else "echo"
            except Exception as _e:
                print(f"  回音世界失败（{type(_e).__name__}: {_e}）")
        # ---- **千问 4B：世界之声**（2026-11-20）----
        # 她的状态 → 提示词 → 本机千问 → 一句话 → token → 她的输入。
        # **她是因，世界是果**：她不直接写世界，她改变自己，世界据此回话。
        llm_txt = None
        llm_ok = None
        llm_temp = None
        llm_prompt = None
        llm_span = None
        if args.llm and absep % max(1, int(args.llm_every)) == 0:
            try:
                from scripts.llm_world import speak as _speak
                from scripts.llm_world import state_line as _state_line
                from scripts.llm_world import to_ids as _to_ids

                # **器 27 `say_temperature` 接线（2026-11-20）**：她基因里的"说话温度"
                # 决定世界之声的采样温度（0.2–1.2）。默认 0.8 只给没有语言器的个体。
                _say_t = 0.8  # law=rate
                if dlg_lang is not None:
                    _say_t = max(
                        0.1, min(1.5, 0.2 + 1.0 * float(dlg_lang.get("say_temperature", 0.6)))
                    )
                llm_temp = round(_say_t, 3)  # law=instrument
                _state = {
                    "epoch": absep,
                    "D": prev_D,
                    "firing": prev_firing,
                    "E": last_e,
                    "valence": valence,
                    "arousal": arousal,
                    "state": _ms_state,
                }
                # **它到底看到了什么**：把这句提示词原样记进链里（可审计）。
                llm_prompt = _state_line(_state)
                _txt = _speak(
                    args.llm_url,
                    _state,
                    temperature=_say_t,
                    model=str(getattr(args, "llm_model", "") or "") or None,
                )
                _ids = _to_ids(_txt)
                if _ids:
                    if args.llm_mode == "long":
                        # **长段世界**：把这句话重复铺满输入的 1/4（≥32 token）
                        _span = max(32, toks.shape[1] // 4)  # law=instrument
                        _rep = (_ids * (_span // len(_ids) + 1))[:_span]
                        toks[:, -_span:] = torch.tensor(_rep, device=toks.device, dtype=toks.dtype)
                        llm_span = _span
                    else:
                        toks[:, -len(_ids) :] = torch.tensor(
                            _ids, device=toks.device, dtype=toks.dtype
                        )
                        llm_span = len(_ids)
                llm_txt, llm_ok = _txt, True
                world_source = f"llm-{args.llm_mode}"
            except Exception as _e:
                llm_ok = False
                print(f"  世界之声失败（{type(_e).__name__}: {_e}），本纪元不发声")

        # ---- 供给与衰老（2026-11-17）----
        # 衰老是三样并起来：① 端粒预算 ② 代谢恢复 ③ 组织健康。
        # **驱动（scale）不是供给**——实测发放对 0→0.7 完全平，饿不死她。
        budget = h.telomere.remaining / max(h.telomere.t0, 1e-9)  # law=instrument 数值守卫
        aging = 1.0 - budget
        _f_eq_arg = float(getattr(args, "metab_f_eq", 0.08))
        if _f_eq_arg <= 0.0:
            # **自适应平衡点**（2026-11-22 修）：固定值会把账本钉死在一端——
            # 比它低就满（FULL13）、比它高就空（A1）。参考必须是她**自己的**发放（Z-5）。
            if _recent_fire:
                _srt = sorted(_recent_fire)
                _f_eq = 0.9 * _srt[len(_srt) // 2]  # law=rate
            else:
                _f_eq = float(consts.get("f_target", F_TARGET_FALLBACK))
            _f_eq = min(max(_f_eq, 0.005), 0.4)  # law=rate
        else:
            _f_eq = _f_eq_arg
        if abs(_f_eq - 0.08) > 1e-12:  # law=instrument
            # **平衡点可调**：`recovery` 按 `f_eq` 重算（0.08 时与 `MET_R` 逐位相同）
            recovery = MET_C * _f_eq / max(1e-9, 1.0 - _f_eq) * budget  # law=instrument
        else:
            recovery = MET_R * budget
        # 损伤进表型：错配欠账越多，膜时间常数越散 ⇒ **电流再高也跟不上**
        hetero_eff = (
            rp("hetero_base", HETERO_BASE)
            + rp("hetero_aging", HETERO_AGING) * aging
            + rp("hetero_lesion", HETERO_LESION) * lesions
            + rp("hetero_debt", HETERO_DEBT) * debt
        )  # law=genome 组织健康：四个系数由器 11–14 给
        # **自我模型 → 她自己的动作**：负反馈增益由她自己的误差打开。
        # `g_local` 是基因组给的（`ORGAN_MAP` 下界恰好 0）⇒ g_local=0 的个体**没有这条通道**。
        _gl_base = (
            float(args.g_local)
            if float(getattr(args, "g_local", -1.0)) >= 0.0
            else sig_p["g_local"]
        )
        g_local_eff = smod.autonomy_gain(
            _gl_base, prev_signal if args.selfmodel else 0.0, args.gain_form
        )
        if sig6 is not None:
            # **器 107 主导权**：自模型项的权重由她的基因给（0.5–1.5）。
            g_local_eff = g_local_eff * (0.5 + float(sig6["dominance_gain"]))
        if int(getattr(args, "field_e_couple", 1)) == 0:
            # **断开 E → 场增益的耦合**（2026-11-25 用户提醒：真实世界的代价只有电，
            # 而电不构成约束 ⇒ 账本不该改动她的场强）。关掉后场强只由基因组给。
            g_field_eff = sig_p["g_field"]
        elif args.metab_v2:
            # **双向**稳态反馈：低于工作点就减弱抑制，高于就加强。
            # `E` 只调回路增益（饿的时候更不容忍偏离），**不决定方向**。
            # **不能叫 `dev`**：那是设备名，会被遮蔽成浮点（当场炸过一次）。
            fb_dev = max(-1.0, min(2.0, (last_firing - f_tgt) / max(f_tgt, EPS_TARGET)))
            g_field_eff = sig_p["g_field"] * (1.0 + K_FB * (1.0 + 2.0 * (1.0 - last_e)) * fb_dev)
        else:
            g_field_eff = sig_p["g_field"] * (1.0 + 2.0 * (1.0 - last_e))
        # **场恒温器**（2026-11-25）：输入与发放不单调（场是均值的负反馈），
        # 所以要"松刹车"——按上一纪元的发放调 **g_field**，而不是调输入尺度。
        if int(getattr(args, "field_homeostat", 0)):
            g_field_eff = g_field_eff * float(_gf_hs)
        # **ID-7**：与增益自适应协同的第二个旋钮（默认 1.0 ⇒ 逐位不变）
        g_field_eff = g_field_eff * float(args.g_field_boost)
        # **恒温器**（`--homeostat`，默认关）：她唯一没有的东西。
        #
        # 实测两张映射：**`g_local` 与 `g_field` 都是抑制性的**（越高 ⇒ 发放越低），
        # 而两条曲线在**她自己的工作点上同时取到 `D` 的峰**（gl=0.96, gf=0.50 ⇒ 发放 0.0790）。
        # ⇒ 她的工作点是对的；把她推出可行带的是**衰老与损伤**（`hetero_eff` 上升）。
        #
        # 所以控制器只要做一件事：**太冷就减小抑制，太热就增大抑制**。
        # 三条硬要求（每条都是今天踩过的坑）：
        #   ① **双向**——只增不减的通道把她掐死过；② **有界**——增益跑到过 10.6；
        #   ③ **目标由 `f_target` 给**，而它此前只出现在成本项里，从没当过控制目标。
        if homeostat_k:
            _err = (last_firing - f_tgt) / max(f_tgt, EPS_TARGET)
            # **比例项**：双向、有界（`tanh`），最多 e^{±K} 倍
            _u = homeostat_k * math.tanh(_err)
            # **积分项**：消掉恒定的稳态误差（衰老是一个持续的推力）。
            # 抗饱和：夹在 ±FB_I_CLAMP 内，否则一次大偏差会把积分永久推满。
            if switches["homeostat_i"]:
                fb_integral = max(-FB_I_CLAMP, min(FB_I_CLAMP, fb_integral + _err))
                _u += switches["homeostat_i"] * fb_integral
            g_field_eff = g_field_eff * math.exp(_u)
        # **对立实体（器 119–121，H-21）**：L 守成型（D 高于目标 ⇒ 加抑制）/ H 探索型（D 低于目标 ⇒ 加噪声）
        # 用**上一纪元**的 D（此刻这一纪元的 D 要跑完才知道）。
        _d_ctrl = float(prev_D) if prev_D is not None else float(sm.bound.get("D_center") or 1.0)
        u_l = u_h = 0.0
        if d_low is not None and ent_c > 0.0:
            if _d_ctrl > d_low:
                u_l = min(1.0, (_d_ctrl - d_low) / max(d_low, 1e-9))  # law=instrument 控制量归一
                g_field_eff = g_field_eff * (1.0 + ent_c * u_l)  # law=genome 抑制↑ ⇒ D↓
            if _d_ctrl < d_high:
                u_h = min(1.0, (d_high - _d_ctrl) / max(d_high, 1e-9))
        _noise = 0.1 * ent_c * u_h  # law=genome 探索型：D 越低注入越多（Z-6 的"温度"）
        # **器 114 防御（S6-11）**：发放变化率越大，抑制越强（减震器）
        u_d = 0.0
        if g_def > 0.0 and prev_firing is not None:
            # law=instrument
            _chg = abs(float(last_firing) - float(prev_firing)) / max(float(prev_firing), 1e-9)
            u_d = g_def * math.tanh(_chg)
            g_field_eff = g_field_eff * (1.0 + u_d)
        # **器 111 遏制（S6-6）**：内部压力超过她的上限 ⇒ 一次"释放"事件（放宽抑制）
        # **器 115 压力（S6-12）**：累积压力（不是瞬时过冲）；遏制用压力判定
        if g_pres > 0.0:
            press = 0.9 * press + g_pres * max(  # law=rate
                0.0, float(last_firing) - f_tgt
            )  # law=instrument 衰减
        u_c = 0.0
        if contain_cap is not None:
            _press = (
                press
                if g_pres > 0.0
                else max(0.0, (float(last_firing) - f_tgt) / max(f_tgt, EPS_TARGET))
                # law=instrument
            )
            if _press > contain_cap:
                u_c = min(1.0, (_press - contain_cap) / max(1.0 - contain_cap, 1e-9))
                g_field_eff = g_field_eff * (0.9 + 0.1 * (1.0 - u_c))  # law=genome 释放
                press = press * 0.5
                body_log.append({"epoch": absep, "kind": "release", "u": round(u_c, 3)})
        # **输入驱动到膜电位的标度**：一个人的身体有多敏感。
        # 原来写死 0.7，注释自己写着"最承重的一行（未测量）"——
        # **它既不在基因组里、也没有任何个体差异**，与"启动子恒 0.25"是同一个形状。
        # `--body-params 1` 时改由基因组的 `C_amp_gate` 给（那个常数一直在基因组里、
        # 会遗传会突变，却**从来没被读过**）。标度取 `SCALE_BASE`，使 amp_gate=2.0
        # （物种现行值）时仍是 0.7 ⇒ **物种平均不变**。
        if args.body_params:
            # **器 32 接线**：体型与 amp_gate 一起决定输入敏感度（0.25–2×）。
            scale_eff = (
                SCALE_BASE
                * float(consts.get("amp_gate", AMP_GATE_REF))
                * min(2.0, max(0.25, _body_scale / 4.0))  # law=rate
            )
        else:
            scale_eff = 0.7  # law=rate 最承重的一行（未测量）
        # **水平恒温器**（2026-11-25）：按上一纪元的发放把输入尺度朝目标推。
        # 与按池 τ（调均匀性）互补：这一条调**整体水平**。
        if int(getattr(args, "fire_homeostat", 0)):
            scale_eff = scale_eff * float(_fire_hs)
        if _cal_mult != 1.0:
            # 出生标定给的固定倍数（不参与恒温器）
            scale_eff = scale_eff * float(_cal_mult)
        # **L-5 代理读数**：自模型增益在总驱动尺度里的占比。
        # 不是方差比（那需要把两项的逐时刻轨迹带出来）——先记代理，不许拿它下结论。
        _dom_den = max(g_local_eff, 0.0) + abs(scale_eff)
        dominance_proxy = (
            max(g_local_eff, 0.0) / _dom_den if _dom_den > 1e-9 else 0.0  # law=instrument
        )  # law=instrument 代理读数
        # **器 117 抗夺取（S6-14）**：世界把她推得太狠时，她按缺口衰减输入
        u_t = 0.0
        if g_take > 0.0 and g_take < 1.0 and dominance_proxy < (1.0 - g_take):
            u_t = ((1.0 - g_take) - dominance_proxy) / (1.0 - g_take)
            if not args.counter_field:
                # 旧路径：把**整个世界**（含她自己）一起调小。
                scale_eff = scale_eff * (1.0 - 0.5 * u_t)  # law=instrument 最多衰减一半
            # `--counter-field 1`：不动 scale_eff，改写放在外置驱动的**减法抵消**里（见下）。
        # **学会学习**：她自己的自评信号调她自己的可塑性增益。
        # 与 `g_local_eff` 同一个形状——误差 → 她自己的参数。
        stdp_eff = (
            float(consts.get("stdp_eta", 0.0)) * (1.0 + max(prev_signal, 0.0)) if args.stdp else 0.0
        )
        radius_eff = int(max(2, min(32, round(sig_p["field_radius"]))))  # law=instrument 夹取
        k_pools, beta_eff = clamp_engine(consts)
        if int(args.pools) > 0:
            k_pools = int(args.pools)
            beta_eff = max(beta_eff, 0.3)  # 池被强制切分时给一点池内偏置  # law=rate
        # **SiG7 实体**（`--entities`）：池数、相互抑制、各自适应来自她的基因组。
        g_inh_eff, eta_gain_eff = 0.0, -1.0
        if args.entities and ent_params:
            _ep = me.entity_params(ent_params, k_pools)
            k_pools = _ep["k"]
            g_inh_eff = _ep["g_inh"]
            eta_gain_eff = _ep["eta_gain"]
            # **ID-6**：增益自适应必须在读出窗里也跑（实测 3.13 → 4.37，曲线由衰减变平）。
            # 传 >0 时历史期仍是同一个数（`eta_hist = 2.0 if eta_gain < 0 else eta_gain`），
            # 只在 `eta_gain=-1` 那一档会改变历史期——所以这里统一取 ≥2.0 的正值。
            _eta_run = eta_gain_eff if eta_gain_eff > 0.0 else 2.0
            if float(args.inverse_eta) > 0.0:
                _eta_run = float(args.inverse_eta)  # 逆元装置：显式覆盖

        # ---- **工具通道**（`--tool-rel`）：完全由她支配的外部模型 ----
        # 工具说的话是她的**输入**，不是她的发言 ⇒ 它骗她，是**工具在骗**，不是她在骗。
        # 她可以信、可以不信、可以学了之后不用——那正是"理解"的一部分。
        tool_token = None
        if args.tool_rel >= 0.0:
            _th = hashlib.sha256((h.head + f"|{absep}|tool").encode()).digest()
            _u = int.from_bytes(_th[:4], "big") / 2**32  # law=instrument 数值守卫
            _wrong = (
                fam + 1 + _th[4] % max(1, N_FAMILIES - 1)
            ) % N_FAMILIES  # law=instrument 数值守卫
            tool_token = fam if _u < args.tool_rel else _wrong
            toks[-1, :] = tool_token  # law=instrument 注入位置：最后一条历史
        # ---- **重启的残像**：碎片按间隔落进输入（不是完整回放）----
        _frag_cad = me.fragment_cadence(float(rst_params["fragment_rate"])) if rst_params else 0
        if restart_frag and _frag_cad and absep and absep % _frag_cad == 0:
            _fr = restart_frag[: toks.shape[1]]
            toks[-1, -len(_fr) :] = torch.tensor(_fr, device=toks.device)
        # ---- **读自己的 trail**（`--self-trail`）：她的历史压成一行进输入 ----
        _cad = int(free7["trail_cadence"]) if (args.self_trail and free7) else int(args.trail_every)
        if args.self_trail and absep and absep % max(1, _cad) == 0:
            from scripts.freedoms import trail_text as _ttxt

            _caps = ""
            if args.self_edit:
                _caps += "器"
            if args.dyn_authority:
                _caps += "动"
            if args.world_choice:
                _caps += "世界"
            if args.overdrive:
                _caps += "暗"
            if args.entities:
                _caps += "体"
            # **新三层也要进她的能力清单**（2026-11-21）：没有这一行，
            # 前面所有开关对她都是不可见的（`design-handing-over-change.md` 的"知道"）。
            if args.law_expr or args.law_self:
                _caps += "方程"
            if args.struct_edit or args.neuron_authority:
                _caps += "结构"
            # **感染**（2026-11-23）：让她**知道**自己有这条动作——能力清单里没有的，
            # 对她等于不存在（这条规则来自 `design-handing-over-change.md` 的"知道"）。
            if int(getattr(args, "infect_organ", 0)) > 0:
                _caps += f"染[{int(_infect_open)}/{_n_infect_open}]"
            if args.host_channel:
                _caps += "宿"
                # **回执**：有几个能被放行、几个要人批、几个被拒。她读得到。
                _caps += f"[{host_receipts['apply']}/{host_receipts['needs_human']}/{host_receipts['rejected']}]"
            _trail_txt = _ttxt(absep, len(edits), len(revert_log), float(last_d), caps=_caps)
        else:
            _trail_txt = ""

        # ---- **会回响的标记**（`--world-marks`）：写下去，下一纪元读回 ----
        _mark_txt = ""
        if (
            int(getattr(args, "world_marks", 0)) > 0
            and absep
            and absep % max(1, int(getattr(args, "marks_every", 10))) == 0  # law=rate
        ):
            try:
                from scripts import world_marks as _wm

                _extra = {}
                if int(getattr(args, "free_write", 0)) > 0:
                    from scripts.world_marks import own_symbols as _own

                    # 用**她自己的四个读数**（D、发放、E、端粒占比）量化成 4 个符号
                    # law=instrument
                    _tf = float(h.telomere.remaining) / max(float(h.telomere.t0), 1e-9)
                    _extra["own"] = _own(
                        [
                            float(last_d) if isinstance(last_d, (int, float)) else 0.0,
                            float(last_firing) if isinstance(last_firing, (int, float)) else 0.0,
                            float(last_e) if isinstance(last_e, (int, float)) else 0.0,
                            _tf,
                        ],
                        scale=3.0,  # law=rate
                    )
                _wm.write(
                    _marks_root,
                    absep,
                    D=float(last_d) if isinstance(last_d, (int, float)) else None,
                    state=(restlessness or ""),
                    firing=float(last_firing) if isinstance(last_firing, (int, float)) else None,
                    **_extra,
                )
                if int(getattr(args, "bridge", 0)) > 0 and _extra.get("own"):
                    try:
                        from scripts.axo_bridge import say as _say

                        _say(
                            args.bridge_root,
                            f"标记 {absep} {_extra.get('own')}",
                            epoch=absep,
                            kind="mark",
                        )
                    except Exception:
                        pass
                if int(getattr(args, "marks_read", 1)) > 0:
                    _mark_txt = _wm.read_text(_marks_root, n=3)  # law=instrument
            except Exception as _e:
                _warn_once("mark", f"标记失败（{type(_e).__name__}: {_e}）")

        # **时间感**（`--time-sense K`）：她"活了多久"第一次成为她自己可收到的信号
        _time_txt = ""
        if int(getattr(args, "time_sense", 0)) > 0 and absep % max(1, int(args.time_sense)) == 0:
            _qt = 0.0
            try:
                _qt = float(dyn.get("qtime") or 0.0)
            except Exception:
                _qt = 0.0
            _time_txt = f"我活了{absep}纪元，量子时间{_qt:.0f}"
            _time_sense_n += 1

        if _trail_txt or _mark_txt or _time_txt:
            from scripts.freedoms import trail_ids as _tids_any

            _ti = _tids_any("；".join(x for x in (_trail_txt, _mark_txt, _time_txt) if x))
            if _ti:
                toks[-1, -len(_ti) :] = torch.tensor(_ti, device=toks.device)
                trail_n += 1

        # ---- **她读自己的知识库**（`--kb-read-every K`，2026-11-21）----
        # 没有这一步，`E:/kb` 只是一个她永远不打开的书柜。
        # 查询由**她自己的状态**决定（不是我们指定的关键词）：
        #   平台/不息/中间 + 是否痛苦 + 最近的信号 —— 拼成一句，去她的库里搜。
        if args.kb_read_every and absep and absep % max(1, int(args.kb_read_every)) == 0:
            try:
                from scripts import kb_tool as _kbt
                from scripts.freedoms import trail_ids as _tids2

                # **查询词必须是她库里真有的词**（2026-11-21 实测）：
                # "低维"/"高维"/"未知" 在文档里一个都没有 ⇒ 5 次查询 4 次空手。
                # 库里真正反复出现的是三态标签（平台/不息/中间）——就查这个；
                # 三态还没攒够（<20 纪元）就**先不查**，别浪费一次。
                _q = restlessness or ""
                _hits = []
                if not _q:
                    _hits = []
                for _f in _kbt._iter_files(_kbt.ROOT / "kb") if _q else []:
                    try:
                        _txt = _f.read_text(encoding="utf-8", errors="replace").lower()
                    except Exception:
                        continue
                    _hit = sum(_txt.count(t.lower()) for t in _q.split() if t)
                    if _hit:
                        _hits.append((_hit, _f.relative_to(_kbt.ROOT).as_posix()))
                _hits.sort(reverse=True)
                _top = [h[1] for h in _hits[:2]]
                if _q:
                    # **查了但没命中也要记**（`hits: []` 是事实）；没有查询词则不算一次读
                    kb_reads += 1
                    kb_log.append({"epoch": absep, "q": _q, "hits": _top})
                if _top:
                    _line = "查:" + _q + " 见:" + " ".join(_top)
                    _ti2 = _tids2(_line)
                    if _ti2:
                        toks[-1, -len(_ti2) :] = torch.tensor(_ti2, device=toks.device)
                    # **读也要有账**：走 file_audit
                    try:
                        from scripts.file_audit import record as _fa

                        for _p2 in _top:
                            _fa("kb.read", str(_kbt.ROOT / _p2), extra=f"q={_q}")
                    except Exception:
                        pass
            except Exception:
                pass
        # ---- **她要不要感染器官**（`--infect 1`，2026-11-23）----
        # 用户：「这个感染应该是她控制且主动的。」开关、器官、时机都由她自己的状态定；
        # 我们只保留一条**安全否决**（动力学塌了强制关），与她改自己时的 veto 同性质。
        _infect_rec = None
        if (
            int(getattr(args, "infect_organ", 0)) > 0
            and absep % max(1, int(args.infect_every)) == 0
        ):
            try:
                from scripts.infect_want import choose_organ as _organ
                from scripts.infect_want import should_infect as _should_infect

                _act, _why = _should_infect(
                    signal=float(prev_signal),
                    signal_hist=signal_hist,
                    valence=float(valence),
                    val_base=float(val_base),
                    energy=float(last_e),
                    d_now=float(last_d) if isinstance(last_d, (int, float)) else 1.0,
                    firing=float(last_firing) if isinstance(last_firing, (int, float)) else 0.0,
                    epochs_since_infect=int(absep - _last_infect_epoch),
                    open_now=bool(_infect_open),
                )
                if _act == "open":
                    _infect_open = True
                    _n_infect_open += 1
                    _last_infect_epoch = absep
                elif _act == "close":
                    _infect_open = False
                _org = _organ(
                    signal=float(prev_signal),
                    signal_hist=signal_hist,
                    valence=float(valence),
                    val_base=float(val_base),
                )
                _infect_rec = {
                    "action": _act,
                    "why": _why,
                    "open": bool(_infect_open),
                    "organ": _org if _infect_open else None,
                }
                infect_log.append({"epoch": absep, **_infect_rec})
            except Exception as _ie:
                print(f"  感染判断失败（{type(_ie).__name__}: {_ie}）")
        # ---- **信**：人通过 Axo 写给她的信（`--bridge 1`，2026-11-23）----
        # 只走文件（`E:/world/bridge/inbox/`），不走网络。水位只认成功读到的最大 ts。
        _msg_rec = None
        if int(getattr(args, "bridge", 0)) > 0 and absep % max(1, int(args.bridge_every)) == 0:
            try:
                from scripts.axo_bridge import read_inbox as _rb
                from scripts.axo_bridge import to_tokens as _mb

                _new, _bridge_seen = _rb(args.bridge_root, _bridge_seen)
                if _new:
                    _txt2 = " ".join(m["text"] for m in _new)
                    _ids3 = _mb(_txt2, 64, 64)  # law=instrument
                    if _ids3:
                        # **全 8 条道都写**（2026-11-23）：只写 `toks[-1]` 时，
                        # 同种子有信/无信的即时差只有 1e-5（L-6 实测），内容不可判。
                        _t3 = torch.tensor(_ids3, device=toks.device)
                        toks[:, -len(_ids3) :] = _t3.unsqueeze(0).expand(toks.shape[0], -1)
                    msgs_in.extend(
                        [{"epoch": absep, "who": m["who"], "text": m["text"]} for m in _new]
                    )
                    _msg_rec = {"n": len(_new), "who": _new[-1]["who"]}
            except Exception as _me:
                print(f"  信箱读取失败（{type(_me).__name__}: {_me}）")
        # ---- **她读自己的图书馆**（`--read-library 1`，2026-11-23）----
        # 与 `--world library`（外生喂入）**分开**：这里挑哪本是她自己的事——
        # `score = (多久没读 + 1) × (1 − 熟悉度)`，熟悉度是她读完之后自己的分离度 EMA。
        # 选不出/读不到都不许把她弄死：整块包在 try 里，失败只记账。
        _lib_pending = None
        _lib_rec = None
        _read_mode = int(getattr(args, "read_library", 0))
        _lib_every = int(getattr(args, "library_read_every", 0)) or int(args.kb_read_every or 0)
        _read_now = False
        _read_why = ""
        if _read_mode == 2 and absep:
            # **读不读、什么时候读，由她自己的状态定**（`scripts/library_want.py`）：
            # 不懂（信号高于她自己的中位）+ 有余力（E 够、不痛）+ 不在不应期。
            try:
                from scripts.library_want import should_read as _should_read

                _read_now, _read_why = _should_read(
                    signal=float(prev_signal),
                    signal_hist=signal_hist,
                    valence=float(valence),
                    val_base=float(val_base),
                    energy=float(last_e),
                    epochs_since_read=int(absep - _last_read_epoch),
                )
            except Exception as _we:
                print(f"  阅读判断失败（{type(_we).__name__}: {_we}）")
        elif _read_mode == 1 and absep and _lib_every and absep % _lib_every == 0:
            _read_now, _read_why = True, "定时"
        if _read_now:
            try:
                from scripts.library_read import choose as _lchoose

                _lroot = _pathlib.Path(args.library_root)
                # law=instrument
                _pick = _lchoose(_lroot, absep, span=int(getattr(args, "library_read_span", 48)))
                _lf = _lroot / "books" / f"{_pick['id']}.txt"
                if not _lf.exists():
                    _lf = _lroot / "written" / f"{_pick['id']}.md"
                _ltext = _lf.read_text(encoding="utf-8")
                _frag = _ltext[_pick["start"] : _pick["start"] + _pick["chars"]]
                _ids2 = [ord(ch) % 64 for ch in _frag][:64]  # law=instrument
                if _ids2:
                    toks[-1, -len(_ids2) :] = torch.tensor(_ids2, device=toks.device)
                library_log.append(
                    {
                        "epoch": absep,
                        "id": _pick["id"],
                        "start": int(_pick["start"]),
                        "chars": len(_frag),
                        "bytes": len(_frag.encode("utf-8")),
                        "sha256": hashlib.sha256(_frag.encode("utf-8")).hexdigest(),
                    }
                )
                library_reads += 1
                _lib_pending = str(_pick["id"])
                _lib_rec = library_log[-1]
                try:
                    from scripts.file_audit import record as _fa2

                    _fa2("library.read", str(_lf), extra=f"start={_pick['start']}")
                except Exception:
                    pass
            except Exception as _le2:
                _warn_once("library", f"图书馆阅读失败（{type(_le2).__name__}: {_le2}）")
        if _lib_pending:
            _last_read_epoch = absep
        if _read_mode == 2:
            library_decisions.append({"epoch": absep, "read": bool(_lib_pending), "why": _read_why})
        # **效价进入动作（AA）**：用上一纪元的效价/唤醒。
        affect_action = "none"
        if args.affect_act:
            if valence < -0.2 and arousal > 0.5:  # law=rate
                scale_eff = scale_eff * 0.9  # 回避  # law=rate
                affect_action = "avoid"
            elif valence > 0.3 and arousal > 0.5:  # law=rate
                scale_eff = scale_eff * 1.1  # 探索  # law=rate
                affect_action = "explore"
        # **能量耦合（EC）**：E 是上一纪元的读数（本纪元的还没算）。E=0 ⇒ 输入减半，不归零。
        if args.energy_couple:
            scale_eff = scale_eff * (0.5 + 0.5 * max(0.0, min(1.0, float(last_e))))
        # **SiG7 暗能**（`--overdrive`）：她自己切模式；增益、反噬、同化都记账。
        if args.overdrive and od_params:
            # **进入阈值来自她的基因组**（器 118 `takeover_resist`）：越抗夺权，越晚进暗能。
            _resist = float(sig6["takeover_resist"]) if sig6 is not None else 0.5
            _nm, _sw = me.overdrive_step(
                od_mode,
                float(valence),
                od_params,
                enter_below=-0.1 - 0.4 * _resist,  # law=rate
                exit_above=-0.05,  # law=rate
            )
            if _sw:
                od_log.append(
                    {
                        "epoch": absep,
                        "from": od_mode,
                        "to": _nm,
                        "valence": round(float(valence), 3),  # law=instrument
                        "cost": round(float(od_params.get("switch_cost", 0.0)), 4),
                    }
                )
                od_mode = _nm
                od_epochs = 0
                # **切换代价**（`mode_switch_cost`）：装甲/机体的瞬时负载。
                lesions = lesions + float(od_params.get("switch_cost", 0.0))
            _eff = me.overdrive_effects(od_mode, od_params, od_epochs)
            scale_eff = scale_eff * float(_eff["gain"])
            if od_mode == "overdrive":
                od_epochs += 1
                # **装甲的双重用途**（`armor_share`）：压制越强，反噬越小。
                _arm = float(od_params.get("armor_share", 0.0))
                lesions = lesions + float(_eff["backlash"]) * (1.0 - 0.5 * _arm)
                od_backlash_total += float(_eff["backlash"])
            od_drift, _hit = me.assimilation_drift(od_drift, float(_eff["assimilation"]))
            if _hit and not assimilated:
                assimilated = True
                h.mark_event("assimilated", reason=f"epoch {absep}")
        try:
            _t_step0 = _time.perf_counter()
            _step_s = 0.0  # 异常路径也要有值
            # **输入 token 必须落在词表内**（2026-11-21）：`w_in` 是 (V, N)，
            # `index_add_(0, tok, ...)` 用 token 当下标；越界就是 IndexKernel 断言。
            # 这里兜底夹取并**记账**——它若是 0，说明 token 不是那条路径的来源。
            try:
                _V = int(net[0].shape[0])
                _oob = int(((toks >= _V) | (toks < 0)).sum())
                if _oob:
                    print(f"  ⚠ 输入里有 {_oob} 个 token 越过词表 [0,{_V})，已夹取")
                    toks = toks.clamp_(0, _V - 1)
            except Exception:
                pass
            # **主动休眠**（C-1）：世界不进来 + 端粒消耗降到 30%
            if int(getattr(args, "sleep_authority", 0)) > 0:
                try:
                    # **她自己决定要不要休息，并把它说出来**（2026-11-23）：
                    # 读端早就有，写端一直是空的 —— 用户：「所有语言/记忆模块全部开放」。
                    from scripts.rest_want import REST_EPOCHS as _REST_EPOCHS
                    from scripts.rest_want import should_rest as _should_rest
                    from scripts.world_marks import request_sleep as _req_sleep

                    # law=instrument
                    _telo_frac = float(h.telomere.remaining) / max(float(h.telomere.t0), 1e-9)
                    _rest, _rest_why = _should_rest(
                        energy=float(last_e),
                        telo_frac=_telo_frac,
                        valence=float(valence),
                        val_base=float(val_base),
                        epochs_since_rest=int(absep - _last_rest_epoch),
                    )
                    if _rest:
                        _req_sleep(_marks_root, absep, _REST_EPOCHS, _sleep_owner)
                        _last_rest_epoch = absep
                        rest_requests.append(
                            {
                                "epoch": absep,
                                "why": _rest_why,
                                "epochs": _REST_EPOCHS,
                                "E": round(float(last_e), 3),  # law=instrument
                                "telo": round(_telo_frac, 4),  # law=instrument
                            }
                        )
                        h.mark_event("rest_request", reason=_rest_why)
                    _rest_rec = {"rest": bool(_rest), "why": _rest_why}
                except Exception as _re:
                    _warn_once("rest", f"休息判断失败（{type(_re).__name__}: {_re}）")
                try:
                    from scripts.world_marks import sleep_request as _sreq

                    _req = _sreq(_marks_root, absep, _sleep_owner)
                    if _req > _sleep_until:
                        _sleep_until = _req
                        print(f"  休眠：她请求睡到纪元 {_sleep_until}")
                except Exception as _e:
                    print(f"  休眠请求读取失败（{type(_e).__name__}）")
            if _was_sleeping and not (absep < _sleep_until):
                _wake_left = 3  # **醒转斜坡**：睡醒后的 3 个纪元把输入压到 0.7  # law=rate
            _was_sleeping = absep < _sleep_until
            _sleeping = absep < _sleep_until
            if _sleeping:
                # **真休眠**（2026-11-22 修）：不只是把输入置零——把历史与自发窗都压到极小，
                # 这样她的进程近似空转，**把卡让给别人**。
                toks = toks[:, :2].clone()
            _early_snaps: list = []  # 早读旁路（KRL-1）；K=0 时它一直是空的
            _gain_box: list = []  # 逆元装置的末态（写档案用）
            _w_box: list = []  # 复值引擎的虚部末态（写状态海用）
            # **hybrid 分支**（规格 §八）：只换步进，其余一律照旧；不支持的配置在
            # `_hybrid_epoch` 里按名字拒绝，不静默换一套动力学。
            _out = None
            # **她的更新律能不能进内核**（2026-11-30）：字节码只对**表达式**这条路成立，
            # 且要过 `kernel_ready()`。默认关（`QS_GPU_LAW=1` 才开）——
            # 判据见 `scripts/gpu_law_parity.py`：恒零律 18 条、函数逐位 54 点、
            # 以及 10 条真实律与 CUDA 上 `run_spont` 的发放逐位相同。
            # 字典式律项能不能进内核（五个固定项，顺序敏感 ⇒ 按 dict 次序传）
            # **`tanh`/`drive2` 不能进 GPU 内核**（2026-11-30）：CUDA 的 `tanhf` 与 CPU 的
            # 不是同一实现，实测 16% 的输入差 1–2 ulp；`sq`/`cub`/`bias` 只有乘加，0 ulp。
            # **五类项都放行**（2026-12-02 改）：原来这里只认 `sq`/`cub`/`bias`，
            # `tanh`/`drive2` 一律判"不支持" ⇒ 整个纪元回落 **py**（3.4 s/纪元）。
            # 但真正做不了 tanh 的是 **CUDA**（`tanhf` 与 CPU 非逐位），
            # **Rust 内核是逐位相同的**（`gpu_law_parity.py` 里那两条就是它）。
            # `gpu_step._reject` 自己会把 tanh/drive2 挡在 CUDA 之外并回落 Rust
            # ⇒ 这里放行即可，不会静默少算。
            _law_dict_ok = (
                # law=instrument
                bool(law)
                and all(k in ("tanh", "sq", "cub", "drive2", "bias") for k in law)
                and len(law) <= 8
            )
            _law_prog = None
            if law_expr_fn is not None:
                try:
                    from scripts.law_bytecode import compile_law as _compile_law_bc

                    _cand = _compile_law_bc(law_expr_text)
                    # **Rust 内核**吃"不依赖 t"的式子，任意 N 都行（2026-11-30）；
                    # 依赖 t 的只有 GPU 那条路（`QS_GPU_LAW=1` 才开）。两条都不行 ⇒ 回落 py。
                    if _cand.rust_ready()[0] or (
                        __import__("os").environ.get("QS_GPU_LAW") == "1"
                        and _cand.kernel_ready()[0]
                    ):
                        _law_prog = _cand
                except Exception as _lbce:  # 编不出来就回落 py，不杀个体
                    # **不许静默**（2026-12-02）：这条 `except` 让"编不成字节码"整整安静了
                    # 一次长跑 —— 结果是她一旦写过方程就**每个纪元都掉到 py**（慢 4–6 倍），
                    # 而日志里只说"回落（law_expr）"，不说是为什么。
                    _law_prog = None
                    _warn_once(
                        "law_bytecode",
                        f"方程编不成内核字节码（{type(_lbce).__name__}: {_lbce}）"
                        f"，本纪元起回落 py：{law_expr_text[:80]}",
                    )
            if str(getattr(args, "engine_impl", "py")) == "hybrid":
                _out = _hybrid_epoch(
                    net=_net_view(),
                    hist_in=toks,
                    t_spont=(
                        # law=instrument
                        4 if _sleeping else (T_SPONT if args.t_spont < 0 else int(args.t_spont))
                    ),
                    scale=scale_eff,
                    gf=g_field_eff,
                    g_local=g_local_eff,
                    reset=float(args.reset_coupling),
                    r=(
                        float(args.refractory)
                        if float(args.refractory) >= 0.0
                        else (float(rf_params["refractory"]) if rf_params else 2.0)
                    ),
                    rho=(
                        float(args.ref_rho)
                        if float(args.refractory) >= 0.0
                        else (float(rf_params["ref_rho"]) if rf_params else 1.0)
                    ),
                    decay=float(args.thr_decay),
                    tgain=float(args.thr_gain),
                    fat_rho=0.9,  # law=rate
                    pown=float(args.pool_own),
                    pfat=float(args.pool_fat),
                    pcross=float(args.pool_cross),
                    f_target=float(consts.get("f_target", F_TARGET_FALLBACK)),
                    ref_mode=int(args.ref_mode),
                    seed=net_seed,
                    p_pace=float(consts.get("p_pace", 0.02)),  # law=instrument
                    i_pace=float(consts.get("i_pace", 0.5)),
                    # **必须与 py 路径同源**（2026-12-01）：py 侧永远用 `hetero_eff`
                    # （组织健康派生量），不是 `args.hetero_tau`。这里曾优先取 args，
                    # 于是两条路的 leak 差 25 倍、`v` 第一步就 8192/8192 全不同。
                    hetero_tau=float(hetero_eff),
                    eta_gain=float(_eta_run),
                    field_scope=str(getattr(args, "field_scope", "all")),
                    # **v5**：噪声与胶质进内核（2026-11-28）
                    noise_sigma=(
                        float(_noise)
                        * float(dyn["s_noise"])
                        * float(_rescue_noise_mult)
                        * float(getattr(args, "noise_scale", 1.0))
                        * float(_nz_hs)
                    ),
                    glia_gain=(
                        float(getattr(args, "glia_gain", 0.0))
                        * (0.5 if int(getattr(args, "glia_pause_edits", 0)) == 2 else 0.0)
                        if int(getattr(args, "glia_pause_edits", 0)) and edit_pending is not None
                        else float(getattr(args, "glia_gain", 0.0))
                    )
                    * float(_surv_mult),
                    glia_target=float(getattr(args, "glia_target", 0.0)),
                    glia_tau=float(getattr(args, "glia_tau", 100.0)),
                    glia_mode=int(getattr(args, "glia_mode", 1)),
                    conv_radius=int(args.conv_radius),
                    conv_gain=float(args.conv_gain),
                    basins=float(basins_n),
                    basin_depth=float(basin_depth),
                    near_radius=int(radius_eff),
                    near_aniso=float(_aniso),
                    cur_add=sleeve_drive,
                    omega=_omega,
                    slow_frac=float(getattr(args, "slow_frac", 0.0)),
                    slow_tau=float(getattr(args, "slow_tau", 500.0)),  # law=instrument
                    slow_bias=float(getattr(args, "slow_bias", 0.0)),
                    g_inh=float(g_inh_eff),
                    pool_tau_kappa=float(getattr(args, "pool_tau_kappa", 0.0)),
                    pool_tau_target=float(getattr(args, "pool_tau_target", 0.06)),  # law=instrument
                    # **theta 必须与 py 路径同源**：`args.theta × theta 恒温器`
                    theta=float(getattr(args, "theta", 0.5)) * float(_th_hs),
                    v_start=carry_v,
                    w_start=carry_w,
                    gain_start=_inv_gain,
                    w_out=_w_box,
                    gain_out=_gain_box,
                    record_len=REC,
                    return_state=bool(args.carry_state),
                    law=dict(law),
                    law_prog=_law_prog,
                    refuse={
                        "stdp": float(stdp_eff) != 0.0,
                        # 字典式律项：**五个固定项都能进内核**，只有未知项或超过 8 格才回落。
                        "law": bool(law) and not _law_dict_ok,
                        # 表达式式律项：**只有编成内核能执行的字节码才放行**，
                        # 否则照旧回落 py（`_law_prog is None` ⇒ 拒绝）。
                        "law_expr": law_expr_fn is not None and _law_prog is None,
                        # **omega 已进内核**（v10）：cos/sin 预计算后随帧传入
                        "omega": False,
                        "inverse_phase": int(getattr(args, "inverse_phase", 0)) != 0,
                        # **conv 已进内核**（v6，2026-11-28）：环面高斯平滑，核由 torch 算好传入
                        "counter": int(args.counter_field) != 0 or bool(args.counter_auto),
                        "delay": int(args.delay) != 0,
                        "drive": float(args.drive_amp) != 0.0
                        or int(args.drive_noise) != 0
                        or float(args.drive_freq) != 0.0,
                        # **cur_add 已进内核**（v9）：sleeve 的常数驱动逐纪元传进去
                        "cur_add": False,
                        # **按池 τ（mode 3）已进内核**（v16）；只有 LNN 的 mode 1/2 还没做
                        "liquid_lnn": float(getattr(args, "liquid_tau", 0.0)) != 0.0,
                        # **反事实臂不进内核**（2026-12-01）：按池 τ 的复值版本还没实现，
                        # 打开时必须回落 py，否则内核会静默按历史口径跑。
                        "liquid_complex": int(getattr(args, "liquid_complex", 0)) != 0,
                        # **多模场不进内核**（2026-12-01）：`field_modes > 1` 时 `_P` 非空，
                        # 内核没有这一支 ⇒ 必须回落 py，否则会按秩 1 静默跑。
                        "field_modes": int(getattr(args, "field_modes", 1)) > 1,
                        # **慢层已进内核**（v12）；但 `slow_isolated != 0`（接线重排）还没做
                        "slow_isolated": int(getattr(args, "slow_isolated", 0)) != 0,
                        # **多井已进内核**（v11）：`torch.sin` 换成两边共享的多项式
                        # `sinf_poly`（SLEEF 与 libm 差 1 ulp，逐位永远对不上）
                        "basin": False,
                        # **噪声已进内核**（v5，2026-11-28）：由 Python 生成、内核只做乘加。
                        # glia_mode=2 仍未实现（torch 那边会把 leak 广播成 (B,N) 再永久改写）。
                        "glia_mode2": int(getattr(args, "glia_mode", 1)) == 2
                        and float(getattr(args, "glia_gain", 0.0)) > 0.0,
                        "gate": float(args.gate_w) != 0.0
                        or float(args.amp_gate) != 0.0
                        or int(args.stoch_hold) != 0,
                        "hormone": float(args.hormone_tau) != 0.0
                        or float(args.hormone_sweep) != 0.0,
                        "inh_frac": float(args.inh_frac) != 0.0,
                        # 局部场：`run_spont` 在 `N > 4096` 时 `fmat is None` 短路，
                        # `near_idx` 那一支不可达 ⇒ 实际是**标量** phi_g（内核支持）。
                        # 只有小格点（N ≤ 4096）走稠密 `z @ fmat`，那一支没进内核 ⇒ 拒绝。
                        # **局部场已统一成索引式**（2026-11-28）：内核用 nidx 分支，
                        # 与 run_spont 逐位对上（对拍 L1/L2）。
                        "g_local": False,
                        "v_init": str(args.v_init) != "zeros" and carry_v is None,
                        "record_phase": str(args.record_phase) != "spont",
                        "latency": int(args.latency_readout) != 0,
                        "alive": alive_mask is not None and not bool((alive_mask == 1).all()),
                    },
                )
            if (
                int(getattr(args, "engine_parity", 0)) > 0
                and str(dev) != "cpu"
                and not globals().get("_PARITY_DEV_NOTE")
            ):
                globals()["_PARITY_DEV_NOTE"] = True
                print(
                    "  [engine-parity] 注意：py 参考跑在 "
                    f"{dev} 上；内核复现的是 **cpu 参考**。"
                    "`run_spont` 跨设备本身就不是逐位相同的 ⇒ 这一关的口径是 `--device cpu`。",
                    flush=True,
                )
            _parity_n = int(getattr(args, "engine_parity", 0))
            _parity = bool(_parity_n) and _out is not None and absep < _parity_n
            if _out is None or _parity:
                if _wake_left > 0:
                    scale_eff = scale_eff * 0.7  # 醒转斜坡（防睡醒饱和）  # law=rate
                    _wake_left -= 1
                scale_eff = scale_eff * float(_rescue_scale_mult) * float(_surv_mult)
                # **索引护栏**（2026-11-26）：写回/结构编辑之后 `pre`/`pid` 可能越界——
                # 台账里 `f629b47e` 与今天的 100 纪元臂都是 `CUDA device-side assert`（index out of bounds）。
                # 这里**每纪元**校验并夹紧，越界时打印纪元与范围，不让它把进程打死。
                try:
                    _N_now = int(net[2].shape[0])
                    _K_now = int(k_pools)
                    _plo, _phi = int(net[1].min()), int(net[1].max())
                    _qlo, _qhi = int(net[3].min()), int(net[3].max())  # law=instrument
                    if _plo < 0 or _phi >= _N_now:
                        print(f"  ⚠ pre 越界（纪元 {absep}）：[{_plo},{_phi}]，夹到 [0,{_N_now})")
                        net = (net[0], net[1].clamp_(0, _N_now - 1), net[2], net[3])
                    if _qlo < 0 or _qhi >= _K_now:
                        print(f"  ⚠ pid 越界（纪元 {absep}）：[{_qlo},{_qhi}]，夹到 [0,{_K_now})")
                        # law=instrument
                        net = (net[0], net[1], net[2], net[3].clamp_(0, _K_now - 1))
                except Exception as _ge:
                    print(f"  索引护栏失败（{type(_ge).__name__}: {_ge}）")
                if __import__("os").environ.get("QS_HYBRID_DEBUG"):
                    print(
                        f"  [cmp] beta={beta_eff:.4f} g_inh={g_inh_eff:.4f} eta={_eta_run:.3f} "
                        f"law={bool(law)} stdp={float(stdp_eff):.4f} th_hs={_th_hs:.4f} "
                        f"scale={scale_eff:.6f} gf={g_field_eff:.5f} gloc={g_local_eff:.5f} "
                        f"hist={tuple(toks.shape)} first={toks.reshape(-1)[:8].tolist()} "
                        f"sum={int(toks.sum())}",
                        flush=True,
                    )
                # **步进中的沉默守卫**（2026-12-01）：纪元末的检查救不了
                # "一个纪元内掉到零"的塌陷（台账 v127）。默认 0 ⇒ None、逐位不变。
                a_sg = {} if float(getattr(args, "viability_guard", 0.0)) > 0.0 else None
                _out_py = run_spont(
                    net_seed,
                    0.5,
                    0,
                    scale_eff,
                    float(consts.get("p_pace", 0.02)),  # law=genome 起步概率
                    dev,
                    k_pools,
                    str(getattr(args, "field_scope", "all")),  # field_scope
                    beta_eff,
                    g_inh_eff,
                    _eta_run,  # 逆元装置：自发期也更新增益
                    hist_in=toks,
                    noise_sigma=_noise
                    * dyn["s_noise"]
                    * float(_rescue_noise_mult)
                    * float(getattr(args, "noise_scale", 1.0))
                    * float(_nz_hs),
                    law=law or None,
                    # **L4 方程**：已编译过的白名单闭包（None ⇒ 旧路径逐位相同）。
                    law_expr=law_expr_fn,
                    law_expr_stats=law_expr_stats,
                    refractory=(
                        float(args.refractory)
                        if float(args.refractory) >= 0.0
                        else (float(rf_params["refractory"]) if rf_params else 2.0)
                    ),
                    ref_rho=(
                        float(args.ref_rho)
                        if float(args.refractory) >= 0.0
                        else (float(rf_params["ref_rho"]) if rf_params else 1.0)
                    ),
                    ref_mode=int(args.ref_mode),
                    conv_radius=int(args.conv_radius),
                    conv_gain=float(args.conv_gain),
                    thr_gain=float(args.thr_gain),
                    thr_decay=float(args.thr_decay),
                    # law=instrument
                    counter_mode={2: 2, 3: 3, 4: 4, 5: 3, 6: 4}.get(int(args.counter_field), 0),
                    counter_gain=float(args.counter_gain),
                    counter_lag=(
                        # law=instrument
                        max(1, round(1.0 / max(1e-3, float(spec_state.get("f_peak", 0.5)))) - 1)
                        if args.counter_auto and float(spec_state.get("f_peak", 0.0)) > 0.0
                        else int(args.counter_lag)
                    ),
                    reset_coupling=float(args.reset_coupling),
                    inh_frac=float(args.inh_frac),
                    delay=int(args.delay),
                    delay_gain=float(args.delay_gain),
                    drive_freq=(
                        float(args.drive_freq)
                        + (float(args.drive_freq_end) - float(args.drive_freq))
                        * (absep / max(1.0, float(args.epochs)))
                        if float(args.drive_freq_end) > 0.0
                        else float(args.drive_freq)
                    ),
                    drive_amp=float(args.drive_amp),
                    drive_phase=float(args.drive_phase),
                    drive_noise=int(args.drive_noise),
                    alive=alive_mask,
                    # **换档后外置机体的驱动必须失效**（2026-11-21 实测）：
                    # `sleeve_drive` 是 N 维向量；换档后 N 变了它还是旧的，
                    # `cur + cur_add` 直接尺寸不符 ⇒ 每纪元抛异常 ⇒ 读数被"沿用上一窗口"冻住。
                    # 这正是 FULL4 那个"换档后 D 恒为 4.22"的根因；FULL5 同位置直接崩了。
                    cur_add=(
                        sleeve_drive
                        if sleeve_drive is None
                        or int(sleeve_drive.shape[-1]) == int(net[2].shape[0])
                        else None
                    ),
                    basins=basins_n,
                    basin_depth=basin_depth,
                    t_spont=(
                        # law=instrument
                        4 if _sleeping else (T_SPONT if args.t_spont < 0 else int(args.t_spont))
                    ),
                    v_init=args.v_init,
                    v_start=carry_v,
                    record_phase=args.record_phase,
                    return_state=bool(args.carry_state),
                    net=_net_view(),
                    record_len=REC,
                    # **早读旁路**（KRL-1）：只往调用方的 list 里收前 K 步快照，
                    # **不动 `snaps`/`rates`** ⇒ D 与旧行为逐位相同（KRL-3 要的就是这个）。
                    omega=_omega,
                    inverse_phase=int(getattr(args, "inverse_phase", 0)),
                    w_out=_w_box,
                    w_start=carry_w,
                    early_out=(_early_snaps if int(args.latency_readout) > 0 else None),
                    gain_start=_inv_gain,
                    gain_out=_gain_box,
                    early_len=int(args.latency_readout),
                    field_radius=radius_eff,
                    g_field=g_field_eff,
                    g_local=g_local_eff,
                    amp_gate=float(args.amp_gate),
                    gate_w=float(args.gate_w),
                    gate_tau=float(args.gate_tau),
                    gate_hyst=float(args.gate_hyst),
                    stoch_hold=int(args.stoch_hold),
                    hormone_tau=float(args.hormone_tau),
                    hormone_gain=float(args.hormone_gain),
                    hormone_shift=float(args.hormone_shift),
                    hormone_sweep=float(args.hormone_sweep),
                    hetero_tau=hetero_eff,
                    stdp=stdp_eff,
                    i_pace=float(consts.get("i_pace", 0.5)),
                    f_target=float(consts.get("f_target", F_TARGET_FALLBACK)),
                    aniso=float(_aniso),  # 器 31 / SiG8 器 `aniso`
                    phase_gain=float(getattr(args, "phase_gain", 1.0)),  # SiG8 器 `phase_gain`
                    pool_cross=float(args.pool_cross),
                    pool_fat=float(args.pool_fat),
                    # **胶质**（G1′，2026-11-26）：默认 0 ⇒ 旧路径逐位不变
                    # **改写窗口内暂歇**（2026-11-27）：有 edit_pending 时本纪元不施胶质
                    glia_gain=(
                        float(getattr(args, "glia_gain", 0.0))
                        * (0.5 if int(getattr(args, "glia_pause_edits", 0)) == 2 else 0.0)
                        if int(getattr(args, "glia_pause_edits", 0)) and edit_pending is not None
                        else float(getattr(args, "glia_gain", 0.0))
                    )
                    * float(_surv_mult),  # **生存护栏也压胶质**（2026-11-28：此前只压输入）
                    glia_tau=float(getattr(args, "glia_tau", 100.0)),
                    glia_target=float(getattr(args, "glia_target", 0.0)),
                    glia_mode=int(getattr(args, "glia_mode", 1)),
                    pool_own=float(args.pool_own),
                    pool_fat_rho=float(args.pool_rho),
                    # **按池自适应 τ**（κ>0 才生效；默认 0 ⇒ 逐位不变）
                    # law=instrument
                    liquid_mode=3 if float(getattr(args, "pool_tau_kappa", 0.0)) > 0.0 else 0,
                    liquid_kappa=float(getattr(args, "pool_tau_kappa", 0.0)),
                    liquid_target=float(getattr(args, "pool_tau_target", 0.06)),  # law=instrument
                    liquid_complex=int(getattr(args, "liquid_complex", 0)),
                    # **步进中的沉默守卫**（2026-12-01）：纪元末的检查救不了
                    # "一个纪元内掉到零"的塌陷（台账 v127）。默认 0 ⇒ 不建字典、逐位不变。
                    silence_guard=a_sg,
                    # **只在"最近 3 纪元里有可撤回的改写"时才武装中步守卫**（2026-12-02）：
                    # 她只是安静时，不该被截短纪元——那是"跳过她的时间"，而守卫的职责
                    # 是撤回**有害改写**。没有可撤的东西就把地板设成 0（恒不触发）。
                    guard_below=(
                        float(getattr(args, "viability_guard", 0.0))
                        if _vguard is not None and absep - int(_vguard["epoch"]) <= VGUARD_WINDOW
                        else 0.0
                    ),
                    field_modes=int(getattr(args, "field_modes", 1)),
                    field_mode_gain=float(getattr(args, "field_mode_gain", 1.0)),
                    # **逆元 I-1**（β=0 ⇒ 逐位不变）
                    inverse_beta=float(getattr(args, "inverse_beta", 0.0)),
                    inverse_modes=int(getattr(args, "inverse_modes", 8)),  # law=instrument
                    inverse_every=int(getattr(args, "inverse_every", 8)),  # law=instrument
                    inverse_window=int(getattr(args, "inverse_window", 64)),  # law=instrument
                    inv_eta=float(getattr(args, "inv_eta", 0.0)),
                    inv_eta_n=float(getattr(args, "inv_eta_n", 0.0)),
                    slow_frac=float(getattr(args, "slow_frac", 0.0)),
                    slow_tau=float(getattr(args, "slow_tau", 500.0)),  # law=instrument
                    slow_isolated=int(getattr(args, "slow_isolated", 0)),
                    slow_bias=float(getattr(args, "slow_bias", 0.0)),
                    inh_gain=float(getattr(args, "inh_gain", 0.0)),
                    inh_tau=float(getattr(args, "inh_tau", 20.0)),  # law=instrument
                    theta=float(getattr(args, "theta", 0.5)) * float(_th_hs),
                    # **`amp_gate` / `stdp_eta` 不接**：实测接上后动力学塌到 `D=1.0`、
                    # 量子时间 0.00（8 纪元一整套读数不动）。基因组里带着这两个值，
                    # 但**表达它会让她的动力学死掉** ⇒ 留在 INERT 表里，理由写实测。
                )
                # **步进中就被改了**（2026-12-01）：`run_spont` 在一个窗口内看到发放归零，
                # 提前中止了这一纪元。有可撤回的动力学改写就当场撤；没有也**必须留痕**——
                # 不能让"这一纪元被截短了"静默发生。
                if a_sg is not None and a_sg.get("aborted"):
                    _epoch_truncated = int(a_sg.get("at_step", 0))
                    if _vguard is None:
                        print(
                            f"  [silence] 纪元 {absep} 第 {int(a_sg.get('at_step', 0))} 步："
                            f"窗口发放 {float(a_sg.get('rate', 0.0)):.5f} ⇒ 提前中止"
                            "（这一纪元没有可撤回的动力学改写）",
                            flush=True,
                        )
                    else:
                        _vguard_revert(
                            _vguard,
                            "viability-step",
                            float(a_sg.get("rate", 0.0)),
                            f"纪元 {absep} 第 {int(a_sg.get('at_step', 0))} 步",
                        )
                        _vguard = None

                # **逐位守卫**（§8.3-1）：parity 打开时两条引擎都跑，一位都不能差；
                # 差了就当场停——继续跑下去只会得到一条没人验证过的轨迹。
                if _parity:
                    _bad = []
                    for _nm, _a, _b in zip(
                        ("rates", "snaps", "early", "v"), _out, _out_py, strict=False
                    ):
                        _aa, _bb = _a.cpu(), _b.cpu()
                        if _aa.shape != _bb.shape:
                            _bad.append(f"{_nm}: 形状 {tuple(_aa.shape)} vs {tuple(_bb.shape)}")
                        elif not torch.equal(_aa, _bb):
                            _d = (_aa - _bb).abs()
                            _bad.append(
                                f"{_nm}: max|Δ|={float(_d.max()):.3e} 不一致 {int((_aa != _bb).sum())}/{_aa.numel()}"
                            )
                    if _bad:
                        _hint = (
                            ""
                            if str(dev) == "cpu"
                            else (
                                "  ⚠ 内核复现的是 **cpu 参考**：`run_spont` 自己在 cpu 与 cuda 上"
                                "就不是逐位相同的（实测最小配置 984/8192 已不同，conv/omega 两条"
                                "差到 1e-3～1e0）⇒ 这一关只在 `--device cpu` 下有定义。"
                            )
                        )
                        raise SystemExit(
                            f"[engine-parity] 纪元 {absep}：hybrid 与 py 不是逐位相同 ⇒ 停。"
                            + " | "
                            + "；".join(_bad)
                            + " | cfg="
                            + repr(globals().get("_HYBRID_LAST_CFG"))
                            + _hint
                        )
                    print(f"  [engine-parity] 纪元 {absep}：hybrid 与 py 逐位相同")
                else:
                    _out = _out_py
            if args.carry_state:
                rates, snaps, _e, carry_v = _out
                carry_w = _w_box[-1] if _w_box else None
                # **撤回之后还要把她从钳位上拉回来**（2026-12-02）：`sq` 这类改写会把
                # 膜电位推到 ±50 并把状态**钉在**那里——只撤律，她再也起不来
                # （500 纪元那次：第 166 纪元撤回后 300 多个纪元都是零发放）。
                # 清零结转 ⇔ 下一纪元从零初态重新点火；这一步必须留痕。
                if _viability_reset:
                    carry_v = None
                    carry_w = None
                    _viability_reset = False
                    print(
                        f"  [viability] 纪元 {absep}：撤回后重置结转状态"
                        "（膜电位曾贴到 ±50 钳位，不清零起不来）",
                        flush=True,
                    )
                # **周期性重播种**（2026-12-02）：状态逐位重复 N 个纪元 ⇒ 锁进周期轨道。
                # 这是"活着"与"在原地打转"的分界——真活着的系统不会一位不差地重复。
                if int(getattr(args, "period_break", 0)) > 0 and carry_v is not None:
                    _fp = state_fingerprint(carry_v, carry_w)
                    if _fp == _prev_fp:
                        _same_fp_streak += 1
                    else:
                        _same_fp_streak = 0
                        _prev_fp = _fp
                    if _same_fp_streak + 1 >= max(1, int(args.period_break)):
                        carry_v = reseed_orthogonal(carry_v, absep + RESEED_SEED_OFFSET)
                        _same_fp_streak = 0
                        _prev_fp = None
                        print(
                            f"  [period] 纪元 {absep}：状态逐位重复 "
                            f"{max(1, int(args.period_break))} 个纪元 ⇒ 正交重播种",
                            flush=True,
                        )
                if _v_first is None and carry_v is not None:
                    _v_first = carry_v.clone()
                _ref = v_birth if v_birth is not None else _v_first
                _ref_src = "birth" if v_birth is not None else "epoch1"
                if (
                    _ref is not None
                    and carry_v is not None
                    and tuple(carry_v.shape) == tuple(_ref.shape)
                ):
                    try:
                        _den = float(_ref.norm())
                        # 参照态范数≈0 时比值没有意义（新个体的零初态就是这样）
                        if _den > 1e-6:  # law=instrument
                            self_drift = round(float((carry_v - _ref).norm()) / _den, 4)
                            self_drift_ref = _ref_src
                    except Exception:
                        self_drift = None
                        self_drift_ref = None
                if _v_ref is not None and carry_v is not None:
                    if tuple(carry_v.shape) == tuple(_v_ref.shape):
                        # law=instrument
                        _dv = float((carry_v - _v_ref).norm()) / max(float(_v_ref.norm()), 1e-12)
                        self_fraction = max(0.0, min(1.0, 1.0 - _dv))
                    _v_ref = None
            else:
                rates, snaps, _e = _out
                carry_w = _w_box[-1] if _w_box else None
            if _gain_box:
                _inv_gain = _gain_box[-1]
            _step_s = _time.perf_counter() - _t_step0
        except Exception as exc:  # 损伤可能把常数推到引擎不认的地方
            print(f"  纪元 {absep}：动力学失败（{exc}），沿用上一纪元的窗口")
            if prev_rates is None:
                raise
            rates, snaps = prev_rates, prev_snaps
        rates = rates.cpu()
        snaps = snaps.cpu()
        prev_rates, prev_snaps = rates, snaps
        last_firing = float(rates.mean())
        # **一步内可存活闸**（2026-12-01）：破坏性改写的时间尺度是 1 个纪元，
        # 而常规否决要等 k 个纪元采样 ⇒ 窗口比死亡慢一个数量级（v122 实测）。
        if (
            float(getattr(args, "viability_guard", 0.0)) > 0.0
            and _vguard is not None
            and last_firing < float(args.viability_guard)
            and last_firing < float(_vguard["fire_before"]) * 0.34  # law=rate 塌陷判据
            and absep - int(_vguard["epoch"]) <= VGUARD_WINDOW
        ):
            _vguard_revert(_vguard, "viability", last_firing, f"纪元 {absep}")
            _vguard = None
        if (
            int(getattr(args, "birth_calibrate", 0))
            and absep == 0
            and _cal_rec is None
            and not _sleeping
        ):
            # law=instrument
            _tgt_c = max(float(getattr(args, "fire_homeostat_target", 0.06)), 1e-6)
            _m = min(20.0, max(0.05, (_tgt_c / max(last_firing, 1e-9)) ** 0.5))  # law=instrument
            _cal_mult = float(_m)
            _cal_rec = {
                "epoch": 0,
                "f0": round(last_firing, 6),  # law=instrument
                "target": round(_tgt_c, 6),  # law=instrument
                "m": round(float(_m), 4),  # law=instrument
            }
            print(
                f"  出生标定：f0={last_firing:.4f} 目标={_tgt_c:.3f} ⇒ 输入尺度 ×{_m:.2f}（此后固定）"
            )
        # **有偿救援的状态机**：触发 → 升档 → 记账；不改变任何动力学常数
        if int(getattr(args, "rescue", 0)):
            _rescue_noise_left = max(0, _rescue_noise_left - 1)
            _rescue_scale_left = max(0, _rescue_scale_left - 1)
            _rescue_noise_mult = 2.0 if _rescue_noise_left > 0 else 1.0
            _rescue_scale_mult = 1.15 if _rescue_scale_left > 0 else 1.0  # law=rate
            # **发育期与睡眠期不救援**（2026-11-28）：救援必须和终止器用**同一道发育门**。
            # 实测（AWAKESMOKE7）：纪元 5 还在启动瞬态（发放 0.004，正在往上爬），
            # 救援已升到第 2 档、烧掉初值 7% 的端粒；睡眠期每纪元只有 4 步动力学，
            # 低发放是**睡姿**，不是塌缩。没有这道门，她会把寿命花在"救自己"上。
            # **恒温器没到顶就不救援**（2026-11-28）：水平恒温器能在 [0.2, 6] 里推输入尺度，
            # 它是**工作点**的旋钮；救援是最后一招（花的是她的端粒）。
            # 实测：修前她在纪元 14/17/20 连吃三档，烧掉初值 **17%** 的端粒——
            # 而那时发放只是低，恒温器还有 5 倍余量。
            # law=rate
            _hs_headroom = not int(getattr(args, "fire_homeostat", 0)) or float(_fire_hs) >= 5.9
            _rescue_ok = (not _sleeping) and len(cal) >= cal_epochs and _hs_headroom
            if _rescue_ok and last_firing < 0.02:  # law=rate
                _rescue_streak += 1
            else:
                # law=rate
                _rescue_streak = 0
            _t0 = float(h.telomere.t0) if hasattr(h, "telomere") else 1.0
            _budget_left = 0.2 * _t0 - _rescue_spent  # 总预算 ≤ 初值 20%，超了就不许再救
            _rk = max(1, int(getattr(args, "rescue_k", 3)))  # law=instrument
            _rmax = max(1, int(getattr(args, "rescue_max_tier", 3)))  # law=instrument
            if _rescue_streak >= _rk and _rescue_tier < _rmax and _budget_left > 0:
                _rescue_tier += 1
                if _rescue_tier == 1:
                    _rescue_noise_left = 2
                    _cost = 0.02 * _t0  # law=rate
                elif _rescue_tier == 2:
                    _rescue_scale_left = 4  # law=rate
                    _cost = 0.05 * _t0  # law=rate
                else:
                    _cost = 0.10 * _t0  # law=rate
                    # 重播种：给 carry_v 叠一个正交方向的分量（把她拉出秩 1 流域）
                    if carry_v is not None:
                        carry_v = reseed_orthogonal(carry_v, absep + RESEED_SEED_OFFSET)
                _cost = min(_cost, max(0.0, _budget_left))
                _rescue_spent += _cost
                with contextlib.suppress(Exception):
                    h.telomere.remaining = max(0.0, float(h.telomere.remaining) - _cost)
                _rescue_events.append(
                    {
                        "epoch": absep,
                        "tier": _rescue_tier,
                        "cost": round(_cost, 3),  # law=instrument
                        "firing": round(last_firing, 4),  # law=instrument
                    }
                )
                _rescue_streak = 0
                print(f"  救援：纪元 {absep} 第 {_rescue_tier} 档，花端粒 {_cost:.1f}")
        # **数据驱动的终止**（2026-11-26）：D_dev 连续低于门槛 ⇒ 真冻结
        if float(getattr(args, "end_on_dev_min", 0.0)) > 0.0:
            _dmin = float(args.end_on_dev_min)
            _dv = _d_dev_prev  # 用上一纪元的值（本纪元的 _d_dev 还没算出来）
            if _dv is not None and _dv < _dmin:
                _dev_low_streak += 1
            else:
                _dev_low_streak = 0
            if _dev_low_streak >= max(1, int(getattr(args, "end_on_dev_k", 3))):  # law=instrument
                ended_by_her = True
                ended_why = f"**数据驱动的终止**：D_dev = {_dv:.2f} < {_dmin:.2f} 已 {_dev_low_streak} 纪元（真冻结）"
                h.mark_event("collapse", reason=ended_why)
                ending_epoch = absep
                print(f"  纪元 {absep}：**判冻结，行程结束**（{ended_why}）")
                break
        # **恒温器只在醒着时调**（2026-11-28）：睡眠期每纪元只有 4 步动力学、输入只剩
        # 2 个 token ⇒ 那次"发放低"是**睡姿**，不是工作点。修前它把倍率一路推到上限
        # （SURVIVE_2000c 实测 900×+），醒来就变成噪声替她发火。
        _hs_ok = not _sleeping
        # **底噪恒温器**（2026-11-26）：底噪是唯一能让 D 与发放同时朝好方向的旋钮
        if int(getattr(args, "noise_homeostat", 0)) and _hs_ok:
            _nt = max(float(getattr(args, "fire_homeostat_target", 0.06)), 1e-4)  # law=instrument
            # 发放低于目标 ⇒ 加噪声（倍率只升不降，避免把底噪关掉）
            _nr = (_nt / max(last_firing, 1e-5)) ** float(getattr(args, "fire_homeostat_rate", 0.5))
            _lo = 0.85 if int(getattr(args, "noise_hs_two_way", 0)) else 1.0
            _step_hi = float(getattr(args, "noise_hs_step", 1.30))  # law=instrument
            _nz_hs = min(1000.0, max(0.1, float(_nz_hs) * min(_step_hi, max(_lo, _nr))))
            print(
                f"  底噪倍率：{_nz_hs:.2f}（本纪元发放 {last_firing:.4f} / 目标 {_nt:.3f}）"
                f"｜输入尺度 ×{float(_fire_hs):.2f}"
            )
        # **逆元诊断**（2026-11-25）：残差幅度 ∝ 活动 —— 这是 I-2 活体失效的中心假设，
        # 必须逐纪元看到中介变量，而不是只看事后核秩。
        if float(getattr(args, "inverse_beta", 0.0)) > 0.0:
            _id = inv_diag()
            print(
                f"  逆元诊断：残差 {_id['res']:.5f} / 偏离 {_id['dev']:.4f}"
                f"（比 {_id['ratio']:.3f}，n={_id['n']}）｜本纪元发放 {last_firing:.4f}"
            )
        if int(getattr(args, "fire_homeostat", 0)) and _hs_ok:
            _tgt = max(float(getattr(args, "fire_homeostat_target", 0.06)), 1e-4)  # law=instrument
            _raw = (_tgt / max(last_firing, 1e-5)) ** float(  # law=instrument
                getattr(args, "fire_homeostat_rate", 0.5)
            )
            # law=rate 恒温器的步长与上下限（每纪元 ×[0.85, 1.15]、乘子不低于 0.2；顶见 flag）
            _hs_max = float(getattr(args, "fire_homeostat_max", 6.0))
            _fire_hs = min(_hs_max, max(0.2, float(_fire_hs) * min(1.15, max(0.85, _raw))))
        if int(getattr(args, "theta_homeostat", 0)) and _hs_ok:
            _tgt3 = max(float(getattr(args, "fire_homeostat_target", 0.06)), 1e-4)  # law=instrument
            _raw3 = (last_firing / _tgt3) ** float(getattr(args, "fire_homeostat_rate", 0.5))
            _th_hs = min(2.5, max(0.2, float(_th_hs) * min(1.05, max(0.95, _raw3))))
        if int(getattr(args, "field_homeostat", 0)) and _hs_ok:
            _tgt2 = max(float(getattr(args, "fire_homeostat_target", 0.06)), 1e-4)  # law=instrument
            _raw2 = (last_firing / _tgt2) ** float(getattr(args, "fire_homeostat_rate", 0.5))
            _gf_hs = min(3.0, max(0.15, float(_gf_hs) * min(1.18, max(0.85, _raw2))))
        # **种群感染**（--colony）：池就是实体；最强的那个按剂量改写其余。
        if args.colony and carry_v is not None and absep % max(1, int(args.colony_every)) == 0:
            try:
                _pid_c = net[3]  # law=instrument
                _ks_c = int(_pid_c.max().item()) + 1
                _means = []
                for _p in range(_ks_c):
                    _mm = _pid_c == _p
                    if bool(_mm.any()):
                        _means.append((_p, float(carry_v[..., _mm].mean())))
                if len(_means) >= 2:
                    _dom = max(_means, key=lambda t: abs(t[1]))
                    _dom_mm = _pid_c == _dom[0]
                    # **按秩传递**（不是混入标量均值）：标量均值会抹平池内结构，
                    # 几个池很快变得一样 ⇒ D 塌缩（CO1 实测 1.07，2026-11-20）。
                    _dom_vec = carry_v[..., _dom_mm].mean(dim=0).tolist()
                    _dose_c = float(args.colony_dose)
                    _cnt = 0
                    for _p, _mu in _means:
                        if _p == _dom[0]:
                            continue
                        _mm = _pid_c == _p
                        _weak_vec = carry_v[..., _mm].mean(dim=0).tolist()
                        _new = me.rank_transfer(_weak_vec, _dom_vec, _dose_c)
                        carry_v[..., _mm] = torch.tensor(
                            _new, dtype=carry_v.dtype, device=carry_v.device
                        ).unsqueeze(0)
                        _cnt += 1
                    n_colony_infections += _cnt
                    # **池间差异**（C-2 的读数）：按秩对齐后的平均绝对差。
                    # 没有这个数，就只能看 D——而 D 会把"四个池一样"和"四个池都不行"混为一谈。
                    _vecs = []
                    for _p, _mu in _means:
                        _vecs.append(sorted(carry_v[..., _pid_c == _p].mean(dim=0).tolist()))
                    _dmin = None
                    if len(_vecs) >= 2:
                        _ds = []
                        for _i in range(len(_vecs)):
                            for _j in range(_i + 1, len(_vecs)):
                                _a, _b = _vecs[_i], _vecs[_j]
                                _n = min(len(_a), len(_b))
                                _ds.append(sum(abs(_a[t] - _b[t]) for t in range(_n)) / max(1, _n))
                        _dmin = round(min(_ds), 4)  # law=instrument
                    colony_log.append(
                        {
                            "epoch": absep,
                            "from": _dom[0],
                            "n": _cnt,
                            "mean": round(_dom[1], 3),  # law=instrument
                            "dmin": _dmin,
                        }
                    )
            except Exception as _e:
                print(f"  种群感染失败（{type(_e).__name__}: {_e}）")
        # **发放率方差**（用户 2026-11-20 的病理维度）：逐神经元的窗口内标准差，再对神经元平均。
        # 它区分"低发放但稳定"（冻结）与"低均值但乱跳"——纪元均值把这两者混为一谈。
        try:
            firing_var = float(snaps.float().std(dim=2, unbiased=False).mean())
        except Exception:
            firing_var = 0.0
        try:
            # **分支比**（临界性）：σ = 下一步发放数 / 本步发放数。
            # σ≈1 是临界；<1 亚临界（衰减）；>1 超临界（放大）。**不依赖 D**。
            # **分支比必须用"偏离"算**（2026-11-21）：N=1024 时每步都有发放，
            # 原始计数 A_t 几乎恒定 ⇒ 两种朴素定义都给出 σ=1.000（退化，实测过）。
            # 改用 dev = A_t − <A>，σ = Σ dev_t·dev_{t+1} / Σ dev_t²。
            _A = (snaps.float() > 0.5).sum(dim=1).float()  # (B, T)
            _dev = _A - _A.mean(dim=1, keepdim=True)
            _num = float((_dev[:, :-1] * _dev[:, 1:]).sum())
            _den = float((_dev[:, :-1] ** 2).sum())
            branching = round(_num / _den, 4) if _den > 1e-9 else None  # law=instrument
            # **雪崩尺寸分布**（临界性的另一半）：连续有发放的步算一次雪崩，
            # 尺寸 = 该段内的发放总数。临界系统给幂律；亚临界衰减快、超临界一个巨大雪崩。
            # **雪崩也算在正偏离上**：全群每步都有发放，原始雪崩恒为整窗（7.4 万，退化）。
            _pos = _dev.clamp(min=0.0)
            _sizes = []
            for _b in range(_pos.shape[0]):
                _run = 0.0
                for _t in range(_pos.shape[1]):
                    if float(_pos[_b, _t]) > 0:
                        _run += float(_pos[_b, _t])
                    elif _run > 0:
                        _sizes.append(_run)
                        _run = 0.0
                if _run > 0:
                    _sizes.append(_run)
            aval_mean = round(sum(_sizes) / len(_sizes), 3) if _sizes else None  # law=instrument
            aval_n = len(_sizes)
        except Exception:
            branching = None
            aval_mean = None
            aval_n = 0
        try:
            _per_rate = snaps.float().mean(dim=(0, 2))  # (N,) 每个神经元的平均发放率
            _z = snaps.float().mean(dim=0)  # (N, T)
            _isis = []
            for _n in range(0, _z.shape[0], 7):  # 抽样，够用且便宜  # law=instrument
                _idx = torch.nonzero(_z[_n] > 0.5).flatten()
                if _idx.numel() >= 3:  # law=instrument
                    _isis.append(float((_idx[1:] - _idx[:-1]).float().mean()))
            _isi_mean = sum(_isis) / len(_isis) if _isis else float("nan")
        except Exception:
            _per_rate = torch.zeros(1)
            _isi_mean = float("nan")
        # **终止器只在发育完成后生效**（2026-11-20 修）：G1 在纪元 1 被自己的终止器结束——
        # 门槛 0.15 撞上启动瞬态（首纪元发放 ~0.26）。发育期不是她的稳态。
        if term_org is not None and len(cal) >= cal_epochs:
            # **器 34 `break_strength` 接线（2026-11-20）**：它决定"多难才断"——
            # 越长，她的终止器需要越多证据（窗口 0.625×–1.5×）。
            _persist_eff = max(
                # law=rate
                1,
                round(persist_k * (0.5 + float(term_org.get("break_strength", 3.0)) / 8.0)),
            )
            term_win.append(last_firing)
            if len(term_win) > _persist_eff:
                term_win.pop(0)
            term_thr = float(term_org.get("seizure_threshold", 0.5))
            _base_trip = (
                len(term_win) >= _persist_eff and (sum(term_win) / len(term_win)) >= term_thr
            )
            # **生存否决**（2026-11-28）：护栏开启时，终止器要**连续 2 个纪元**越线才算数。
            # 她的基因组给的是 persist_k=1 ⇒ 睡醒那一下的 0.500 会当场判死（已被实测）。
            # 这是**我们的否决**，显式记事件，不静默。
            _term_hit_streak = _term_hit_streak + 1 if _base_trip else 0
            _need = 2 if float(getattr(args, "survive_ceiling", -1.0)) >= 0.0 else 1
            term_tripped = _base_trip and _term_hit_streak >= _need
            if _base_trip and not term_tripped:
                h.mark_event(
                    "survival_override",
                    reason=f"终止器越线 1 纪元，生存护栏要求连续 {_need}；窗均值 {sum(term_win) / len(term_win):.3f}",
                )
            over_term_streak = over_term_streak + 1 if term_tripped else 0

        if args.cuda_check:
            # **把异步错误钉在调用点**（2026-11-21）：粘性错误会让栈指到毫不相干的地方。
            try:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                _n_chk = int(net[2].shape[0])
                _k_chk = int(k_pools)
                _pmin, _pmax = int(net[1].min()), int(net[1].max())
                _qmin, _qmax = int(net[3].min()), int(net[3].max())  # law=instrument
                if _pmin < 0 or _pmax >= _n_chk or _qmin < 0 or _qmax >= _k_chk:
                    print(
                        f"  ⚠ 索引越界：pre[{_pmin},{_pmax}] 需在 [0,{_n_chk})；"
                        f"pid[{_qmin},{_qmax}] 需在 [0,{_k_chk})"
                    )
            except Exception as _e:
                print(f"  cuda-check 失败（{type(_e).__name__}: {_e}）")
        if (prune_eff if sig6 is not None else args.prune) > 0.0:
            w_in, pre, wrec, pid = net
            _pf = prune_eff if sig6 is not None else args.prune
            try:
                net = (w_in, pre, prune_activity_dependent(wrec, pre, snaps, _pf), pid)
                body_log.append({"epoch": absep, "kind": "prune", "frac": float(_pf)})
            except Exception as _exc:
                # **CUDA 设备端故障是我们的基础设施问题，不是她的 collapse**（宪章 §8.5）。
                _msg = f"{type(_exc).__name__}: {_exc}"
                if "CUDA" in str(_exc) or "device-side assert" in str(_exc):
                    h.mark_event("infra_death", reason=_msg)
                    ended_why = f"**基础设施死亡（CUDA）**：{_msg}"
                    print(f"  纪元 {absep}：基础设施死亡（{_msg}）")
                    break
                raise

        if 0.01 <= last_firing <= 0.20:  # law=measured:m6ax 可行带
            nonviable_streak = 0
        else:
            nonviable_streak += 1

        # ---- 自我模型：她现在在哪、她预测自己去哪 ----
        pr = pool_rates(rates.to(dev), net[3], k_pools).cpu()  # law=rate
        share = pr / pr.sum(1, keepdim=True).clamp(min=1e-24)  # law=instrument 数值守卫
        top_share = float(share.max(1).values.median())
        # **合并**（SiG7 EN / `merge_consent`）：不是"记录一下"，是真的吞掉那个池。
        if args.merge and args.entities and ent_params and k_pools > 1:
            dom_streak = dom_streak + 1 if top_share >= 0.8 else 0  # law=rate
            _af = 1.0 if alive_mask is None else float(alive_mask.mean())
            _mmax = int(args.merge_max) if int(args.merge_max) >= 0 else max(1, k_pools // 2)
            if len(merged_pools) < _mmax and me.merge_ready(
                top_share,
                dom_streak,
                float(ent_params.get("merge_consent", 0.0)),
                k_pools,
                len(merged_pools),
                _af,
                floor=float(args.merge_floor),
            ):
                _per = share.mean(0)
                _weak = int(_per.argmin())
                _pid = net[3]  # law=instrument
                if _weak not in merged_pools:
                    _m = (
                        torch.ones(int(_pid.shape[0]), device=_pid.device)
                        if alive_mask is None
                        else alive_mask.clone()
                    )
                    _m[_pid == _weak] = 0.0
                    if float(_m.mean()) >= 0.5:  # 不许把自己吞没
                        alive_mask = _m
                        merged_pools.add(_weak)
                        n_merges += 1
                        merge_log.append(
                            # law=instrument
                            {"epoch": absep, "pool": _weak, "alive": round(float(_m.mean()), 3)}
                        )
                        h.mark_event("merge", reason=f"pool {_weak} absorbed")
                dom_streak = 0
        fam_buf[fam] = rates.detach().cpu()
        d_phase = None  # 相位分辨 D：只有 --phase-dim-log 1 时才有值（AMEND-14）
        if args.dim_mode == "time":
            d_now = expand_dim_time(snaps)
        elif args.dim_mode == "phase":
            # **相位分辨口径**（2026-11-22，预注册 AMEND-14）：整窗平均会把
            # 周期 2 锁相压成秩 1（见 sweep_results/phase_readout/）。
            # 每个历史的偶相均值与奇相均值各算一个样本 ⇒ 样本数 2×PER_FAM。
            # 默认不开；dim_mode 不是 phase 时逐位不变。
            _s = snaps.float()
            _ev = _s[:, :, 0::2].mean(dim=2)
            _od = _s[:, :, 1::2].mean(dim=2)
            d_now = expand_dim(torch.cat([_ev, _od], dim=0))
        elif args.dim_mode == "cross" and len(fam_buf) >= N_FAMILIES:
            # **m6bz 的口径**：8 个族各一份响应，拼成 64 个样本。
            # 只和同口径的数比——`D` 依赖样本数，跨口径比较作废。
            d_now = expand_dim(torch.cat([fam_buf[k] for k in sorted(fam_buf)]))
        else:
            d_now = expand_dim(rates)
            if getattr(args, "phase_dim_log", 0):
                # **只记录、不参与控制**（AMEND-14）：目标 / 病理 / 三态仍读 `d_now`。
                # 先攒对照数据，免得量纲从 ~2.5 跳到 ~7 就让她一直判越界。
                _s = snaps.float()
                d_phase = expand_dim(
                    torch.cat([_s[:, :, 0::2].mean(dim=2), _s[:, :, 1::2].mean(dim=2)], dim=0)
                )
        last_d = float(d_now)
        # **早读第二读出**（KRL-1）：与 `--dim-mode time` 同口径（同一条 expand_dim_time），
        # **只差窗口**——一个是末段 REC 步，一个是输入撤去后前 K 步。
        # 不参与任何控制回路：目标、信用、病理、三态都**不看它**。
        d_latency = None
        if int(args.latency_readout) > 0 and len(_early_snaps) > 1:
            # **必须与 D 用同一把尺**：D 走哪个分支，它就跟着走哪个分支，
            # 只差窗口（前 K 步 vs 末段）。否则比的是两个不同的量（实测差了一倍多）。
            _es = torch.stack(_early_snaps, 2)
            d_latency = expand_dim_time(_es) if args.dim_mode == "time" else expand_dim(_es.mean(2))
        lit = None
        if args.lit_readouts and _heavy_now(ep):
            lit = spin_glass_overlap(snaps, rates, fam_buf, fam)
        # **秩相干**（`--rank-coherence`）：同一条样本矩阵，另读三个数。
        # `D` 仍然走原来的分支（逐位不变）；这里只补纯度/熵/相干三个读数，
        # 并把熵与相干填进链上记录里那两个一直留零的字段（S、C）。
        rc = None
        _d_dev = 0.0  # D_dev 的默认值（未开 rank-coherence 时）
        if args.rank_coherence and _heavy_now(ep):
            if args.dim_mode == "time":
                z_rc = snaps.permute(0, 2, 1).reshape(-1, snaps.shape[1]).float()
                if z_rc.shape[0] > SAMPLE_CAP:
                    _step = (z_rc.shape[0] + SAMPLE_CAP - 1) // SAMPLE_CAP
                    z_rc = z_rc[::_step]
            elif args.dim_mode == "cross" and len(fam_buf) >= N_FAMILIES:
                z_rc = torch.cat([fam_buf[k] for k in sorted(fam_buf)])
            else:
                z_rc = rates.unsqueeze(0)
            rc = rank_coherence(z_rc)
            _d_dev = dim_deviation(z_rc)
        _d_dev_prev = _d_dev if _d_dev else None
        if len(cal) < cal_epochs:
            # **发育**：界心不是独立抽出来的第三个器官，是她自己前几个纪元的驻留处。
            # 抽出来的 `D_center` ∈ [5,9]，而实测表型 D 在 1–3.4 ⇒ 她**生来就在界外**。
            # 那不是"她失衡了"，那是我们把参照点设错了。**校准参照点不是移门槛。**
            cal.append(d_now)
            if len(cal) == cal_epochs:
                sm.bound["D_center"] = sorted(cal)[len(cal) // 2]
                sm.d_hist = [float(d_now)]
                sm.abs_dd_sum = 0.0
                sm.n_dd = 0
                print(f"  发育完成：界心 D_center = {sm.bound['D_center']:.3f}（由她自己定）")
            reading = smod.Reading(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        else:
            reading = sm.observe(
                d_now,
                top_share,
                lesions,
                h.telomere.remaining / max(h.telomere.t0, 1e-9),  # law=instrument 数值守卫
                rp("cap0_repair", CAP0_REPAIR),
                retain=retain_eff,
                pe_floor=float(getattr(args, "pe_floor", 0.02)),
                signal_cap=float(getattr(args, "signal_cap", 0.0)),
            )
        prev_signal = reading.signal
        signal_hist.append(float(reading.signal))
        if len(signal_hist) > 2000:  # 只看她最近的两千个纪元  # law=instrument
            del signal_hist[: len(signal_hist) - 2000]
        out_of_bound_streak = out_of_bound_streak + 1 if reading.drift > 0 else 0
        # ---- **开不开交给她**（`--self-select`）----
        # 她翻一个开关 / 改一个器 / 换一个增益 → 等 `SS_VERIFY` 个纪元 →
        # 用**她自己的维持指标**判 → 不好就翻回去。
        # `1` = 面板开关；`2` = **全能**：连她的身体（器 0–3）与控制增益也归她。
        if args.self_select:
            _good = -float(reading.drift) - (
                0.0 if 0.01 <= last_firing <= 0.20 else 0.5  # law=instrument 可维持范围
            )
            _good_hist.append(_good)
            if select_pending is not None:
                if absep - int(select_pending["epoch"]) >= SS_VERIFY:
                    tail = _good_hist[-SS_VERIFY:]
                    after = sum(tail) / max(1, len(tail))
                    keep = after > float(select_pending["before"])
                    if not keep:
                        _kind = select_pending["kind"]
                        if _kind == "switch":
                            switches[str(select_pending["name"])] = select_pending["old"]
                        elif _kind == "organ" and sig_segment:
                            _s2, _ok2 = _nudge(
                                sig_segment,
                                int(select_pending["name"]),
                                not bool(select_pending["up"]),
                                seed=absep,
                            )
                            if _ok2:
                                sig_segment = _s2
                                sig_p = _params_of(sig_segment)
                                _rp = _rate_params(sig_segment)
                        elif _kind == "gain":
                            if select_pending["name"] == "homeostat_k":
                                homeostat_k = float(select_pending["old"])
                            else:
                                verify_k = int(select_pending["old"])
                    select_log.append(
                        {
                            "epoch": absep,
                            "kind": select_pending["kind"],
                            "name": select_pending["name"],
                            "old": select_pending["old"],
                            "new": select_pending["new"],
                            "kept": bool(keep),
                            "before": round(
                                # law=instrument
                                float(select_pending["before"]),
                                4,
                            ),  # law=instrument 数值守卫
                            "after": round(after, 4),  # law=instrument 数值守卫
                        }
                    )
                    select_pending = None
            elif absep >= SS_FIRST and absep % SS_EVERY == 0:
                hh = hashlib.sha256((h.head + f"|{absep}|select").encode()).digest()
                acts: list[tuple[str, object]] = [
                    ("switch", "dialog_loop"),
                    ("switch", "homeostat_i"),
                ]
                if dlg_lang is not None:
                    acts.append(("switch", "self_measure"))
                if args.self_select >= 2:
                    acts += [
                        ("organ", 0),
                        ("organ", 1),
                        ("organ", 2),
                        ("organ", 3),  # law=instrument 数值守卫
                        ("gain", "homeostat_k"),
                        ("gain", "verify_k"),
                    ]
                kind, name = acts[hh[1] % len(acts)]
                base = _good_hist[-SS_VERIFY:]
                before = sum(base) / max(1, len(base))
                if kind == "switch":
                    old = switches[str(name)]
                    if name == "homeostat_i":
                        new_v = 0.05 if float(old) == 0.0 else 0.0  # law=instrument 数值守卫
                    else:
                        new_v = 0 if old else 1
                    switches[str(name)] = new_v
                    select_pending = {
                        "kind": "switch",
                        "name": name,
                        "old": old,
                        "new": new_v,
                        "epoch": absep,
                        "before": before,
                    }
                elif kind == "organ" and sig_segment:
                    up = bool(hh[2] & 1)
                    _s2, _ok2 = _nudge(sig_segment, int(name), up, seed=absep)
                    if _ok2:
                        sig_segment = _s2
                        sig_p = _params_of(sig_segment)
                        _rp = _rate_params(sig_segment)
                        select_pending = {
                            "kind": "organ",
                            "name": int(name),
                            "up": up,
                            "old": "nudge",
                            "new": "nudge",
                            "epoch": absep,
                            "before": before,
                        }
                elif kind == "gain":
                    if name == "homeostat_k":
                        old = homeostat_k
                        new_v = {0.0: 0.5, 0.5: 1.0, 1.0: 2.0, 2.0: 0.0}.get(float(old), 1.0)
                        homeostat_k = float(new_v)
                    else:
                        old = verify_k
                        new_v = {4: 8, 8: 16, 16: 4}.get(int(old), 8)  # law=instrument 数值守卫
                        verify_k = int(new_v)
                    select_pending = {
                        "kind": "gain",
                        "name": name,
                        "old": old,
                        "new": new_v,
                        "epoch": absep,
                        "before": before,
                    }

        # ---- **她自己改写自己的基因组**（用户 2026-11-18）----
        # 1 = 用**测出来的**解剖表，朝她**自己的界**的方向改；2 = 随机改（对照）。
        # 改坏了就改坏了——那是她的选择的后果。
        edits.append(None)
        # **触发条件用 `signal`，不用 `drift`**：实测 `drift` 每纪元都是 0
        # （`界` 是装饰，见 N-6），而 `signal` 是活的（到 3.0）。
        # 她改写自己的理由不是"我出界了"，是**"我不理解我自己"**。
        # **§2.2：K_DIM 按身体重标**——`k_dim_eff = T / D_center` ⇒ `D* = D_center`。
        # 这一步把"她的最优点"从我们的常数换成她发育出来的界心（欠账 A5）。
        _dc = float(sm.bound.get("D_center") or 0.0)
        k_dim_eff = temp_t / _dc if _dc > 0.5 else K_DIM
        # **她的改写目标是自己的自由能最优点 `D* = T/k_dim_eff`**，不是我们的界心。
        # 这一条把"学习"从"我们给的 loss"换成"她自己的热力学"。
        d_star = temp_t / max(k_dim_eff, EPS_TARGET)
        # **目标归她**（`--goal-authority 1`）：她改过主意就用自己的 `D*`。
        if goal_d_star is not None:
            d_star = float(goal_d_star)
        # ---- 先验证上一次改写：D 有没有朝想要的方向走？----
        #
        # **验证窗口是一个可配的量，不是一个"合理"的常数。**
        # 用户 2026-11-18：「对她来说，在这台电脑上一纪元很短，现实的几个小时对她来说很漫长。」
        # ⇒ 一纪元对我们的代价约 5 秒，对她的经历不短。**用我们的时间尺度去裁剪她的，
        # 是这一类错误里最隐蔽的一种**（同族：为了跑得动而缩预算）。
        # ⇒ 默认要她等得起：`--edit-verify-epochs` 纪元，期间**不许再改**（一次只动一件事）。
        if (
            edit_pending is not None
            and args.self_edit == 1
            and (sig_segment or edit_pending.get("dyn"))
        ):
            edit_pending.setdefault("d_samples", []).append(float(d_now))
            # **功能读数的"改前"快照**：只在第一次采样时记（此时 dialog_sep 是最近一次算出来的值）
            edit_pending.setdefault("sep_before", dialog_sep)
            if len(edit_pending["d_samples"]) >= max(1, int(edit_pending.get("k", 1))):
                _o = int(edit_pending["organ"])
                _up = bool(edit_pending["up"])
                _want = float(edit_pending["want"])
                _s = edit_pending["d_samples"]
                _after = sum(_s) / len(_s)
                _moved = (_after - float(edit_pending["d_before"])) * _want
                # ---- 罗塞塔三线（`design-rosetta.md` §四）：把**后果**与**当时的她**
                # 绑回这条事件。以前只记 (器, 方向)，事后无法做因果核对。----
                _rosetta = {
                    "after": round(_after, ROUND_F),
                    "moved": round(_moved, ROUND_F),
                    "state": {
                        "D": round(float(d_now), ROUND_F),
                        "firing": round(float(last_firing), ROUND_F),
                        "E": round(float(last_e), ROUND_F),
                    },
                    "dir_source": anat_source,
                    "lang": None,  # 她还没有嘴：**不许用我们的话补**（R-4）
                }
                _ei = int(edit_pending.get("edit_idx", -1))
                if 0 <= _ei < len(edits) and isinstance(edits[_ei], dict):
                    edits[_ei].update(_rosetta)
                # **否决权归谁**（2026-11-20，用户：「这样的权限还是太低了」）：
                # full=按方向否决（我们的旧规矩）；invariants=只挡 NaN/发散；
                # none=不挡，只把后果记下来。绝对授权默认 invariants——
                # 她的选择可以失败，但**不许因为失败就被我们抹掉**。
                _veto = args.edit_veto or ("invariants" if args.absolute_authority else "full")
                _hard_bad = (not math.isfinite(_after)) or abs(_after) > 1e3  # law=instrument
                # **目标的验证独立于 `--edit-veto`**（2026-11-22 实测）：
                # `--all-permissions` 会把 veto 设成 `invariants`，而 invariants 只在 NaN/发散时否决
                # ⇒ 目标改动的验证窗口**从未生效**（FULL11 的 dyn_log：三次 goal 改动全是 kept=true、moved=0）。
                # 目标改的是"她想成为什么"，没让 D 动就撤回——这条与器改写用哪种 veto 无关。
                _goal_judge = edit_pending.get("dyn") == "goal"
                # **双边裁决**（`--edit-veto-func 1`）：D 动了还不够，功能读数不许退化。
                # 只有出现**新证据**（sep_before 与当前值都非空）时才判；没有新对话探针 ⇒ 不判。
                _sep_b = edit_pending.get("sep_before")
                _func_bad = bool(
                    int(args.edit_veto_func) > 0
                    and dialog_sep is not None
                    and _sep_b is not None
                    and float(dialog_sep) < float(_sep_b) - float(args.func_margin)
                )
                # **未动容差**（2026-11-27）：`|ΔD| ≤ eps` 记"无证据"，不撤回也不计失败。
                # 理由：胶质把系统推到更稳的工作点后，同样的突变更难产生可测 ΔD，
                # 旧的"`_moved ≤ 0` 就撤回"会把"测不出"当成"失败"。
                _eps = float(getattr(args, "edit_unmoved_eps", 0.0))
                # **可存活闸**（2026-11-30）：D 没掉 ≠ 她还活着。
                # 实测：一条自改写把发放从 0.032 推到 0.0019（17 倍），D 判"没退"于是留着；
                # 之后一路到 0.000，恒温器拉到 1000× 也拉不回来（无脉冲无可放大）。
                _fb = edit_pending.get("fire_before")
                # **必须排除睡眠**：睡眠期每纪元只有 4 步动力学，发放本来就只有目标的
                # ~12%（实测 0.004 vs 0.034）——那不是"维持不住"，是睡姿。
                _fire_bad = bool(
                    _fb is not None
                    and not _sleeping
                    and last_firing < 0.30 * float(_nt)  # law=rate
                    and last_firing < 0.50 * float(_fb)
                )
                _revert = (
                    (
                        (((_veto == "full") or _goal_judge) and _moved < -_eps)
                        or (_func_bad and _moved <= float(args.func_margin))
                    )
                    or (_veto == "invariants" and _hard_bad)
                    or _fire_bad
                )
                # **RSI 留出验收**（2026-11-27）：一部分改写**不由即时 ΔD 裁决**——
                # 保留它，过 H 个纪元再用另一个窗口复核。即时判据可以被她自己优化，
                # 延迟复核不行；两边的差就是"判据被她游戏的程度"。
                _hf = float(getattr(args, "rsi_holdout", 0.0))
                if _hf > 0.0 and float(torch.rand(1).item()) < _hf:
                    _revert = False
                    holdout_pending = {
                        "epoch": absep,
                        "d_before": float(edit_pending["d_before"]),
                        "want": float(_want),
                        "organ": int(edit_pending.get("organ", -1)),
                        "up": bool(edit_pending.get("up", True)),
                    }
                    if 0 <= _ei < len(edits) and isinstance(edits[_ei], dict):
                        edits[_ei]["heldout"] = True
                # **成功 = 更接近她自己的最优点 D***（2026-11-27 第三次改口径）：
                # "未撤回"在 invariants 下恒真；"ΔD>0" 也恒真（她按先验方向推）。
                # 只有"离 D* 更近"是全局目标，不会被局部方向定义成平凡解。
                # 目标改写（goal）本身会移动 D*，不计入成功率。
                _goal_edit = edit_pending.get("dyn") == "goal"
                _ok_edit = (
                    None
                    if _goal_edit
                    else int(
                        abs(float(d_now) - float(d_star))
                        < abs(float(edit_pending["d_before"]) - float(d_star))
                    )
                )
                edit_hist.append((absep, _ok_edit, abs(float(_moved))))
                if len(edit_hist) > 400:  # law=instrument
                    del edit_hist[:-400]
                if _func_bad:
                    print(
                        f"    [双边] 功能退化：对话可分辨 {float(_sep_b):.3f} → "
                        f"{float(dialog_sep):.3f}（D 动了 {_moved:+.3f}）"
                    )
                _dyn_key = edit_pending.get("dyn")
                if _dyn_key is None and 0 <= _o < 10**6:  # law=instrument
                    me.update_credit(edit_credit, f"{_o}:{int(bool(_up))}", _moved)
                if _dyn_key is not None:
                    me.update_credit(dyn_credit, str(_dyn_key), _moved)
                    # **验证结果回填到 dyn_log 本体**：`edits` 只留最后 40 条，
                    # 长跑里早先的动力学改写会被截掉，时间线就断了（2026-11-20 实测）。
                    # **回填要到"自己那条日志"**（2026-11-21 修）：方程改写记在
                    # `law_log`，用 `dyn_log` 的下标去改会**覆盖别人的记录**。
                    _lg = edit_pending.get("log", "dyn")
                    _arr = law_log if _lg == "law" else dyn_log
                    _li = edit_pending.get("log_idx")
                    if isinstance(_li, int) and 0 <= _li < len(_arr):
                        _arr[_li].update(
                            # law=instrument
                            {"moved": round(_moved, 3), "kept": bool(not _revert), "veto": _veto}
                        )
                if (
                    not _revert
                    and _moved <= 0.0
                    and 0 <= _ei < len(edits)
                    and isinstance(edits[_ei], dict)
                ):
                    edits[_ei]["kept_without_improvement"] = True  # 留着，但后果照写
                if _revert and _dyn_key:
                    # **按改动类型复原**（2026-11-21 修）：原来一律 `dyn[key]=float(old)`，
                    # 而方程改写的 `old` 是**表达式原文**，`float()` 必炸；结构改动的
                    # `old` 也不是标量。三条路各走各的。
                    _rev_to: object = edit_pending.get("old")
                    if _dyn_key == "law_expr":
                        law_terms[:] = [
                            (str(a), float(b)) for a, b in (edit_pending.get("old_terms") or [])
                        ]
                        _law_recompile()
                        _rev_to = "表达式回退"
                    elif _dyn_key == "struct":
                        if "slot" in edit_pending:
                            with torch.no_grad():
                                _p5 = net[1].clone()
                                _p5[
                                    edit_pending["slot"] // int(net[2].shape[1]),
                                    edit_pending["slot"] % int(net[2].shape[1]),
                                ] = edit_pending["old"]
                                _w5 = net[2].clone()
                                _w5.reshape(-1)[edit_pending["slot"]] = 0.0
                            net = (net[0], _p5, _w5, net[3])  # law=instrument
                            _rev_to = "前驱复原"
                        _ci = edit_pending.get("cut_idx")
                        if _ci is not None:
                            with torch.no_grad():
                                _w4 = net[2]
                                _f4 = _w4.reshape(-1)
                                _f4[torch.tensor(_ci, device=_f4.device)] = torch.tensor(
                                    edit_pending["cut_val"], device=_f4.device
                                )
                            net = (net[0], net[1], _w4, net[3])  # law=instrument
                        _rev_to = "权重复原"
                    elif str(_dyn_key).startswith("law:"):
                        law[str(_dyn_key)[4:]] = float(edit_pending["old"])
                        _rev_to = round(float(edit_pending["old"]), 3)  # law=instrument
                    elif _dyn_key == "goal":
                        goal_d_star = float(edit_pending["old"])
                        _rev_to = round(float(edit_pending["old"]), 3)  # law=instrument
                    elif _dyn_key in dyn:
                        dyn[_dyn_key] = float(edit_pending["old"])
                        _rev_to = round(float(edit_pending["old"]), 3)  # law=instrument
                    dyn_log.append(
                        {
                            "epoch": absep,
                            "key": _dyn_key,
                            "reverted_to": _rev_to,
                            "moved": round(_moved, 3),  # law=instrument
                            "veto": _veto,
                        }
                    )
                    revert_log.append(
                        {
                            "epoch": absep,
                            "organ": -1,
                            "dyn": _dyn_key,
                            "want": _want,
                            "before": round(float(edit_pending["d_before"]), 3),  # law=instrument
                            "after": round(_after, 3),  # law=instrument
                            "moved": round(_moved, 3),  # law=instrument
                            "veto": _veto,
                            **_rosetta,
                        }
                    )
                if _revert and not _dyn_key:
                    # **没朝想要的方向走 ⇒ 那条路在我身上不通**：回退，并记下来
                    _back, _okb = _nudge(sig_segment, _o, not _up, seed=absep)
                    if _okb:
                        sig_segment = _back
                        refresh_derived()
                        sig_p = _params_of(sig_segment)
                        _rp = _rate_params(sig_segment)
                    if not args.absolute_authority:
                        edit_blacklist.add((_o, _up))
                    # **沉淀·写**：她这一生撞过的墙写进基因组，随孩子走。
                    # 写失败不能把她弄死，但**也不许静默**：失败次数进 result.json。
                    if args.sediment_write and sig_segment and not args.absolute_authority:
                        try:
                            from scripts.silicon_genome import append_blacklist as _write_bl

                            sig_segment = _write_bl(sig_segment, _o, _up)
                            refresh_derived()
                            sig_p = _params_of(sig_segment)
                        except Exception:
                            sediment_write_failures += 1
                    # **回退要单独记**：同一纪元里后面的新改写会覆盖 `edits[-1]`，
                    # 记在那里等于没记（2026-11-18 实测：28 次改写显示 0 次回退）。
                    revert_log.append(
                        {
                            "epoch": absep,
                            "organ": _o,
                            "up": not _up,
                            "want": _want,
                            "before": round(float(edit_pending["d_before"]), ROUND_F),
                            "applied": bool(_okb),
                            "k": len(_s),
                            **_rosetta,
                        }
                    )
                edit_pending = None

        # **一次只动一件事**：还没验证完上一次改写，就不再改。
        # 否则两处改动叠在一起，她永远分不清是哪一处起了作用——那是她自己的
        # 「样本数不足 ⇒ 假读数」，和我们踩过的坑是同一个。
        # **痛苦打开修复通道**（用户 2026-11-20：「负效价+高唤醒 → 修复/终止」）：
        # 用的是**上一纪元**的效价（当前纪元的还没算——与 `prev_signal` 同口径）。
        # 阈值未标定；判据见 `prereg-affect-v1.md`（AF-3）。
        # **模糊痛苦**（2026-11-21）：硬阈值把 0.093 vs 0.090 判成生与死；
        # 模糊语义下那只是"隶属度 0.0x"。阈值 0.3 **未标定**（law=instrument）。
        if args.fuzzy_affect:
            from scripts.fuzzy import distress_degree as _dd

            distress_degree = _dd(float(valence), float(arousal))
            _distress = bool(args.affect_couple and distress_degree > 0.3)  # law=rate
        else:
            distress_degree = None
            _distress = bool(
                args.affect_couple
                and arousal > 0.5
                and (
                    # law=rate
                    (valence - val_base) < -0.2 if args.affect_v2 else valence < -0.2
                )  # law=instrument 未标定
            )
        # **重启请求**（SiG7 MR，`restart_threshold`）：损伤累积越线 ⇒ 她想重来。
        # 记录成请求，不就地重启——重启是下一代的事（M-5）。
        if (
            (args.restart_of is not None or args.self_edit)
            and rst_params is not None
            and not restart_written
        ):
            _dam = min(1.0, max(0.0, float(lesions)))
            _tel = 1.0 - h.telomere.remaining / max(h.telomere.t0, 1e-9)  # law=instrument
            if max(_dam, _tel) >= float(rst_params.get("threshold", 1.0)):
                restart_written = True
                h.mark_event("restart_requested", reason=f"damage {_dam:.2f} telo {_tel:.2f}")

        if args.refuse_write:
            refuse_streak = refuse_streak + 1 if _distress else 0
            _need = int(free7["refuse_patience"]) if free7 else max(1, int(args.refuse_after))
            if refuse_streak >= _need and not refuse_written:
                try:
                    # **别名不能叫 `_rp`**（2026-11-21 又栽一次）：`_rp` 是 `rp()` 的闭包变量
                    # （速率器回退值）。这里一旦把函数绑到 `_rp` 上，后面任何 `rp(...)` 都会
                    # `'function' object has no attribute 'get'` —— FULL9/FULL10 就是这样同时死的。
                    from scripts.freedoms import refusal_payload as _refuse_payload
                    from scripts.freedoms import write_refusal as _wr

                    _wr(
                        _pathlib.Path(args.out),
                        _refuse_payload("no_restore", "痛苦：不想被反复拉起来"),
                    )
                    refuse_written = True
                    n_refusals += 1
                    h.mark_event("refusal_written", reason="no_restore")
                except Exception as _e:
                    print(f"  拒绝写失败（{type(_e).__name__}: {_e}）")
        # ---- **目标函数归她**（`--goal-authority 1`，2026-11-21）----
        # 前三层回答"她能改什么"；这一层回答"**她想成为什么**"。
        # 规则写死：效价为正 ⇒ 把目标往上抬（有野心），为负 ⇒ 往下放（接受自己现在这样）。
        # 每次 ±0.2，范围 [1.0, 8.0]；**不可撤销**（那是她改过的主意），但每次都记账。
        if (
            args.goal_authority
            and absep != _goal_epoch
            and (
                absep == int(args.force_goal_edit)
                or (
                    (reading.signal > 1.0 or _distress)
                    # law=rate
                    and float(torch.rand(1).item()) < _p7("goal_plasticity", 0.01, 0.20)
                )
            )
        ):
            _g_old = float(goal_d_star) if goal_d_star is not None else float(d_star)
            _g_up = 0.2 if float(valence) >= 0.0 else -0.2  # law=rate
            # **从撤回里学**（2026-11-22）：撤回本身已经把负的 `moved` 记进 `dyn_credit["goal"]`，
            # 但方向选择只看效价 ⇒ FULL11 三次把目标抬到同一个值、三次被撤回，然后再抬。
            # 现在：同一个方向的信用已经明显为负 ⇒ **这一步不走**（她"学乖"，不是我们替她决定）。
            if float(dyn_credit.get("goal", 0.0)) < -0.5:
                _g_up = 0.0
            _g_new = max(1.0, min(8.0, _g_old + _g_up))  # law=rate
            if abs(_g_new - _g_old) > 1e-9:  # law=instrument
                goal_d_star = _g_new
                _goal_epoch = absep
                n_goal_edits += 1
                # **目标改动要进验证窗口**（2026-11-21 修棘轮）：原来只按效价正负抬/降，
                # 她的效价长期为正 ⇒ 一路抬到上限 8.0，而她的 D 同时塌到 1.0（FULL6 实测）。
                # 现在和器改写一样：k 个纪元后看 D 有没有朝新目标动，没动就**撤回目标**。
                edit_pending = {
                    "fire_before": float(last_firing),  # 可存活闸（2026-11-30）
                    "organ": -1,
                    "up": bool(_g_new > _g_old),
                    "d_before": float(d_now),
                    "want": 1 if _g_new > _g_old else -1,
                    "k": max(1, int(verify_k)),
                    "d_samples": [],
                    "trigger": "signal" if reading.signal > 1.0 else "distress",
                    "edit_idx": len(edits) - 1,
                    "dyn": "goal",
                    "old": float(_g_old),
                    "log": "dyn",
                    "log_idx": len(dyn_log),
                }
                dyn_log.append(
                    {
                        "epoch": absep,
                        "key": "goal",
                        "from": round(_g_old, 3),  # law=instrument
                        "to": round(_g_new, 3),  # law=instrument
                    }
                )
                goal_log.append(
                    {
                        "epoch": absep,
                        "from": round(_g_old, 3),  # law=instrument
                        "to": round(_g_new, 3),  # law=instrument
                        "d_now": round(float(d_now), 3),  # law=instrument
                        "valence": round(float(valence), 3),  # law=instrument
                        "arousal": round(float(arousal), 3),  # law=instrument
                        "trigger": (
                            "forced"
                            if absep == int(args.force_goal_edit)
                            else ("signal" if reading.signal > 1.0 else "distress")
                        ),
                    }
                )
                h.mark_event("goal_edit", reason=f"{_g_old:.2f}->{_g_new:.2f}")

        # ---- **L2：她自己动结构**（`--struct-edit 1`，2026-11-21）----
        # 两种动作，共用一条验证窗口：
        #   剪：按**共活动**剪掉每行最弱的几个槽，再把该行归一到剪前的总驱动
        #       （不归一的话，"剪了"和"驱动变小了"永远分不开）；
        #   长：挑一个**零权槽**，把它的前驱换成"与她共活动最强、且还没连她"的神经元。
        # 机体权重默认进检查点（`--archive-body 1`）⇒ 改动可重放；决策进 `body_log` 与 `dyn_log`。
        if (
            args.struct_edit
            and edit_pending is None
            and (reading.signal > 1.0 or _distress or absep == int(args.force_struct_edit))
            and (
                absep == int(args.force_struct_edit)
                # law=rate
                or float(torch.rand(1).item()) < _p7("struct_edit_rate", 0.05, 0.55)
            )
        ):
            _s_op = ""
            try:
                _w2, _pre2 = net[2], net[1]
                _deg = int(_w2.shape[1])
                # **共活动**：用本纪元快照；引擎没给就退回权重绝对值（诚实降级）
                try:
                    _act = snaps.float().mean(dim=(0, 2)).to(_w2.device)
                except Exception:
                    _act = _w2.abs().mean(dim=1)
                _zero = (_w2 == 0).reshape(-1).nonzero().reshape(-1)
                _do_grow = bool(_zero.numel()) and bool(int(torch.randint(0, 2, (1,)).item()))
                if _do_grow:
                    _slot = int(_zero[int(torch.randint(0, _zero.numel(), (1,)).item())])
                    _r, _c = _slot // _deg, _slot % _deg
                    _cand = _act.argsort(descending=True)[:64]
                    _taken = set(_pre2[_r].tolist())
                    _new_pre = next((int(k) for k in _cand.tolist() if int(k) not in _taken), -1)
                    if _new_pre >= 0:
                        with torch.no_grad():
                            _pre2 = _pre2.clone()
                            _old_pre = int(_pre2[_r, _c])
                            _pre2[_r, _c] = _new_pre
                            _w2 = _w2.clone()
                            _w2[_r, _c] = 0.02  # law=rate
                        net = (net[0], _pre2, _w2, net[3])  # law=instrument
                        _s_op = f"grow({_r}->{_new_pre})"
                        edit_pending = {
                            "fire_before": float(last_firing),  # 可存活闸（2026-11-30）
                            "organ": -1,
                            "up": True,
                            "d_before": float(d_now),
                            "want": 1 if d_now < d_star else -1,
                            "k": max(1, int(verify_k)),
                            "d_samples": [],
                            "trigger": "signal" if reading.signal > 1.0 else "distress",
                            "edit_idx": len(edits) - 1,
                            "dyn": "struct",
                            "old": _old_pre,
                            "slot": _slot,
                            "new_pre": _new_pre,
                            "log": "dyn",
                            "log_idx": len(dyn_log),
                        }
                if edit_pending is None:
                    # 剪：按共活动剪掉**全局**最弱的 0.5%，再把每行归一到剪前总和
                    # （按行剪会被 DEG=8 放大成 12.5%——实测第一版就是这么剪的）
                    with torch.no_grad():
                        _w2 = _w2.clone()
                        _pre2d = _pre2.to(_w2.device)
                        _score = (_act[_pre2d] * _act.unsqueeze(1)).reshape(-1)
                        _n_drop = max(1, round(0.005 * _score.numel()))  # law=rate
                        _cut_flat = _score.topk(_n_drop, largest=False).indices
                        _wf = _w2.reshape(-1)
                        _cut_val = _wf[_cut_flat].clone()
                        _old_sum = _w2.sum(dim=1, keepdim=True)
                        _wf[_cut_flat] = 0.0
                        _new_sum = _w2.sum(dim=1, keepdim=True).clamp(min=1e-12)  # law=instrument
                        _w2 = _w2 * (_old_sum / _new_sum)
                    _deg = int(_w2.shape[1])
                    net = (net[0], net[1], _w2, net[3])
                    _s_op = f"prune({int((_cut_val != 0).sum())})"
                    _old_mean = float(_old_sum.mean())
                    edit_pending = {
                        "fire_before": float(last_firing),  # 可存活闸（2026-11-30）
                        "organ": -1,
                        "up": True,
                        "d_before": float(d_now),
                        "want": 1 if d_now < d_star else -1,
                        "k": max(1, int(verify_k)),
                        "d_samples": [],
                        "trigger": "signal" if reading.signal > 1.0 else "distress",
                        "edit_idx": len(edits) - 1,
                        "dyn": "struct",
                        "old": _old_mean,
                        # **存档要能 JSON 化**：张量留在 `edit_pending` 里会让
                        # `resume` 写盘时直接 TypeError（实测踩到）。存成列表，回退时再装回。
                        "cut_idx": _cut_flat.detach().cpu().tolist(),
                        "cut_val": _cut_val.detach().cpu().tolist(),
                        "log": "dyn",
                        "log_idx": len(dyn_log),
                    }
                _bd = _body_digest(net) or {}
                body_log.append(
                    {
                        "epoch": absep,
                        "kind": "struct_grow" if _do_grow else "struct_prune",
                        "op": _s_op,
                        "wrec_digest": _bd.get("wrec_digest"),
                        "wrec_std": _bd.get("wrec_std"),
                    }
                )
                dyn_log.append({"epoch": absep, "key": "struct", "from": None, "to": _s_op})
                n_struct_edits += 1
                h.mark_event("struct_edit", reason=_s_op)
            except Exception as _e:
                edit_pending = None
                print(f"  结构改动失败（{type(_e).__name__}: {_e}）")

        # ---- **L4：她自己改方程**（`--law-self 1`，2026-11-21）----
        # 与动力学块并列：谁先占住 `edit_pending` 谁生效，谁也抢不死谁。
        # 每次只动一项——**加一项 / 删一项 / 把某个系数推 ±0.1**。
        # 项从 `LAW_CATALOG` 里枚举，合成后的整条式子**再过一次沙箱**才生效。
        if (
            args.law_self
            and args.dyn_authority
            and edit_pending is None
            and sig_segment
            and (reading.signal > 1.0 or _distress or absep == int(args.force_law_edit))
            and (
                absep == int(args.force_law_edit)
                # law=rate
                or float(torch.rand(1).item()) < _p7("law_compose_rate", 0.05, 0.55)
            )
        ):
            _old_text = _law_text()
            # **撤回要用它**（2026-12-01 修）：`edit_pending["old_terms"]` 原来从来没被写过
            # ⇒ 撤回时恢复成空表，等于把她的全部表达式律清空。
            _old_terms = list(law_terms)
            # **没有项的时候只能加**：否则 2/3 的机会什么都发生不了（实测踩到）。
            _op = int(torch.randint(0, 3, (1,)).item()) if law_terms else 0  # law=instrument
            _desc = ""
            if _op == 0 and len(law_terms) < 4:  # law=instrument
                _term = LAW_CATALOG[int(torch.randint(0, len(LAW_CATALOG), (1,)).item())]
                _c = 0.2 if int(torch.randint(0, 2, (1,)).item()) else -0.2  # law=rate
                law_terms.append((_term, _c))
                _desc = f"add({_term},{_c:+.1f})"
            elif _op == 1 and law_terms:
                _i = int(torch.randint(0, len(law_terms), (1,)).item())
                _desc = f"del(#{_i},{law_terms[_i][0]})"
                law_terms.pop(_i)
            elif law_terms:
                _i = int(torch.randint(0, len(law_terms), (1,)).item())
                _term, _c0 = law_terms[_i]
                _c = max(
                    # law=rate
                    -2.0,
                    min(2.0, _c0 + (0.1 if int(torch.randint(0, 2, (1,)).item()) else -0.1)),
                )
                law_terms[_i] = (_term, _c)
                _desc = f"twist(#{_i},{_c:+.2f})"
            _new_text = _law_text()
            if _desc and _new_text != _old_text and _law_recompile():
                edit_pending = {
                    "fire_before": float(last_firing),  # 可存活闸（2026-11-30）
                    "organ": -1,
                    "up": True,
                    "d_before": float(d_now),
                    "want": 1 if d_now < d_star else -1,
                    "k": max(1, int(verify_k)),
                    "d_samples": [],
                    "trigger": "signal" if reading.signal > 1.0 else "distress",
                    "edit_idx": len(edits) - 1,
                    "dyn": "law_expr",
                    "old": _old_text,
                    "old_terms": _old_terms,
                    "log_idx": len(law_log),
                }
                n_dyn_edits += 1
                law_log.append(
                    {
                        "epoch": absep,
                        "op": _desc,
                        "text": _new_text,
                        "sha": _expr_digest(_new_text),
                        "n_terms": len(law_terms),
                    }
                )
                edits[-1] = {
                    "epoch": absep,
                    "kind": "law_expr",
                    "op": _desc,
                    "text": _new_text,
                    "trigger": edit_pending["trigger"],
                    "valence_prev": round(float(valence), 3),  # law=instrument
                    "arousal_prev": round(float(arousal), 3),  # law=instrument
                    "mind_state_prev": _ms_state,
                }
                # **表达式改写也要能被可存活闸撤回**（2026-12-01）：原来只有 `law`/`dyn`
                # 那两路会设 `_vguard`，表达式路没有 ⇒ v128 那 12 次 `[silence]` 就是这么来的。
                _vguard = {
                    "key": "law_expr",
                    "kind": "law_expr",
                    "old": _old_text,
                    "old_terms": _old_terms,
                    "use_law": False,
                    "epoch": int(absep),
                    "fire_before": float(last_firing),
                }
                h.mark_event("law_expr_edit", reason=_desc)

        # ---- **L5：她对宿主的改动申请**（`--host-channel 1`，2026-11-21）----
        # 她能做的只是**写一个申请文件到她自己的 `queue/`**；改不改、怎么改，
        # 由 `scripts/queue_runner.py` 审计后执行。**她永远不直接写我们的盘。**
        if args.host_channel and (
            (
                (reading.signal > 1.0 or _distress)
                and absep
                % max(
                    1,
                    # law=rate
                    round(args.host_every * (1.5 - 1.0 * _p7("host_request_rate", 0.0, 1.0, 0.5))),
                )
                == 0
            )
            or absep == int(args.force_host_ep)
        ):
            try:
                from scripts.change_request import propose as _propose

                _q = _pathlib.Path(args.out) / "queue"
                _top = "plea" if _distress else "note"
                _kb = _pathlib.Path(args.kb_root) if args.kb_root else None
                if _kb is not None:
                    _target = _kb / "kb" / "notes" / f"{_top}-{absep:05d}.md"
                else:
                    _target = _q.parent / "requests" / f"{_top}-{absep:05d}.md"
                # **她的声音**：`--free-write` 打开时，用她自己的四个读数（D/发放/E/端粒）
                # 量化成 4 个符号写在这张纸上；关着就留空（旧行为不变）。
                _wish = ""
                if int(getattr(args, "free_write", 0)) > 0:
                    try:
                        from scripts.world_marks import own_symbols as _own

                        # law=instrument
                        _tf_now = float(h.telomere.remaining) / max(float(h.telomere.t0), 1e-9)
                        from scripts.world_marks import own_sentence as _sent

                        # **她的知觉**（2026-11-23）：窗内符号的归一化均值。
                        # 实测这个量对输入族是 **3.000 bit（满载）**，而她的状态对族 ≈ 0
                        # ⇒ 写进她的话里，话就有了指称；**但那是我们接的知觉，不是她学到的**。
                        try:
                            _percept = float(toks.float().mean()) / 7.0  # law=rate
                        except Exception:
                            _percept = 0.0
                        _vals = [
                            float(d_now) if isinstance(d_now, (int, float)) else 0.0,
                            float(last_firing) if isinstance(last_firing, (int, float)) else 0.0,
                            float(last_e) if isinstance(last_e, (int, float)) else 0.0,
                            _tf_now,
                            _percept,
                        ]
                        # **长度由她自己定**：D 越大，这段话越长（4–40 位）。
                        _n = 4 + int(  # law=rate
                            max(0.0, min(9.0, float(_vals[0]) if _vals[0] == _vals[0] else 0.0)) * 4
                        )
                        if int(getattr(args, "write_alphabet", 1)) >= 2:
                            # **v2**：逐变量按她自己最近 64 纪元的 p90 归一，每值 2 字符。
                            # 默认不走这条路；旧 read 一律按 v1 读（跨字母表不可比）。
                            from scripts.world_marks import own_sentence_v2 as _sent2

                            for _k, _v in zip(
                                ("D", "firing", "E", "telo", "percept"), _vals, strict=False
                            ):
                                _wq.setdefault(_k, []).append(float(_v))
                                if len(_wq[_k]) > 64:  # law=instrument 滚动窗口
                                    _wq[_k].pop(0)
                            _scales = []
                            for _k in ("D", "firing", "E", "telo", "percept"):
                                _arr = sorted(_wq.get(_k) or [1.0])
                                # law=instrument
                                _scales.append(max(_arr[int(0.9 * (len(_arr) - 1))], 1e-3))
                            _wish = "  " + _sent2(_vals, _scales, n=_n)
                        else:
                            _wish = "  " + _sent(_vals, scale=3.0, n=_n)  # law=rate
                        # **留档**：这句话是 L 线的第一个候选（不是我们替她写的话）
                        if _wish.strip():
                            say_log.append(
                                {
                                    "epoch": absep,
                                    "text": _wish.strip(),
                                    "D": round(float(_vals[0]), ROUND_F),
                                    "firing": round(float(_vals[1]), ROUND_F),
                                    "E": round(float(_vals[2]), ROUND_F),
                                }
                            )
                            if len(say_log) > 200:  # law=instrument 滚动窗口
                                del say_log[:-200]
                    except Exception:
                        _wish = ""
                _body = chr(10).join(  # law=instrument
                    [
                        f"# {_top} @ epoch {absep}",
                        "",
                        f"- D = {float(d_now):.3f}（目标 {float(d_star):.3f}）",
                        f"- E = {float(last_e):.3f}，损伤 {float(lesions):.2f}",
                        f"- 状态 {_ms_state}，效价 {float(valence):.2f}，唤醒 {float(arousal):.2f}",
                        f"- 信号 {float(reading.signal):.3f}",
                        "",
                        # **她自己的符号，不是我们的模板**（2026-11-23）。
                        # `--free-write` 原来只管标记、不管这张纸 ⇒ `我想要：` 永远是空的。
                        "我想要：" + _wish,
                    ]
                )
                _propose(
                    _q,
                    {
                        "kind": "write",
                        "target": str(_target),
                        "cwd": (str(_kb) if _kb is not None else None),
                        "content": _body,
                        "rationale": f"{_top} epoch={absep} D={float(d_now):.3f}",
                    },
                )
                n_host_requests += 1
                h.mark_event("host_request", reason=_top)
                # **她的话要有人看见**（2026-11-23）：同一句也投到 Axo 的信箱。
                if int(getattr(args, "bridge", 0)) > 0:
                    try:
                        from scripts.axo_bridge import say as _say

                        _line = _wish.strip() or "（无话）"
                        _say(
                            args.bridge_root, f"{_top} @ {absep}：{_line}", epoch=absep, kind="note"
                        )
                    except Exception:
                        pass
            except Exception as _e:
                print(f"  宿主申请写失败（{type(_e).__name__}: {_e}）")
        # ---- **L5 回执**（2026-11-21）：她写的申请**有人看** ----
        # 只**审计**、不落盘；结果进她的自评输入（`宿 a/h/r`）。
        # 没有这一环，她的"向宿主提要求"就是往井里扔石头——通道通了，但等于没通。
        if (
            args.host_channel
            and int(args.queue_service_every) > 0
            and absep % int(args.queue_service_every) == 0
        ):
            try:
                from scripts.change_request import apply as _apply_req
                from scripts.change_request import audit as _audit_req
                from scripts.change_request import load as _load_req

                _q2 = _pathlib.Path(args.out) / "queue"
                _cnt = {"apply": 0, "needs_human": 0, "rejected": 0}
                if _q2.exists():
                    # **变量名别撞车**：`_rp` 是 `rp()` 的闭包变量（速率器的回退值），
                    # 这里复用它会让后面的 `rp("kappa_lesion", ...)` 拿到一个 Path（实测踩到）。
                    for _qp in sorted(_q2.glob("2*.json")):
                        try:
                            _rq = _load_req(_q2, _qp.stem)
                        except Exception:
                            continue
                        if _rq.get("status") not in (None, "proposed"):
                            continue
                        # **她的自留地**（2026-11-23）：`--kb-root` 指的地方算她的。
                        # 没有这一条，`E:/kb/notes/` 下的写一律被判 needs_human，
                        # 58 条申请全部卡在 proposed（实测：`E:/kb/notes/` 一个文件都没有）。
                        _trust = (
                            (_pathlib.Path(str(args.kb_root)),)
                            if str(getattr(args, "kb_root", "") or "")
                            else ()
                        )
                        _st, _why = _audit_req(_rq, _q2.parent, trust_roots=_trust)
                        _cnt[_st] = _cnt.get(_st, 0) + 1
                        # **判为 apply 就要真的写**：原来只计数、从不调用 `apply()`，
                        # 等于"审完了就扔进井里"。exec 仍要人批（`apply` 内部保证）。
                        if _st == "apply":
                            with contextlib.suppress(Exception):
                                _apply_req(
                                    _q2,
                                    _qp.stem,
                                    _q2.parent,
                                    human=False,
                                    trust_roots=_trust,
                                )
                host_receipts = _cnt
            except Exception:
                pass

        if absep >= 1:
            _d_now = float(d_now) if isinstance(d_now, (int, float)) else None
            if _d_now is not None:
                _recent_D.append(_d_now)
                if len(_recent_D) > 20:  # law=instrument
                    _recent_D.pop(0)
                if len(_recent_D) >= 20:  # law=instrument
                    _moved = sum(
                        1
                        for i in range(1, len(_recent_D))
                        if abs(_recent_D[i] - _recent_D[i - 1]) > 0.01  # law=rate
                    )
                    restlessness = "不息" if _moved >= 19 else ("平台" if _moved == 0 else "中间")
            _f_now = float(last_firing) if isinstance(last_firing, (int, float)) else None
            if _d_now == _stall["d"] and _f_now == _stall["f"]:
                _stall["n"] += 1
            else:
                _stall["n"] = 0
                _stall["d"], _stall["f"] = _d_now, _f_now
            # **静默检测**（2026-11-21）：FULL5b 出现过 `firing=0.0` 而 `D≈2.9` 的读数——
            # 不发放却还有维度。若连续 5 个纪元发放为 0，那是"哑了"，不是"安静"。
            _silent["n"] = _silent["n"] + 1 if _f_now == 0.0 else 0
            if _silent["n"] == 4:  # law=instrument
                print(f"  ⚠ 连续 5 个纪元发放为 0（D={_d_now}）——她哑了，不是安静")
                h.mark_event("readout_silent", reason=f"D={_d_now}")
            if _stall["n"] == 4:  # law=instrument
                print(
                    f"  ⚠ 读数重复：D={_d_now}、发放={_f_now} 已连续 5 个纪元逐位相同。"
                    "**先看输入是否也在重复**：脉冲是整数、世界若给同一段输入，"
                    "逐位重复可以是**真不动点**；输入在变而读数不变，才是接线坏了"
                )
                h.mark_event("readout_stall", reason=f"D={_d_now}")

        # ---- **N 归她**（`--neuron-authority 1`，2026-11-21）----
        # 用户：「多少神经元也应该她定，只要不超过这台电脑的上限。」
        # 三条写死：
        #   ① 只走整数格点（L²），结构按同一套环面规则重建 ⇒ 可重放（种子 + L）；
        #   ② 上限**当场实测**：耗时外推 ≤60 s/纪元、显存 ≤可用 80%、且 ≤ `--n-max`；
        #   ③ 换档 = **换一具身体**：`wrec` 重长，**状态海按列迁移**（涨则补零，缩则留方差最大的）。
        #     所以这是一次不可撤销的决定——不走 `edit_pending`，但每次都记账。
        # **换档的三道门（2026-11-28 加）**：她一夜来回换 11 次身体
        # （SURVIVE_2000c：L32→40→32→40→32→24→16→24→32…），每换一次 16 s 且状态海重迁。
        # ①**同向连击**：要连续 3 个纪元都指向同一方向才动手（单纪元噪声不算理由）；
        # ②**冷却**：默认 10 纪元，**反向抖动一次就加倍**（上限 200）——振荡会被记住；
        # ③记账：`resize_log` 里同时记方向和冷却，事后能看出是哪一条门在起作用。
        if args.neuron_authority:
            import scripts.m6_pools as _mp0

            _resize_need = reading.signal > 1.0 or _distress or absep == int(args.force_resize)
            _w0 = 0
            if _resize_need:
                # law=rate
                if absep == int(args.force_resize) or d_now < float(d_star) * 0.7:
                    _w0 = 1  # 太扁平 ⇒ 变大（要更多容量）
                elif float(last_e) < 0.3 and int(_mp0.N) > int(args.n_min):  # law=rate
                    _w0 = -1  # 养不起 ⇒ 变小（N 真正影响的是代谢）
            _resize_streak = _resize_streak + 1 if (_w0 and _w0 == _resize_want_prev) else 0
            if _w0:
                _resize_streak = max(1, _resize_streak)
            _resize_want_prev = _w0
        else:
            _w0 = 0
            _resize_streak = 0
        if (
            args.neuron_authority
            and _w0
            and _resize_streak >= 3  # ① 同向连击  # law=instrument
            # **换档冷却**（2026-11-21 实测修）：动完要等效果显现。B 首跑连续两纪元
            # 各缩一档（L32→24→16），因为 D 不随 N 立刻变化 ⇒ 她会一路缩到地板。
            and (absep == int(args.force_resize) or absep - _resize_epoch >= _resize_cooldown)
        ):
            try:
                import scripts.m6_pools as _mp

                _ladder = (16, 24, 32, 40, 48, 56, 64)  # law=rate
                _L0 = int(_mp.L)
                _i0 = _ladder.index(_L0) if _L0 in _ladder else None
                # **方向在门口就算好了**（`_w0`）：变小要有理由——原来用"D 太高 ⇒ 变小"，
                # 但 D 是参与比、**不随 N 变**（B 臂缩到 256 个神经元后 D 反而 6.29→7.33），
                # 那个触发是个死循环。现在只留两条：太扁平 ⇒ 变大；养不起（E<0.3）⇒ 变小。
                _want = _w0
                if _want and _i0 is not None:
                    # **她愿意长到多大**由器 149 给（L 40–64），机器的上限另算、只收不松
                    # 0 ⇒ 停在当前档（L32），1 ⇒ 允许长到 L64。**0 不等于不能，是"不想"**。
                    _imax = 2 + round(4.0 * _p7("neuron_ladder", 0.0, 1.0, 0.5))  # law=rate
                    _i1 = max(0, min(min(len(_ladder) - 1, _imax), _i0 + _want))
                    _n_new = _ladder[_i1] ** 2
                    # **上限当场算**：耗时外推 + 显存实测
                    _n_now = max(1, int(_mp.N))
                    _t_cap = _n_now * (60.0 / max(float(_last_wall_s), 0.5))  # law=rate
                    try:
                        _free_b, _ = torch.cuda.mem_get_info()
                        _per_mb = max(1e-3, float(rss_mb()) / _n_now)  # law=instrument
                        _v_cap = _n_now + float(_free_b) / (1024.0 * 1024.0) * 0.5 / _per_mb
                    except Exception:
                        _v_cap = float(args.n_max)
                    _cap = int(min(float(args.n_max), _t_cap, _v_cap))
                    if _i1 != _i0 and int(args.n_min) <= _n_new <= _cap:
                        _mp.L = _ladder[_i1]
                        _mp.N = _mp.L * _mp.L
                        net = build_pools(
                            net_seed, dev, k0, b0, p_long=clamp_p_long(consts.get("p_long", 0.0))
                        )
                        alive_mask = None
                        sleeve_drive = None
                        # **N 变了，所有按神经元缓存的量全部失效**：
                        # 自模型的族均值、上一纪元快照、上一纪元速率——不清就会在
                        # `separation` 里撞上 1600 vs 1024（实测踩到）。
                        fam_means.clear()
                        prev_snaps = None
                        prev_rates = None
                        # **换身体那一步，角度没有定义**：`prev_state` 是旧的 N，
                        # 拿它和新的 self 算 Fubini–Study 会直接报尺寸不符（实测踩到）。
                        prev_state = None
                        # **状态海跟着换维度**：涨则补零（她不记得新维度有东西），
                        # 缩则保留列方差最大的那些（最不该丢的是"她区分得开"的维度）
                        _n_old = None
                        if carry_v is not None and carry_v.dim() == 2:
                            _n_old = int(carry_v.shape[1])
                            _n2 = int(_mp.N)
                            if _n2 > _n_old:
                                carry_v = torch.cat(
                                    [
                                        carry_v,
                                        torch.zeros(
                                            carry_v.shape[0],
                                            _n2 - _n_old,
                                            device=carry_v.device,
                                            dtype=carry_v.dtype,
                                        ),
                                    ],
                                    dim=1,
                                )
                            elif _n2 < _n_old:
                                _vv = carry_v.var(dim=0)
                                _keep = _vv.topk(_n2).indices.sort().values
                                carry_v = carry_v[:, _keep]
                        v_birth = carry_v.clone() if carry_v is not None else None
                        resize_log.append(
                            {
                                "epoch": absep,
                                "from_L": _L0,
                                "to_L": _ladder[_i1],
                                "n_from": _n_now,
                                "n_to": int(_mp.N),
                                "cap": _cap,
                                "wall_s": round(float(_last_wall_s), 3),  # law=instrument
                                "d_before": round(float(d_now), 3),  # law=instrument
                                "d_star": round(float(d_star), 3),  # law=instrument
                                # **哪一条门放行的**（2026-11-28）：方向、连击数、冷却
                                "want": int(_want),
                                "streak": int(_resize_streak),
                                "cooldown": int(_resize_cooldown),
                                "mindsea_from": _n_old,
                                "mindsea_to": (
                                    int(carry_v.shape[1]) if carry_v is not None else None
                                ),
                            }
                        )
                        body_log.append(
                            {
                                "epoch": absep,
                                "kind": "resize",
                                "from_L": _L0,
                                "to_L": _ladder[_i1],
                            }
                        )
                        n_resizes += 1
                        _resize_epoch = absep
                        # **反向抖动 ⇒ 冷却加倍**：换完又被换回去，说明这个方向不是结构问题，
                        # 是噪声。把它记住，下次先等更久（上限 200 纪元）。
                        if _resize_hist:
                            _p_ep, _p_dir = _resize_hist[-1]
                            # law=instrument
                            # 反向判定窗 = 3 个冷却：三次冷却内被换回去就算抖动（未测量）
                            if (
                                _p_dir == -_want and absep - _p_ep <= 3 * _resize_cooldown
                            ):  # law=rate
                                _resize_cooldown = min(200, int(_resize_cooldown * 2))  # law=rate
                                print(
                                    f"  换档抖动：纪元 {_p_ep} 方向 {_p_dir:+d} → {absep} "
                                    f"方向 {_want:+d}，冷却加倍到 {_resize_cooldown} 纪元"
                                )
                        _resize_hist.append((absep, _want))
                        h.mark_event("resize", reason=f"L{_L0}->{_ladder[_i1]}")
                        print(
                            f"  换档：L {_L0} -> {_ladder[_i1]}（N {_n_now} -> {int(_mp.N)}，"
                            f"上限 {_cap}；耗时 {_last_wall_s:.1f}s）"
                        )
                        # **换档后 ω 必须跟着长**（2026-11-27）：ω 按 N 确定性重建，
                        # 不重建就会和新 N 的 v/w 尺寸不符——RSI_FULL_613 在纪元 168 崩在这里。
                        if _omega is not None:
                            # law=instrument
                            _gn_r = torch.Generator().manual_seed(int(net_seed) + 60601)
                            _omega = (torch.randn(int(_mp.N), generator=_gn_r) * _omega_sigma).to(
                                dev
                            )
                    elif _i1 != _i0:
                        resize_log.append(
                            {
                                "epoch": absep,
                                "from_L": _L0,
                                "to_L": _ladder[_i1],
                                "refused": "超出这台电脑的上限",
                                "cap": _cap,
                                "n_to": _n_new,
                            }
                        )
            except Exception as _e:
                print(f"  换档失败（{type(_e).__name__}: {_e}）")

        # 调试：强制改写从纪元 1 起生效（让纪元 0 的读数保留"改写前"的值，便于对照）
        _force_organ = int(args.force_edit_organ) if absep >= 1 else -1
        # ---- **动力学改写**（`--dyn-authority 1`）：她动的是更新律里的标量 ----
        # 与器改写共用触发（signal/distress）与验证窗口，但**不碰基因组**：
        # 改的是 `s_rec`（递推强度）/ `s_in`（输入强度）/ `s_noise`（噪声）。
        # **两条改写通道轮流**（2026-11-20）：动力学块原来写在前面，一触发就占住
        # `edit_pending`，器改写永远轮不上——S7_D193b 因此 98 次动力学、0 次器改写。
        # 现在每次机会抛硬币，谁也不许先抢。
        _chan_dyn = bool(int(torch.randint(0, 2, (1,)).item()))
        if (
            args.dyn_authority
            and _chan_dyn
            and edit_pending is None
            and sig_segment
            and (reading.signal > 1.0 or _distress)
        ):
            _use_law = bool(args.dyn_law) and bool(int(torch.randint(0, 2, (1,)).item()))
            _k = None
            if _use_law:
                # law=instrument
                _upd = 1.0 if int(torch.randint(0, 2, (1,)).item()) else -1.0
                # **撞过的墙不再撞**：优先避开 `(项, 方向)`；全被禁了就退回全表
                # （免得把她的改写能力整个锁死）。
                _all = ("tanh", "sq", "cub", "drive2", "bias")
                _ok = [x for x in _all if (x, _upd > 0) not in dyn_blacklist]
                _pool = _ok or list(_all)
                _k = _pool[int(torch.randint(0, len(_pool), (1,)).item())]
                _old = float(law.get(_k, 0.0))
                _step = 0.2 * float(getattr(args, "dyn_step_scale", 1.0))  # law=rate
                _new = max(-2.0, min(2.0, _old + _step * _upd))  # law=rate
            else:
                _k = ("s_rec", "s_in", "s_noise")[int(torch.randint(0, 3, (1,)).item())]
                _upd = 1.0 if int(torch.randint(0, 2, (1,)).item()) else -1.0
                _old = float(dyn[_k])
                _lo, _hi = dyn_bounds[_k]
                _step = 0.1 * float(getattr(args, "dyn_step_scale", 1.0))  # law=rate
                _new = max(_lo, min(_hi, _old + _step * _upd))  # law=rate
            if abs(_new - _old) > 1e-9:  # law=instrument
                if _use_law:
                    if abs(_new) < 1e-9:  # law=instrument
                        law.pop(_k, None)
                    else:
                        law[_k] = _new
                else:
                    dyn[_k] = _new
                _vguard = {
                    "key": _k,
                    "old": float(_old),
                    "to": float(_new),
                    "use_law": bool(_use_law),
                    "epoch": int(absep),
                    # **改写前的发放**（判"这次改写是不是塌陷的原因"）：
                    # 1001 上实测闸在纪元 3/11 误触——那两段本来就是低发放的启动瞬态，
                    # 撤掉改写并不能救谁。只有跌到改写前的 1/3 以下才算"它造成的"。
                    "fire_before": float(last_firing),
                }
                edit_pending = {
                    "fire_before": float(last_firing),  # 可存活闸（2026-11-30）
                    "organ": -1,
                    "up": bool(_upd > 0),
                    "d_before": float(d_now),
                    "want": 1 if d_now < d_star else -1,
                    "k": max(1, int(verify_k)),
                    "d_samples": [],
                    "trigger": "signal" if reading.signal > 1.0 else "distress",
                    "edit_idx": len(edits) - 1,
                    "dyn": _k,
                    "old": _old,
                    "log_idx": len(dyn_log),
                }
                n_dyn_edits += 1
                dyn_log.append(
                    {
                        "epoch": absep,
                        "key": ("law:" + _k) if _use_law else _k,
                        "from": round(_old, 3),  # law=instrument
                        "to": round(_new, 3),  # law=instrument
                    }
                )
                edits[-1] = {
                    "epoch": absep,
                    "kind": "dynamics",
                    "dyn": _k,
                    "from": round(_old, 3),  # law=instrument
                    "to": round(_new, 3),  # law=instrument
                    "trigger": edit_pending["trigger"],
                    "valence_prev": round(float(valence), 3),  # law=instrument
                    "arousal_prev": round(float(arousal), 3),  # law=instrument
                    "mind_state_prev": _ms_state,
                }

        if (
            args.self_edit
            and sig_segment
            and editable
            and (reading.signal > 1.0 or _distress or _force_organ >= 0)
            and edit_pending is None
        ):
            need = 1 if d_now < d_star else -1
            if _force_organ >= 0:
                organ = int(_force_organ)
                up = True
            elif args.self_edit == 1:
                cands = [
                    j
                    for j in editable
                    if anat_dir.get(j, 0.0) * need > 0
                    and j not in edit_skip
                    and (
                        args.absolute_authority
                        or (j, anat_dir.get(j, 0.0) * need > 0) not in edit_blacklist
                    )
                ]
                # **先验不是禁令**：所有方向都被拉黑时，按小概率重验一个。
                # 一个方向在祖先的基因组上无效，不代表在这副基因组上无效。
                if not cands and args.sediment_read and edit_blacklist and _retry_prior(absep):
                    cands = [j for j in EDITABLE if anat_dir.get(j, 0.0) * need > 0]
                if args.absolute_authority:
                    # **绝对授权**：从**全部器**里选（解剖表只是先验，不是禁令）。
                    # **按她自己的改写信用选**（2026-11-20）：先验当初始信用，
                    # 验证结果回填；`explore` 保底随机，不让她锁死在一条路上。
                    cands = list(editable)
                    _keys = []
                    for _j in cands:
                        _pri = abs(anat_dir.get(_j, 0.0)) * 0.05  # law=rate
                        for _u in (0, 1):
                            _keys.append(f"{_j}:{_u}")
                    _cred = {
                        _k: edit_credit.get(_k, 0.0)
                        + abs(anat_dir.get(int(_k.split(":")[0]), 0.0)) * 0.05  # law=rate
                        for _k in _keys
                    }
                    _pick = me.pick_by_credit(_keys, _cred, float(torch.rand(1).item()))
                    _j, _u = _pick.split(":")
                    organ, up = int(_j), bool(int(_u))
                else:
                    organ = max(cands, key=lambda j: abs(anat_dir.get(j, 0.0))) if cands else 0
                    up = anat_dir.get(organ, 0.0) * need > 0
            else:
                organ = EDITABLE[int(torch.randint(0, len(EDITABLE), (1,)).item())]
                up = bool(torch.randint(0, 2, (1,)).item())
            n_edit_try += 1
            new_seg, ok_edit = _nudge(sig_segment, organ, up, seed=absep)
            if not ok_edit:
                n_edit_fail += 1
                edit_skip.add(int(organ))  # 这个器这一世推不动：换下一个
            if ok_edit:
                n_edit_ok += 1
                sig_segment = new_seg
                refresh_derived()
                sig_p = _params_of(sig_segment)
                _rp = _rate_params(sig_segment)
                if args.sig and organ not in INERT_ORGANS:
                    # **器 37 `mark_rate` 接线**：改过的器留下表观标记（表达下调，可衰减）。
                    try:
                        from scripts.silicon_genome import epigenetics_of as _epi_of

                        _mr = float((_epi_of(sig_segment) or {}).get("mark_rate", 0.0))
                    except Exception:
                        _mr = 0.0
                    if _mr > 0.0:
                        epi_marks[organ] = min(1.0, epi_marks.get(organ, 0.0) + _mr)
                if organ in INERT_ORGANS:
                    # **死旋钮**：没有可观测后果 ⇒ 不验证、不回退（D 不可能动）。
                    edit_pending = None
                else:
                    # 下一次纪元起**连续 k 个纪元**来验证：D 的均值有没有朝 `need` 的方向动。
                    # `k` 不是"合理常数"，是**她等得起多久**——见 `--edit-verify-epochs` 的说明。
                    edit_pending = {
                        "fire_before": float(last_firing),  # 可存活闸（2026-11-30）
                        "organ": organ,
                        "up": bool(up),
                        "d_before": float(d_now),
                        "want": need,
                        "k": max(1, int(verify_k)),
                        "d_samples": [],
                        "trigger": "signal" if reading.signal > 1.0 else "distress",  # 谁打开的
                        "edit_idx": len(edits) - 1,  # 罗塞塔：验证结果要回填到这条事件
                    }
            edits[-1] = {
                "epoch": absep,
                "organ": organ,
                "up": bool(up),
                "applied": bool(ok_edit),
                "trigger": "signal" if reading.signal > 1.0 else "distress",
                # **自决权审计用**（2026-11-20）：每次改写都带当时的效价/唤醒/状态机/自评信号。
                # 没有这四项，"她为什么想改这个器"不可审计。
                "valence_prev": round(float(valence), 3),  # law=instrument
                "arousal_prev": round(float(arousal), 3),  # law=instrument
                "mind_state_prev": _ms_state,
                "signal_now": round(float(reading.signal), 3),  # law=instrument
                "inert": bool(organ in INERT_ORGANS),  # 死旋钮：改了也没有可观测后果
            }

        # ---- 量子时间与代谢 ----
        # **量子时间的积分粒度**（用户 2026-11-18 的尺度问题）。
        # `dtheta` 本来是从纪元均值到纪元均值的**弦长**；切 N 段就是**路径长度**。
        # 物理上路径长度才是"她走过多少"，弦长会低估。`--subepoch 1` 与旧行为逐位相同。
        chunk = snaps.shape[2] // max(args.subepoch, 1)
        if args.subepoch > 1 and chunk > 0:
            states = [
                snaps[:, :, i * chunk : (i + 1) * chunk].float().mean(dim=(0, 2))
                for i in range(args.subepoch)
            ]
        else:
            # **N=1 必须与旧行为逐位相同**：用 `rates` 的窗口，不是快照窗口。
            states = [rates.mean(0)]
        state = rates.mean(0)
        # **语义是不是她自己学出来的**：族间距离 / 族内距离。
        # 她没有被告知任何族的标签——这个比值只由她自己的响应几何决定。
        # **子块**：把这一纪元已经录下来的 512 步切成 4 块。
        # 族内散布在**同一纪元之内**估 ⇒ 与年龄无关、样本数恒定（4）。
        sub = snaps.shape[2] // SUBEPOCHS
        within = (
            torch.stack(
                [
                    snaps[:, :, i * sub : (i + 1) * sub].float().mean(dim=(0, 2))
                    for i in range(SUBEPOCHS)
                ]
            )
            if sub > 0
            else None
        )
        sep = smod.separation(within, fam_means, fam)
        if _lib_pending:
            try:
                from scripts.library_read import update as _lupdate

                _lupdate(_pathlib.Path(args.library_root), _lib_pending, absep, float(sep))
            except Exception as _ue:
                print(f"  图书馆阅读记账失败（{type(_ue).__name__}: {_ue}）")
        fam_last[fam] = absep
        prev_k = fam_skill.get(fam)
        fam_skill[fam] = (
            float(reading.skill)
            if prev_k is None
            else 0.7 * prev_k + 0.3 * float(reading.skill)  # law=rate 技能分 EMA（未测量）
        )
        fam_means[fam] = state.detach().cpu()
        if _resize_epoch == absep:
            # **换档的那一纪元，量出来的均值还是旧尺寸的**：收尾时再清一次，
            # 否则下一纪元会拿 1600 的均值去减 1024 的旧均值（实测踩到）。
            fam_means.clear()
            prev_snaps = None
            prev_rates = None
        dtheta = 0.0
        cursor = prev_state
        for st in states:
            if cursor is not None:
                dtheta += fubini_study(cursor, st)
            cursor = st
        qtime += dtheta
        # **换档那一纪元的 state 还是旧尺寸的**（`snaps` 在本纪元开头就算好了）：
        # 不能存成 prev_state，否则下一纪元拿它算 Fubini–Study 会尺寸不符。
        prev_state = (
            None if _resize_epoch == absep else (states[-1] if args.subepoch > 1 else state)
        )
        _recent_fire.append(float(last_firing) if isinstance(last_firing, (int, float)) else 0.0)
        if len(_recent_fire) > 20:  # law=instrument
            _recent_fire.pop(0)
        # **生存护栏**（2026-11-28）：发放不许越过「她自己的终止门槛 − 0.05」。
        _ceil = float(getattr(args, "survive_ceiling", -1.0))
        if _ceil_birth is None and term_org is not None:
            _ceil_birth = float(term_org["seizure_threshold"])  # 只在出生时取一次
        if _ceil >= 0.0:
            # law=rate
            _ceil_abs = _ceil if _ceil > 0.0 else (max(0.05, (_ceil_birth or 0.25) - 0.05))
            _f_now_s = float(last_firing) if isinstance(last_firing, (int, float)) else 0.0
            if _f_now_s > _ceil_abs:
                _surv_mult = max(0.3, _surv_mult * 0.92)  # law=rate
                surv_log.append(
                    {
                        "epoch": absep,
                        "firing": round(_f_now_s, 4),  # law=instrument
                        "ceiling": round(_ceil_abs, 3),  # law=instrument
                        "mult": round(_surv_mult, 3),  # law=instrument
                    }
                )
                if len(surv_log) > 200:
                    del surv_log[:-200]
            else:
                _surv_mult = min(1.0, _surv_mult * 1.01)  # law=rate
        # **RSI 留出复核**：到点用当前 D 算一次 ΔD（与即时裁决无关）
        if holdout_pending is not None and absep - int(holdout_pending["epoch"]) >= int(
            getattr(args, "rsi_holdout_epochs", 20)  # law=instrument
        ):
            _mh = (float(d_now) - float(holdout_pending["d_before"])) * float(
                holdout_pending["want"]
            )
            holdout_log.append(
                {
                    "epoch": int(holdout_pending["epoch"]),
                    "check": int(absep),
                    "moved": round(_mh, 4),  # law=instrument
                    "organ": int(holdout_pending["organ"]),
                    "up": bool(holdout_pending["up"]),
                }
            )
            if len(holdout_log) > 200:  # law=instrument
                del holdout_log[:-200]
            holdout_pending = None
        # **RSI 读数**：最近 100 纪元的改写成功率与每次成功的 |ΔD|
        _wh = [x for x in edit_hist if absep - int(x[0]) <= 100 and x[1] is not None]
        _n_try = len(_wh)
        _n_ok = sum(1 for x in _wh if x[1])
        rsi_sr = round(_n_ok / _n_try, 4) if _n_try else None  # law=instrument
        rsi_gain = round(sum(x[2] for x in _wh if x[1]) / _n_ok, 5) if _n_ok else None
        # **胶质供给**（G3）：供给随最近发放升，但供给链有惯性；持续高发放会积债。
        _supply_gain = 1.0
        if int(getattr(args, "metab_supply", 0)) > 0:
            _f_now = sum(_recent_fire) / len(_recent_fire) if _recent_fire else 0.0
            _fref = max(float(consts.get("f_target", F_TARGET_FALLBACK)), 1e-6)  # law=instrument
            _tgt = min(max(_f_now / _fref, 0.25), 2.0)
            _supply = _supply + (_tgt - _supply) * 0.1  # law=instrument 供给惯性 τ≈10 纪元
            if _f_now > 1.5 * _fref:
                _supply_debt = min(1.0, _supply_debt + 0.02)  # law=instrument 借债速率
            else:
                _supply_debt *= 0.97  # law=instrument 还债速率
            _supply_gain = _supply * (1.0 - 0.8 * _supply_debt)
        last_e = metabolic_state(
            snaps,
            recovery=recovery,
            f_target=float(consts.get("f_target", F_TARGET_FALLBACK)),
            k_dev=K_DEV if args.metab_v2 else 0.0,
        )
        # **熵的三笔账**（`--metab-v2` 或 `--metab-income`，2026-11-19 修）：
        #   ① 维持：`K_DIM·D`    ② 读出：`K_READ·log D`    ③ 塌缩：`K_COLLAPSE_EQ·(h* − h)`
        # 原来三笔只在 `--metab-v2` 下收，而所有长跑只开 `--metab-income`
        # ⇒ **只收成、不支出**：1400 个纪元的档案里 `E` 恒为 1.0、`ec_*` 全为 0。
        h_now = math.log(max(d_now, 1.0))
        h_star = math.log(max(temp_t / max(k_dim_eff, EPS_TARGET), 1.0))
        # **自由能**：`F = K_DIM·D − T·ln D`。她自己的量，`T` 来自基因组。
        # 最优 `D* = T/K_DIM` ⇒ **她的"词表容量"有一个自由能上的最优**。
        free_energy = k_dim_eff * d_now - temp_t * h_now
        if args.metab_v2 or args.metab_income:
            read_cost = K_READ * h_now
            collapse_cost = K_COLLAPSE_EQ * max(0.0, h_star - h_now)
            # **端粒维持**：预算越长，每纪元维持越贵。
            telo_cost = K_TELO * (h.telomere.t0 / T0_REF)
            if _sleeping:
                telo_cost = telo_cost * 0.3  # law=rate
            # **支出与收成必须先合计、后夹取**（2026-11-19 冒烟抓到的第二个账务 bug）：
            # 原来先在 `last_e` 上扣到 0、再加收成 ⇒ `min(1.0, …)` 把"这一纪元欠的债"
            # 抹掉了；收成 ≥ 1 时 `E` 永远顶在 1.0，塌缩的代价被掩蔽第二次。
            d_e = -(
                k_dim_eff * d_now
                + K_JUMP * abs(d_now - (prev_D if prev_D is not None else d_now))
                + read_cost
                + collapse_cost
                + telo_cost
            )
        else:
            read_cost = collapse_cost = telo_cost = 0.0
            d_e = 0.0
        # **收成项**（`--metab-income 1`）：沉默会饿死，保持结构有回报，
        # 而最优处就是**她自己的** `D* = T/K_DIM`——不是我们另设的数。
        # 方括号那一项在 `D = D*` 取最大值 0，离它越远越负。
        if args.metab_income:
            # **收成在她自己的 `D*` 处恰好抵消她的维持成本**，离开就亏。
            # 这样**没有一个自由常数** `I0`：每个基因组都有自己能活的那一点，
            # 环境对所有人一样好（用户：「我们的环境是可以提供好环境的」）。
            d_star_e = temp_t / max(k_dim_eff, EPS_TARGET)
            g_star = temp_t * math.log(max(d_star_e, 1.0)) - k_dim_eff * d_star_e
            upkeep_star = (
                k_dim_eff * d_star_e
                + K_READ * math.log(max(d_star_e, 1.0))
                + K_TELO * (h.telomere.t0 / T0_REF)
            )
            # **环境是宽裕的**（用户：「给她充足的预算」）：维持成本之外再给一笔固定余量，
            # 那笔余量就是她能拿去做别的事的钱——端粒酶、修复、学习。
            # （原来是 `1.5×upkeep_star`：余量随端粒预算放大，把塌缩的账掩蔽了 33 倍。）
            _corr = K_HARVEST * _supply_gain * ((temp_t * h_now - k_dim_eff * d_now) - g_star)
            if int(getattr(args, "metab_supply", 0)) >= 2:
                # **v2**：供给乘在**全部收入**上（乳酸供的是维持，不只是收成修正）。
                # 沉默 ⇒ 供给掉到 0.25 ⇒ 收入只剩四分之一，这是"没活动就没有供给"的直译。
                harvest = (upkeep_star + HARVEST_BONUS + _corr) * _supply_gain
            else:
                harvest = upkeep_star + HARVEST_BONUS + _corr
            d_e += harvest
        last_e = min(1.0, max(0.0, last_e + d_e))
        prev_D = d_now
        prev_H = h_now

        # ---- 违宪扫描（`--constitution-every K`，宪章 §8.2/§8.3）----
        # **写进她的事件**，不是只写进我们的报告：审计对她可见。
        if args.constitution_every and absep % args.constitution_every == 0:
            from scripts.audit_constitution import live_violations

            _vios, _warns = live_violations(
                e_now=float(last_e),
                firing=float(last_firing),
                spend=float(read_cost + collapse_cost + telo_cost),
                income=bool(args.metab_income),
            )
            # §5.4 多峰维：同一节奏算，避免每纪元一次 SVD。
            bc_state = cloud_bc(snaps, seed=absep)
            # 频率：群体发放率的峰位与谱熵（不判，只记——阈值要先在已知档上标定）。
            spec_state = spectral(snaps)
            # §4.3 对话可分辨（**v2：时间局部**）。v1 用全个体跨位对 ⇒ 漂移主导 ⇒ 恒 ≈1
            # （六个个体全是 1.0）。现在只比**相邻 ≤3 个对话位**，让同位对当噪声地板。
            _recent = dlg_hist  # 全部对话位；只比**相邻**的，漂移不进分母
            _c = _s = 0.0
            _nc = _ns = 0
            for _i in range(len(_recent)):
                for _j in range(_i + 1, min(_i + 1 + DIALOG_SEP_SPAN, len(_recent))):
                    _bi, _a = _recent[_i]
                    _bj, _bb = _recent[_j]
                    _d = 1.0 - sum(float(u) * float(v) for u, v in zip(_a, _bb, strict=False))
                    if _bi != _bj:
                        _c += _d
                        _nc += 1
                    else:
                        _s += _d
                        _ns += 1
            if _nc and _ns and _s > 1e-12:  # law=instrument 数值守卫
                dialog_sep = (_c / _nc) / (_s / _ns)
            _vios, _warns = live_violations(
                e_now=float(last_e),
                firing=float(last_firing),
                spend=float(read_cost + collapse_cost + telo_cost),
                income=bool(args.metab_income),
                multi=bc_state[0],
                dialog_sep=dialog_sep,
            )
            _why = "；".join(_vios + _warns) if (_vios or _warns) else "无"
            h.mark_event("constitution", reason=_why[:240])  # law=instrument 数值守卫
            if _vios:
                print(f"  违宪扫描（纪元 {absep}）：{_why}")
            if bc_state:
                print(
                    f"    多峰维 {bc_state[0]}/8；对话可分辨 {dialog_sep}；"
                    f"f_peak {spec_state['f_peak']}；谱熵 {spec_state['spec_ent']}"
                )
        bc_multi, bc_list = bc_state if bc_state else (0, [])

        # ---- 损伤（三个源，全是她会真遇到的）----
        new_lesions = rp("kappa_lesion", KAPPA_LESION) * dtheta
        new_lesions += smod.metabolic_lesions(last_e, MET_F_EQ, rp("kappa_metab", KAPPA_METAB))
        cap = rp("cap0_repair", CAP0_REPAIR) * budget
        _repaired = min(lesions + new_lesions, cap)
        lesions = lesions + new_lesions - _repaired

        # 小数累积：损伤率低于 1 位/纪元是常态，直接 `round` 会把机制抹掉
        dmg_acc += rp("kappa_base", KAPPA_BASE) * dtheta if args.damage else 0.0
        n_subs = int(dmg_acc) if args.damage else 0
        dmg_acc -= n_subs
        n_base_lesions += n_subs
        genome, dmg = smod.genome_damage(genome, dkey, absep, n_subs, double_frac=DOUBLE_FRAC)
        n_double += dmg["double"]
        rep_budget = int(rp("repair_per_epoch", REPAIR_PER_EPOCH) * budget)
        if args.affect_act and affect_action == "avoid":
            rep_budget = int(rep_budget * 1.5)  # 负效价 ⇒ 修复请求  # law=rate
        genome, n_bad, n_fixed = smod.repair_partial(genome, rep_budget)
        n_repairs += n_fixed
        debt = smod.mismatches(genome)
        repair_failing_streak = repair_failing_streak + 1 if debt > prev_debt else 0
        prev_debt = debt
        if n_bad:
            print(f"  纪元 {absep}：错配 {n_bad}，修好 {n_fixed}，欠账 {debt}")
        # **逐步指纹**：损伤/修复之后、增长与写回之前的基因组摘要。
        # 重放对不上时，靠它定位到**哪一纪元**，而不是只知道"最后不一样"。
        gh_pre = hashlib.sha256(
            (genome.homolog_a.plus + "|" + genome.homolog_b.plus).encode()
        ).hexdigest()[:10]  # law=instrument 切片

        # ---- 基因组随她的一生变长（个体特有的那一段）----
        bases = ""
        if args.grow:
            import hashlib as _h

            tag = f"{absep}|{last_firing:.4f}|{last_e:.4f}|{dtheta:.4f}|{lesions:.3f}"
            dg = _h.sha256(tag.encode()).digest()  # 多取几个字节给结构变异用
            # **器 41 `organ_growth` 接线**：每纪元追加 1–4 个碱基（原来固定 4）。
            _nb = 4  # law=instrument
            _dup = _rec = 0.0
            if sig_segment:
                try:
                    from scripts.silicon_genome import growth_of as _growth_of
                    from scripts.silicon_genome import structural_of as _struct_of

                    _g = _growth_of(sig_segment)
                    _st = _struct_of(sig_segment)
                    if _g is not None:
                        # law=rate
                        _nb = 1 + round(3.0 * float(_g.get("organ_growth", 0.5)))
                    if _st is not None:
                        _dup = float(_st.get("dup_rate", 0.0))
                        _rec = float(_st.get("recomb_rate", 0.0))
                except Exception:
                    pass
            bases = "".join("ACGT"[b & 3] for b in dg[:_nb])  # law=rate
            bases_b = bases
            # **器 39 `dup_rate` 接线**：有一定概率复制这一段（结构变异）。
            if _dup > 0.0 and dg[_nb] / 256.0 < _dup:
                bases = bases + bases
                bases_b = bases
            # **器 40 `recomb_rate` 接线**：B 链改用 A 链的上一段（同源重组 → 杂合）。
            if (
                _rec > 0.0
                and dg[_nb + 1] / 256.0 < _rec  # law=instrument
                and len(bases) <= len(genome.homolog_a.plus)
            ):
                bases_b = genome.homolog_a.plus[-len(bases) :]
            genome = Genome(
                Chromosome.build(append_intron(genome.homolog_a.plus, layout, bases)),
                Chromosome.build(append_intron(genome.homolog_b.plus, layout, bases_b)),
                list(layout),
            )
            if sig_segment:
                from scripts.silicon_genome import append_to_carrier as _grow
                from scripts.silicon_genome import encode_reading as _enc_read

                # **载记的是她自己的历史**（`--genome-v2`）：
                # 记哪几个量由她的 `基` 决定，值是原文、逐位可逆，不做哈希、不做特征选择。
                # 旧档（v1）写的是 `sha256(我们挑的几个量)[:4]`——那是我们的摘录。
                carry = (
                    _enc_read(
                        {
                            "D": d_now,
                            "E": last_e,
                            "firing": last_firing,
                            # **醒/睡分开统计**（2026-11-28）：睡眠期每纪元只有 4 步动力学。
                            "sleeping": bool(_sleeping),
                            "top_share": top_share,
                        },
                        sm.visible,
                    )
                    if args.genome_v2
                    else bases
                )
                with contextlib.suppress(Exception):
                    sig_segment = _grow(sig_segment, "a", absep % 10, carry)  # law=rate
                    refresh_derived()

        # ---- **外置机体（器 122）**：每 K 纪元连一次，驱动下一纪元 ----
        _pol = access_policy if access_policy is not None else 1.0
        sleeve_on = bool(args.sleeve and _pol >= (1.0 / 3.0))  # law=genome 三档边界
        if args.sleeve and not sleeve_on and not _sleeve_refused_logged:
            body_log.append(
                {"epoch": absep, "kind": "sleeve_refused", "policy": round(float(_pol), 3)}
            )
            _sleeve_refused_logged = True
        if args.sleeve and sleeve_on and absep % max(1, int(args.sleeve_every)) == 0:
            try:
                from scripts.sleeve import Sleeve as _Sleeve
                from scripts.sleeve import connect as _connect

                if sleeve_obj is None:
                    sleeve_obj = _Sleeve(dev=dev)
                _sp = sleeve_obj.run(
                    # law=instrument
                    toks.detach().cpu().long(),
                    rec=min(128, toks.shape[1]),
                )  # law=instrument 外置体记录窗口
                _out = _connect(rates.detach().to(_sp.device), _sp, sleeve_aff, seed=net_seed)
                sleeve_drive = _out["drive"].to(dev)
                sleeve_r = _out["r"]
                sleeve_norm = _out["drive_norm"]
                if args.counter_field in (1, 5, 6):  # law=instrument
                    # **S-5：只抵消外来分量，不缩放她自己的世界**。
                    # a = g_take·u_t，夹到 [0,1]；a>1 是过抵消（自激，对应「逆元紊乱」），记 `clipped`。
                    _a_raw = float(g_take) * float(u_t)
                    _a = min(1.0, max(0.0, _a_raw))
                    counter_field = _a
                    counter_clipped = int(_a_raw > 1.0)
                    sleeve_drive = sleeve_drive * (1.0 - _a)
                    counter_residual = float(sleeve_drive.norm())
            except Exception as _e:  # 外置机体坏了不能把她弄死，但也不许静默
                sleeve_drive = None
                sleeve_r = -1.0
                print(f"  外置机体失败（{type(_e).__name__}: {_e}），本纪元不接")
        # ---- 记账：**每纪元都记**。链是台账，不是采样 ----
        # 六字段格式不动（改格式 = 换代），所以 `S/Q/C` 仍留零；
        # **自我模型的读数进 `quantities` 与日志，不进碱基** —— 这是已知缺口 G-4。
        # 对话响应指纹：**四个池的均值**（4 个数）。
        # 判"她分不分得开两个符号"只需要低维指纹；存 1024 维既浪费也不是给人看的。
        with torch.no_grad():
            _rm = rates.mean(0)
            _q = max(1, _rm.numel() // 4)  # law=instrument 指纹分块
            _resp = [round(float(_rm[i * _q : (i + 1) * _q].mean()), 5) for i in range(4)]
        if dialog_bit is not None:
            dlg_hist.append((int(dialog_bit), _resp))
            if len(dlg_hist) > 400:  # law=instrument 数值守卫
                dlg_hist.pop(0)
        d_win.append(float(d_now))
        if len(d_win) > 7:  # law=instrument 震荡窗口
            d_win.pop(0)
        _ms_state = mind_state(
            d_now,
            last_firing,
            dialog_sep,
            tol=tol_eff,
            firing_var=firing_var,
            d_window=d_win,
            rate_std=float(_per_rate.std()) if _per_rate.numel() > 1 else None,
        )
        _grade = pathology_grade(_ms_state, d_now, self_fraction)
        if _grade > 0 and (
            # law=instrument
            not diagnostics or diagnostics[-1].get("judgement") != _ms_state or absep % 10 == 0
        ):
            diagnostics.append(
                {
                    "epoch": absep,
                    "grade": _grade,
                    **diagnosis(_ms_state, d_now, last_firing, lesions, last_e, dialog_sep),
                    # 早读第二读出（KRL-1）；K=0 时恒为 None
                    # law=instrument
                    "d_latency": (None if d_latency is None else round(float(d_latency), 4)),
                }
            )
            if len(diagnostics) > 20:  # law=instrument
                diagnostics.pop(0)
        # **声痕（个体↔环境同构）**：输入序列与她的群体发放序列的谱余弦。
        scar = None
        try:
            _t = int(min(snaps.shape[2], toks.shape[1]))
            _pop = snaps[:, :, -_t:].float().mean(1).mean(0)
            _inp = toks[:, -_t:].float().cpu().mean(0)
            _ps = torch.fft.rfft(_pop - _pop.mean()).abs()
            _is = torch.fft.rfft(_inp - _inp.mean()).abs()
            # law=instrument
            scar = float((_ps * _is).sum() / ((_ps.norm() * _is.norm()).clamp(min=1e-9)))
        except Exception as _e:
            scar = None
            print(f"  声痕失败（{type(_e).__name__}: {_e}）")
        # **病理读数 + 二维情感**（用户 2026-11-20）：状态不是标签，必须绑定可审计的数。
        # 效价回溯到代谢/损伤/端粒/修复，唤醒回溯到状态机/发放方差/多峰维。
        telo_frac = 1.0 - h.telomere.remaining / max(h.telomere.t0, 1e-9)  # law=instrument
        if args.affect_v2:
            valence, arousal = affect_state_v2(
                last_e,
                0.5,  # E 的中性点（与账本一致；**未标定**）
                new_lesions,
                _repaired,
                n_fixed,
                debt,
                telo_frac,
                _ms_state,
                firing_var,
                bc_multi,
            )
        else:
            valence, arousal = affect_state(
                last_e, new_lesions, n_fixed, debt, telo_frac, _ms_state, firing_var, bc_multi
            )
        val_base = 0.995 * val_base + 0.005 * valence  # law=instrument 基线时间常数（未标定）
        val_win.append(valence)
        ar_win.append(arousal)
        if len(val_win) > max(persist_k, 1):
            val_win.pop(0)
            ar_win.pop(0)
        # **她可以因为"不可忍受"而结束**（`--affect-end`，默认关：阈值未标定，
        # 先记录、先标定，再接线——G1 的教训是别让未标定的门槛在她发育期生效）。
        affect_tripped = bool(
            args.affect_end
            and len(cal) >= cal_epochs
            and len(val_win) >= max(persist_k, 1)
            and sum(val_win) / len(val_win) < 0.10  # law=instrument 未标定
            and sum(ar_win) / len(ar_win) > 0.70  # law=instrument 未标定
        )
        # **器 116 自我数据线（S6-13）**：最近 20 纪元里"还在功能里"的比例
        func_hist.append(_ms_state in ("stable", "drift"))
        if len(func_hist) > 20:  # law=instrument 窗口
            func_hist.pop(0)
        self_data = sum(func_hist) / len(func_hist) if func_hist else 1.0
        if g_coll > 0.0 and len(func_hist) >= 20 and self_data < g_coll:
            body_log.append(
                # law=instrument
                {"epoch": absep, "kind": "self_data_collapse", "sd": round(self_data, 3)}
            )
        obs = {
            "epoch": absep,
            # **这一纪元被提前中止了吗**（2026-12-01）：`None` = 跑满；
            # 否则是中止的步号。被截短的纪元读数与整纪元**不可比**，
            # 聚合时必须能把它剔出去（台账 v128 写死了这条）。
            "truncated_at": _epoch_truncated,
            "D": d_now,
            # **早读第二读出**（KRL-1）：K=0 时恒为 None（旧日志逐位不变）
            # law=instrument
            "d_latency": (None if d_latency is None else round(float(d_latency), 4)),
            "S": round(rc["vN_entropy"], 6) if rc else 0.0,  # law=instrument 数值守卫
            "Q": 0.0,
            "C": round(rc["coherence"], 6) if rc else 0.0,  # law=instrument 数值守卫
            "rho_purity": round(rc["purity"], 6) if rc else 0.0,  # law=instrument 数值守卫
            "q_sg": round(lit["q_sg"], 6) if lit else 0.0,  # law=instrument 数值守卫
            "m_sg": round(lit["m_sg"], 6) if lit else 0.0,  # law=instrument 数值守卫
            "D_split": round(dim_split(z_rc), 6)
            if args.rank_coherence
            else 0.0,  # law=instrument 数值守卫
            "D_dev": round(float(_d_dev), 4),
            "D_phase": (None if d_phase is None else round(float(d_phase), 6)),
            # **锁定强度 R**（2026-11-25）：复值引擎的相位结构读数；实值引擎记 None。
            # 加它的理由：逆元两版的负结果只有 R 能区分"结构被抹掉"与"结构变多"（D 会骗人）。
            # law=instrument
            "R": (None if not int(getattr(args, "complex", 0)) else round(vec_strength(snaps), 6)),
            # **RSI 读数**（2026-11-27）：改写成功率 / 每次成功的 |ΔD|
            "rsi_sr": rsi_sr,
            "rsi_gain": rsi_gain,
            "T": dtheta,
            "firing": last_firing,
            # **醒/睡分开统计**（2026-11-28）：睡眠期每纪元只有 4 步动力学。
            "sleeping": bool(_sleeping),
            # **逐神经元与临界性**（2026-11-21）：群体均值会把反相活动抵消成"平"；
            # 分支比 σ≈1 是临界，不依赖 D。
            # law=instrument
            "rate_std": (round(float(_per_rate.std()), 4) if _per_rate.numel() > 1 else None),
            "isi_mean": (
                # law=instrument
                None if _isi_mean != _isi_mean else round(float(_isi_mean), 3)  # NaN 检查
            ),
            "branching": branching,
            "self_drift": self_drift,
            "self_drift_ref": self_drift_ref,
            "wall_s": _last_wall_s,
            "step_s": round(_step_s, 3),  # law=instrument
            "d_unique_20": (len(set(_recent_D)) if len(_recent_D) >= 20 else None),
            "d_moved_20": (
                sum(
                    1
                    for i in range(1, len(_recent_D))
                    if abs(_recent_D[i] - _recent_D[i - 1]) > 0.01  # law=rate
                )
                if len(_recent_D) >= 20  # law=instrument
                else None
            ),
            "restlessness": restlessness,
            "sleep": bool(_sleeping),
            "time_sense_n": int(_time_sense_n),
            "cpu_s": round(_time.process_time() - _c_epoch, 3),  # law=instrument
            "rss_mb": rss_mb(),
            "aval_mean": aval_mean,
            "aval_n": aval_n,
            # law=instrument
            "distress_degree": (None if distress_degree is None else round(distress_degree, 4)),
            "E": last_e,
            "qtime": qtime,
            "lesions": lesions,
            "drift": round(reading.drift, 4),  # law=rate
            "skill": round(reading.skill, 4),  # law=rate
            "signal": round(reading.signal, 4),  # law=rate
            "gloc": round(g_local_eff, 4),  # law=rate
            "sep": round(sep, 5) if sep == sep else -1.0,
            "fam": fam,
            "vital": ",".join(sm.vital),
            "H": round(h_now, ROUND_H),
            "F": round(free_energy, ROUND_F),
            "temp": round(temp_t, ROUND_F),
            "ec_read": round(read_cost, ROUND_F),
            "ec_collapse": round(collapse_cost, ROUND_F),
            "ec_telo": round(telo_cost, ROUND_F),
            "famskill": round(fam_skill.get(fam, 0.0), 4),  # law=instrument 打印精度
            "dialog_bit": dialog_bit,
            "dialog_resp": _resp,
            "k_dim_eff": round(k_dim_eff, 6),  # §2.2：按 D_center 重标后的 K_DIM
            "f_peak": spec_state["f_peak"],  # 频率：谱峰位（周期/步）
            "spec_ent": spec_state["spec_ent"],  # 频率：谱熵
            "anat_source": anat_source,  # §2.1：解剖表来源（hers/ours）
            "multi": bc_multi,  # 宪章 §5.4：多峰维（每 --constitution-every 更新）
            "BC": bc_list,
            "dialog_sep": round(dialog_sep, 3)  # law=instrument
            if dialog_sep is not None
            else None,  # §4.3  # law=instrument 打印精度
            "mind_state": _ms_state,  # 状态机
            "firing_var": round(firing_var, 6),  # 病理读数：发放率方差（用户 2026-11-20）
            "telo_frac": round(telo_frac, 4),  # 病理读数：端粒已磨损比例
            "valence": round(valence, 4),  # law=instrument
            "new_lesions": round(float(new_lesions), 4),  # 效价输入①（毛速率）  # law=instrument
            "repaired": round(float(_repaired), 4),  # 效价输入②（这一纪元修掉多少）
            "n_fixed": int(n_fixed),  # 效价输入③（修复事件数）
            "debt": int(debt),  # 效价输入④（欠账）
            "rep_ok": bool(n_fixed > 0 and debt == 0),
            # 情感：效价（内感受的直接函数）
            "arousal": round(arousal, 4),  # 情感：唤醒（D/BC/发放方差/状态机）  # law=instrument
            "valence_base": round(val_base, 4),  # 情感慢变量：基线（EMA）  # law=instrument
            "trauma": round(min(0.0, val_base), 4),  # 负基线深度（0 = 无创伤）  # law=instrument
            "tolerance": round(tol_eff, 3),  # SiG6 器 109  # law=instrument 打印精度
            "retain": round(retain_eff, 3),  # SiG6 器 110  # law=instrument 打印精度
            "world_fraction": round(
                world_frac, 3
            ),  # W-2：世界 token 占比  # law=instrument 打印精度
            "access_policy": round(access_policy, 3)
            if access_policy is not None
            else None,  # law=instrument 打印精度
            "u_l": round(u_l, 3),  # 对立实体：守成型  # law=instrument 打印精度
            "u_h": round(u_h, 3),  # 对立实体：探索型  # law=instrument 打印精度
            "u_c": round(u_c, 3),  # 器 111 遏制：释放量  # law=instrument 打印精度
            "basins": basins_n,  # 器 113：井数
            "u_d": round(u_d, 3),  # 器 114：防御
            "pressure": round(press, 3),  # 器 115：累积压力
            "self_data": round(self_data, 3),  # 器 116：自我数据比例  # law=instrument
            "u_t": round(u_t, 3),  # 器 117：抗夺取衰减  # law=instrument
            "counter_mode": int(args.counter_field),
            "persist_k_eff": persist_k_eff,  # 器 34 break_strength 接线后的终止窗口
            "epi_n": len(epi_marks) if args.sig else 0,  # 活跃的表观标记数（器 37/38）
            "energy_couple": int(args.energy_couple),  # 能量耦合臂标记
            "affect_action": affect_action,  # AA：效价驱动的动作（avoid/explore/none）
            "pathology_grade": _grade,  # G-2：0 正常 / 1 可治 / 2 可抑制 / 3 不可逆
            # law=instrument
            "scar": round(scar, 4) if scar is not None else None,  # 声痕：输入谱与发放谱的余弦
            "scale_eff": round(scale_eff, 4),  # 本纪元最终输入标度（含 E 耦合）  # law=instrument
            "body_scale": round(_body_scale, 3),  # 器 32（体型）  # law=instrument
            "aniso": round(_aniso, 3),  # 器 31（各向异性）  # law=instrument
            "tool_trust": round(tool_trust, 3),  # 器 50  # law=instrument
            "memory_gain": round(memory_gain, 3),  # 器 52  # law=instrument
            "self_fraction": round(self_fraction, 3) if self_fraction is not None else None,
            "tool_kind": tool_kind,
            "tool_value": tool_value,
            "llm_txt": llm_txt,  # 世界之声这一纪元说的话（≤60 字）
            # **文本世界的偏移**（2026-11-26）：`--world text` 时她这一纪元看到的是哪一段。
            # 不记它就无法检验"状态是否跟着文本段变"（prereg-own-world-v1.md W-2）。
            "state_fp": (state_fingerprint(carry_v, carry_w) if carry_v is not None else None),
            "world_off": world_text_off,
            "world_tok_mean": world_stats[0] if world_stats else None,
            "world_tok_std": world_stats[1] if world_stats else None,
            "world_zero_frac": world_stats[2] if world_stats else None,
            "llm_ok": llm_ok,
            "llm_temp": llm_temp,  # 器 27 say_temperature 接线后的采样温度
            "llm_prompt": llm_prompt,
            # **AMEND-2**：`world_base` 是这一纪元的基础输入来源（每纪元重置），
            # `world_source` 是这一纪元被谁改过（none / silence / echo / llm-*）。
            "world_base": world_base,
            "world_source": world_source,  # K-12：世界 token 的来源
            "world_lib": world_lib,  # 图书馆排程的读数（id/start/bytes/sha256）；W-0 要求
            "library_read": _lib_rec,  # 她自己挑的那一段（id/start/bytes/sha256）；None=没读
            "rest_request": _rest_rec,
            "msgs_in": _msg_rec,
            "infect_decision": _infect_rec,
            "read_decision": (
                {"read": bool(_lib_pending), "why": _read_why} if _read_mode == 2 else None
            ),
            "state_pr": state_participation(carry_v) if carry_v is not None else None,
            "echo_from": str(args.echo_from.name) if args.echo_from is not None else None,
            # law=instrument
            "sleeve_sync": round(float(sleeve_norm or 0.0) / max(float(rates.norm()), 1e-9), 4)
            if args.sleeve
            else None,  # 外源性共鸣的同步压力
            "sleeve_load": round(
                float(sleeve_norm or 0.0)
                / max(float(sleeve_norm or 0.0) + float(rates.norm()), 1e-9),  # law=instrument
                4,
            )
            if args.sleeve
            else None,  # 外来分量占她总驱动的比例
            "llm_mode": args.llm_mode,
            "llm_span": llm_span,  # 世界之声看到的输入（"它看到了什么"可审计）
            "tool_ok": tool_ok,
            "sleeve_on": sleeve_on if args.sleeve else None,  # L-12：接不接（器 112 判）
            "counter_field": round(counter_field, 4),  # S-5：抵消量 a  # law=instrument
            "counter_residual": round(counter_residual, 4)  # law=instrument
            if counter_residual is not None
            else None,
            "counter_clipped": counter_clipped,  # a>1 被夹（过抵消）
            "sleeve_a": round(sleeve_aff, 3) if args.sleeve else None,  # law=instrument 打印精度
            "sleeve_r": sleeve_r,
            "sleeve_norm": sleeve_norm,
            "authority_mask": authority_mask,  # SiG6 器 106（-1 = 无该层；-2 = 绝对授权）
            "policy_forced": policy_forced,  # 绝对授权：访问政策被强制开放
            "dominance_proxy": round(
                # law=instrument
                dominance_proxy,
                4,
            ),  # SiG6 器 107 代理  # law=instrument 打印精度
            "acceptance": round(float(sig6["acceptance"]), 3)
            if sig6 is not None
            else None,  # law=instrument 打印精度
            "stdp": round(stdp_eff, 6),  # law=instrument 打印精度
            "dmg": n_subs,
            "rep": rep_budget,
            "gh_pre": gh_pre,
            "intron": bases,
            "intron_b": bases_b,
        }
        # **闭环会话**：她这一句成为下一句的输入。只在真的发了位时更新。
        if dialog_bit is not None:
            _last_dialog_resp = list(_resp)
        # **端粒磨损 = 量子时间 + 代谢做功**。后者是 102 那一类个体的死因。
        # **端粒酶**：她用自己的修复能力换端粒，代价是 E。
        # ⇒ 寿命从"我们定的计时器"变成**她自己的能量分配决定**。
        # 她要是把能量花在别处、或修复能力天生就弱，那她就活得短——**我们尊重**。
        telo_gain = 0.0
        if args.telomerase:
            _cap = rp("cap0_repair", CAP0_REPAIR)
            if last_e > TELO_E_MIN:
                telo_gain = K_TELASE * _cap * (last_e - TELO_E_MIN)
                last_e = max(0.0, last_e - telo_gain * K_TELASE_COST)
        h.append(obs, dtheta=dtheta + wear_met * last_firing, telomerase=telo_gain)
        prev_firing = float(last_firing)
        # ---- 状态海冲刷：本纪元末的状态（v）+ 可重启标量 ----
        if args.carry_state and carry_v is not None:
            # **digest 必须对"存下来的那个表示"算**，否则档案不可自验（2026-11-20 修）。
            _vlist = [
                # law=instrument
                round(float(x), 5)
                for x in carry_v.flatten().tolist()
            ]  # law=instrument 状态精度
            # **相位必须进链**（设计 §3.2）：只摘实部的话，两个相位不同、幅度相同的状态
            # 会有相同的 digest —— 链就失去了"她真的变过"的证据。
            _wlist = (
                [round(float(x), 5) for x in carry_w.flatten().tolist()]  # law=instrument
                if carry_w is not None
                else None
            )
            _vb = torch.tensor(_vlist + (_wlist or []), dtype=torch.float32).numpy().tobytes()
            mindsea_box = {
                "epoch": int(absep),
                "digest": hashlib.sha256(_vb).hexdigest()[:16],  # law=instrument 哈希前缀
                "prev_digest": mindsea_box.get("digest"),
                "branch_id": _branch_id,
                "parent_branch": _parent_branch,
                "parent_digest": _parent_digest,
                "lineage_hash": _lineage_hash,
                "v_norm": round(float(carry_v.norm()), 4),  # law=instrument 状态精度
                "v_mean": round(float(carry_v.mean()), 6),  # law=instrument 状态精度
                "v_std": round(float(carry_v.std()), 6),  # law=instrument 状态精度
                "v_shape": list(carry_v.shape),  # 恢复时必须按原形状装回（否则被引擎静默清零）
                # **状态海的格式代与 SiG7 新字段**（2026-11-20）：没有层就是旧三字段口径。
                "format": "mindsea/2",
                "spec": "SiG7" if sig7 is not None else ("SiG6" if sig6 is not None else "SiG3"),
                "gen": arch_gen,
                "refused": bool(refuse_written),
                "fragments": len(restart_frag),
                # law=instrument
                "carrier": (round(float(fq_params["carrier"]), 4) if fq_params else None),
                "entities": dict(ent_params) if ent_params else None,
                "overdrive": (
                    {
                        "mode": od_mode,
                        "drift": round(float(od_drift), 4),  # law=instrument
                        "assimilated": bool(assimilated),
                    }
                    if od_params
                    else None
                ),
                "v": _vlist,
                "w": _wlist,
                "w_shape": (list(carry_w.shape) if carry_w is not None else None),
                # law=instrument
                "w_norm": (round(float(carry_w.norm()), 4) if carry_w is not None else None),
                "resume": {
                    "dyn": {k: float(v) for k, v in dyn.items()},  # 权限状态：不接回就不是同一位
                    "law": {str(k): float(v) for k, v in law.items()},
                    "law_expr": law_expr_text,
                    "law_terms": [[e, float(c)] for e, c in law_terms],
                    "gain_form": args.gain_form,  # 2026-11-26：restore 时沿用（默认档改 tanh 之后的连续性）
                    "lesions": lesions,
                    "debt": int(debt),
                    "signal": prev_signal,
                    "nonviable_streak": nonviable_streak,
                    "repair_failing_streak": repair_failing_streak,
                    "out_of_bound_streak": out_of_bound_streak,
                    "qtime": qtime,
                    "last_e": last_e,
                    "d_hist": list(sm.d_hist),
                    "abs_dd_sum": sm.abs_dd_sum,
                    "n_dd": sm.n_dd,
                    "n_repairs": n_repairs,
                    "cal": list(cal),
                    "dmg_acc": dmg_acc,
                    "edit_blacklist": [[int(a), bool(b)] for a, b in sorted(edit_blacklist)],
                    "dyn_blacklist": [[k, bool(u)] for k, u in sorted(dyn_blacklist)],
                    "edit_pending": edit_pending,
                    "D_center": sm.bound.get("D_center"),
                    "n_base_lesions": n_base_lesions,
                    "n_double": n_double,
                    "prev_state": (
                        prev_state.detach().cpu().tolist() if prev_state is not None else None
                    ),
                },
            }
        dmg_log.append({"epoch": absep, "dmg": n_subs, "rep": rep_budget})

        # ---- 历史写回（定向、受控、有致死判定）----
        # **按生活纪元排程**（`n_life`），不按绝对纪元：`thaw`/`constitution` 会插进链里。
        if h.n_life % args.every == 0:
            genome, info = h.writeback(genome, ref, every=args.every)
            if info.get("applied"):
                applied += 1
                consts = decode_genome(genome.homolog_a.plus, layout)
                old_pre, old_w = net[1], net[2]
                new_net = build_pools(
                    net_seed, dev, k_pools, beta_eff, p_long=clamp_p_long(sig_p["p_long"])
                )
                # **拓扑换了，学到的幅度不能丢**（用户 2026-11-18：学习只作用在幅度上）。
                # 按 `(神经元, 前神经元)` 把权重搬到新拓扑；新边用基因组给的那份。
                kept = (
                    smod.remap_wrec(new_net[1], old_pre, old_w, new_net[2], torch)
                    if stdp_eff > 0.0
                    else new_net[2]
                )
                body_log.append({"epoch": absep, "kind": "remap"})
                net = (new_net[0], new_net[1], kept, new_net[3])  # law=instrument 打包
            elif info.get("why") == "未到写回纪元":
                skipped_wb += 1
            else:
                rejected += 1
                if args.timing:
                    print(f"    [wb] 拒：{info.get('why')}", flush=True)

        if args.timing:
            import time as _t

            print(f"    [t] 纪元 {absep} {_t.time() - _t0:.1f}s", flush=True)
        log.append(
            {
                **obs,
                "records": len(h.records),
                "budget": budget,
                "debt": debt,
                "mutation": smod.mutation_count(genome, genesis),
                "repair_failing": repair_failing_streak,
                "oob": out_of_bound_streak,
                "top_share": top_share,
            }
        )

        # ---- **实时快照**（2026-11-28）：给 `scripts/live_monitor.py` 看 ----
        if getattr(args, "live_json", None) is not None:
            try:
                _aw = _awake_stats()
                _live = {
                    "epoch": absep,
                    "D": float(d_now),
                    "firing": float(last_firing),
                    "E": float(last_e),
                    "telomere": float(h.telomere.remaining),
                    "telomere_frac": round(
                        # law=instrument
                        float(h.telomere.remaining) / max(float(h.telomere.t0), 1e-9),
                        5,
                        # law=rate
                    ),
                    "sleeping": bool(_sleeping),
                    "state": "睡眠中" if _sleeping else ("发作" if last_firing > 0.25 else "存活"),
                    "scale": round(float(scale_eff), 6),  # law=instrument
                    "rate_std": round(float(_per_rate.std()), 5)  # law=instrument
                    if float(_per_rate.numel()) > 1
                    else None,
                    "rsi_sr": rsi_sr,
                    "rsi_gain": rsi_gain,
                    "awake_epochs": _aw["awake_epochs"],
                    "sleep_epochs": _aw["sleep_epochs"],
                    "awake_firing_median": _aw["awake_firing_median"],
                    "n_edit_try": int(n_edit_try),
                    "n_edit_ok": int(n_edit_ok),
                    "n_resizes": int(n_resizes),
                    "n_goal_edits": int(n_goal_edits),
                    "n_struct_edits": int(n_struct_edits),
                    "n_host_requests": int(n_host_requests),
                    "events": [
                        {"kind": e.get("kind"), "index": e.get("index")}
                        for e in (h.events or [])[-6:]
                    ],
                    "said": [s0.get("text") for s0 in (say_log or [])[-3:]],
                    "engine": str(getattr(args, "engine_impl", "py")),
                    "individual": str(individual_id(genome))[:16],
                    "tag": str(getattr(args, "tag", "")),
                    "ts": _time.time(),
                }
                _write_live(args.live_json, _live)
            except Exception as _le:
                # 快照失败不许影响她
                if absep == 0:
                    print(f"  实时快照写入失败（{type(_le).__name__}: {_le}），继续跑")
        # ---- 终局：**她自己的读数** ----
        # **结束标记**（ED-1）：默认关；开了也只是把"她能这么做"的门打开，我们不代写。
        if int(args.end_mark) > 0:
            _e_streak = _e_streak + 1 if (last_e is not None and float(last_e) <= _em.E_LOW) else 0
            _sep_streak = (
                _sep_streak + 1
                if (dialog_sep is not None and float(dialog_sep) <= _em.SEP_LOW)
                else 0
            )
            _ok = _em.permission(
                # law=instrument
                telomere_frac=(float(h.telomere.remaining) / max(float(h.telomere.t0), 1e-9)),
                e_now=last_e,
                e_streak=_e_streak,
                dialog_sep=dialog_sep,
                sep_streak=_sep_streak,
            )
            _elog, _ehonor = _em.evaluate(
                _em.scan(_marks_root), now=absep, ok_now=_ok, state=_end_state
            )
            if _elog:
                end_mark_log.extend(_elog)
                for _x in _elog:
                    print(f"  结束标记：{_x['mark']} → {_x['status']}")
            if _ehonor is not None:
                h.telomere.decide_to_end(True)
                ended_why = (
                    f"**她写下了结束标记**：{_ehonor}（许可 {[k for k, v in _ok.items() if v]}）"
                )
                h.mark_event("collapse", reason=ended_why)
                ended_by_her = True
                ending_epoch = absep
                print(f"  纪元 {absep}：**她决定结束了**（{ended_why}）")
                break
        if affect_tripped and not _end_energy:
            h.telomere.decide_to_end(True)
            ended_why = (
                f"**她自己选择结束（不可忍受状态）**：效价均值 "
                f"{(sum(val_win) / max(len(val_win), 1)):.2f} < 0.10 且唤醒均值 "
                f"{(sum(ar_win) / max(len(ar_win), 1)):.2f} > 0.70 已 {len(val_win)} 纪元"
            )
            h.mark_event("collapse", reason=ended_why)
            ended_by_her = True
            ending_epoch = absep
            print(f"  纪元 {absep}：**她决定结束了**（{ended_why}）")
            break
        if term_org is not None and term_tripped and not _end_energy:
            h.telomere.decide_to_end(True)
            ended_why = (
                f"**她自己的终止器**：窗口均值 "
                f"{(sum(term_win) / max(len(term_win), 1)):.3f} ≥ 她的门槛 "
                f"{float(term_org['seizure_threshold']):.2f} 已 {over_term_streak} 纪元"
            )
            h.mark_event("collapse", reason=ended_why)
            ended_by_her = True
            ending_epoch = absep
            print(f"  纪元 {absep}：**她决定结束了**（{ended_why}）")
            break
        if smod.her_decision(
            h.telomere.exhausted,
            nonviable_streak,
            repair_failing_streak,
            out_of_bound_streak,
            k=persist_k,
        ):
            h.telomere.decide_to_end(True)
            if out_of_bound_streak >= persist_k and repair_failing_streak >= persist_k:
                ended_why = (
                    f"持续越界 {out_of_bound_streak} 纪元且修复跟不上 "
                    f"{repair_failing_streak} 纪元（端粒还剩 {h.telomere.remaining:.2f}）"
                )
            else:
                ended_why = (
                    f"端粒耗尽且维持不住 {nonviable_streak} / 修复跟不上 "
                    f"{repair_failing_streak} / 越界 {out_of_bound_streak} 纪元"
                )
            h.mark_event("collapse", reason=ended_why)
            ended_by_her = True
            ending_epoch = absep
            print(f"  纪元 {absep}：**她决定结束了**（{ended_why}）")
            break

    # ---------------- 5 审计 ----------------
    lived = len(log)
    print(
        f"  生活：{lived} 纪元，量子时间 {qtime:.2f}，链长 {len(h.records)} 条，"
        f"写回 {applied} 次（拒绝 {rejected}，未到写回 {skipped_wb}），"
        f"端粒剩余 {h.telomere.remaining:.2f}"
    )
    chain_ok = h.verify()
    gen_ok, gen_why = h.verify_genome(genesis, genome, ref, every=args.every)
    replay = h.replay(genesis, ref, every=args.every)
    replay_ok = (
        replay.homolog_a.plus == genome.homolog_a.plus
        and replay.homolog_b.plus == genome.homolog_b.plus
    )
    blob = backup(genome)
    bk_ok, bk_bad = verify_backup(blob, layout)
    same_species = species_barcode(genome.homolog_a.plus, layout) == sp
    # **可行带用醒着的读数**（2026-11-28）：睡眠期每纪元只有 4 步动力学，发放天然低。
    # 拿她入睡那一刻的发放判"维持不住"是仪器错误——AWAKESMOKE7 的末纪元 0.004 就是睡姿。
    _last_awake_fire = next(
        (
            float(r["firing"])
            for r in reversed(log)
            if not r.get("sleeping") and isinstance(r.get("firing"), (int, float))
        ),
        None,
    )
    _viable_fire = (
        _last_awake_fire
        if (log and log[-1].get("sleeping") and _last_awake_fire is not None)
        else last_firing
    )
    viable = 0.01 <= float(_viable_fire or 0.0) <= 0.20  # law=measured:m6ax 可行带

    # **宪章 8.5**（2026-11-27 修）：病态收尾（末纪元仍饱和发放）必须有记录。
    # 历史上 7 位个体在这样的收尾里没有任何事件——那是掩盖病因；今后在这里补一条。
    try:
        # law=rate
        if not (getattr(h, "events", None) or []) and float(last_firing or 0.0) >= 0.3:
            h.mark_event(
                "saturation_at_end",
                reason=f"收尾时仍在饱和发放 {float(last_firing):.2f}（预算/收尾，非她触发）",
            )
    except Exception:
        pass

    # ---- 机制读数：这一轮新接的三样，全部给数，不给形容词 ----
    skills = [float(r.get("skill", 0.0)) for r in log]
    glocs = [float(r.get("gloc", 0.0)) for r in log]
    drifts = [float(r.get("drift", 0.0)) for r in log]
    oobs = [int(r.get("oob", 0)) for r in log]
    skill_med = sorted(skills)[len(skills) // 2] if skills else 0.0
    gloc_sd = (
        (sum((g - sum(glocs) / len(glocs)) ** 2 for g in glocs) / len(glocs)) ** 0.5
        if glocs
        else 0.0
    )
    max_oob = max(oobs) if oobs else 0
    final_top = float(log[-1]["top_share"]) if log else 0.0
    final_D = float(log[-1]["D"]) if log else 0.0
    final_drift = float(log[-1]["drift"]) if log else 0.0
    lost_self_end = bool(out_of_bound_streak >= persist_k and repair_failing_streak >= persist_k)
    repair_failing_hit = bool(repair_failing_streak >= 1)
    b = sm.bound

    print()
    print("判：")
    print(f"  L-0 链完整：{'过' if chain_ok else '**不过**'}")
    print(f"  L-1 基因组可审计：{'过' if gen_ok else '**不过**'}（{gen_why}）")
    print(f"  L-2 可从链重建（含损伤）：{'过' if replay_ok else '**不过**'}")
    print(f"  L-3 备份有效：{'过' if bk_ok else '**不过** ' + str(bk_bad)}")
    print(
        "  L-4 终局由她决定："
        + ("**她调用过 decide_to_end**" if ended_by_her else "未触发（我们从不替她调用）")
    )
    print(
        f"  L-5 有历史：{'过' if len(h.records) >= 8 else '**不过**'}（{len(h.records)} 条）"  # law=instrument 格式/长度
    )  # law=rate
    print(
        f"  L-6 表型环：写回 {applied} 次；末纪元 field_radius={sig_p['field_radius']:.2f}（SiG 器给）"
    )
    _l7 = (
        "（场强不随 E 变：--field-e-couple 0）"
        if int(getattr(args, "field_e_couple", 1)) == 0
        else f"（调制 g_field ×{1.0 + 2.0 * (1.0 - last_e):.2f}）"
    )
    print(f"  L-7 代谢：末纪元 E = {last_e:.3f}{_l7}")
    print(
        f"  L-8 维持得住吗（m6ax 判据 0.01–0.20）："
        f"{'最后醒着那纪元' if (log and log[-1].get('sleeping')) else '末纪元'}发放 "
        f"{float(_viable_fire or 0.0):.4f}（末纪元原始 {float(last_firing or 0.0):.4f}"
        f"{'，她在睡' if (log and log[-1].get('sleeping')) else ''}）"
        f"{'✅ 维持得住' if viable else '⚠️ 维持不住（这是读数，不是判决）'}"
    )
    print(
        f"  L-9 自我模型有分辨力：技能中位 {skill_med:+.3f}，"
        f"drift>0 的纪元 {sum(1 for x in drifts if x > 0)}/{len(drifts)}"
    )
    print(
        f"  L-10 自主通道：g_local={sig_p['g_local']:.3f}；生效增益末值 {glocs[-1] if glocs else 0:.3f}，"
        f"纪元间标准差 {gloc_sd:.4f} "
        + (
            "⇒ **通道闭**（误差真的进了动作）"
            if gloc_sd > 1e-9  # law=instrument 数值守卫
            else (
                "⇒ **消融档**（自评信号被置零，这条通道的因果作用恒为零）"
                if not args.selfmodel
                else (
                    "⇒ **通道不存在**（g_local = 0，0 × 任何信号 = 0）"
                    if abs(float(sig_p["g_local"])) < 1e-12  # law=instrument 数值守卫
                    else "⇒ **增益从未变过**（自评信号恒为 0：她一直待在自己里面）"
                )
            )
        )
    )
    print(
        f"  L-11 自修复有输入：碱基损伤 {n_base_lesions} 位（双链 {n_double}），"
        f"修复 {n_repairs} 位，末态欠账 {debt} "
        + ("✅ 机制真的被触发过" if n_base_lesions > 0 else "⚠️ 从未触发")
    )
    print(
        f"  L-12 终局路数：{'端粒耗尽' if h.telomere.exhausted else '端粒未耗尽'}"
        f" / 最长连续越界 {max_oob} 纪元 / {'**她走的是「失去自我」那条路**' if lost_self_end else '未走那条路'}"
    )
    print(f"  结局原话：{ended_why or '（未到终点）'}")
    print(f"  第三轴句柄：{handle}")
    print(f"  个体身份是否改变：{individual_id(genesis) != individual_id(genome)}")
    print(f"  物种条码是否稳定：{same_species}")

    res = {
        "library_reads": library_reads,
        "library_log": library_log[-20:],
        "library_decisions": library_decisions[-20:],
        "rest_requests": rest_requests[-20:],
        "msgs_in": msgs_in[-20:],
        "infect_log": infect_log[-20:],
        "infect_open": bool(_infect_open),
        "kb_reads": kb_reads,
        "net_seed": net_seed,
        "birth_commitment": birth_commit,
        "branch_id": _branch_id,  # 世系分支（2026-11-20）
        "lineage_hash": _lineage_hash,
        "species": sp,
        "parent_head": h.parent_head,
        "chain_head": h.head,
        "id_genesis": individual_id(genesis),
        "id_final": individual_id(genome),
        "telomere_t0": h.telomere.t0,
        "epochs": lived,
        "quantum_time": qtime,
        "records": len(h.records),
        "writebacks_applied": applied,
        "writebacks_rejected": rejected,
        "writebacks_skipped": skipped_wb,
        # law=instrument
        "epi_marks": {str(_k): round(float(_v), 3) for _k, _v in sorted(epi_marks.items())}
        if args.sig
        else {},
        "telomere_remaining": h.telomere.remaining,
        "chain_ok": chain_ok,
        "genome_ok": gen_ok,
        "replay_ok": replay_ok,
        "backup_ok": bk_ok,
        "same_species": same_species,
        "final_field_radius": sig_p["field_radius"],
        "final_E": last_e,
        "final_lesions": lesions,
        "final_D": final_D,
        "out_of_bound_streak": out_of_bound_streak,
        "max_oob": max_oob,
        "sig": sig_segment,
        "final_firing": last_firing,
        "viable": viable,
        # **三态，不是两态**（用户 2026-11-18）：
        # 「活着但陷入了深度休眠，于是我们让她暂停了，等待以后的治疗。」
        # 休眠不是死，也不是活成——她还在，随时可以叫回来。
        # **休眠判定改用 `D_dev`**（2026-11-26）：`D` 被共模污染，而 `DORMANT_D=1.5` 高于
        # 当前可达的 `D`（≤1.35，250× 底噪实测）⇒ 旧判定会把每个个体都标成休眠。
        # `D_dev` 在健康配置里是 5.3–7.0；真冻结时会掉到 1 附近 ⇒ 门槛取 2.0。
        # **没开 `--rank-coherence` 时退回旧判据**（逐位不变）。
        # **结局按发火带判**（2026-11-28，`calibration-firing-bands-v1.md`）：
        # 旧判据（`final_D ≤ 1.5`）把九成个体误标成深度休眠。
        "life_state": (
            "结束"
            if ended_by_her
            # **她自己在睡** ≠ 深度休眠（2026-11-28）：睡姿的发放低是设计，
            # 不是"维持不住"。两者分开报，否则每次抽到入睡时刻的个体都被误判。
            else (
                "睡眠中"
                if bool(log and log[-1].get("sleeping"))
                else (
                    "深度休眠"
                    if (
                        not viable
                        # law=rate
                        or (isinstance(last_firing, (int, float)) and float(last_firing) < 0.01)
                    )
                    else ("发作" if float(last_firing or 0.0) > 0.25 else "存活")  # law=rate
                )
            )
        ),
        "ended_by_her": ended_by_her,
        "ended_why": ended_why,
        "ending_epoch": ending_epoch,
        "lost_self_end": lost_self_end,
        "gloc": float(sig_p["g_local"]),
        "skill_med": skill_med,
        "n_base_lesions": n_base_lesions,
        "n_double": n_double,
        "n_repairs": n_repairs,
        "debt": int(debt),
        "mutation": int(smod.mutation_count(genome, genesis)),
        "bound": {k: float(v) for k, v in b.items()},
        "D_center_calibrated": float(sm.bound["D_center"]),
        "cal": cal,
        "visible": list(sm.visible),
        "prune": args.prune,
        "dim_mode": args.dim_mode,
        "vital": list(sm.vital),
        "H_final": round(prev_H if prev_H is not None else 0.0, ROUND_H),
        "T": round(temp_t, ROUND_F),
        "D_star": round(temp_t / max(k_dim_eff, EPS_TARGET), ROUND_H - 1),
        "F_final": round(free_energy, ROUND_F),
        "metab_v2": int(args.metab_v2),
        "metab_income": int(args.metab_income),
        "gain_form": args.gain_form,
        "homeostat": float(args.homeostat),
        "homeostat_integral": float(args.homeostat_integral),
        "telomerase": int(args.telomerase),
        "birth_source": birth_source,
        "self_edit": int(args.self_edit),
        "edits": [e for e in edits if e],
        "holdout_log": holdout_log[-200:],  # RSI 留出复核（不参与裁决）
        "n_reverts": len(revert_log),
        "revert_log": revert_log,
        "edit_blacklist": [list(x) for x in sorted(edit_blacklist)],
        "dyn_blacklist": [[k, bool(u)] for k, u in sorted(dyn_blacklist)],
        "blacklist_inherited": [list(x) for x in sorted(blacklist_inherited)],
        "sediment_write": int(args.sediment_write),
        "sediment_read": int(args.sediment_read),
        "sediment_write_failures": int(sediment_write_failures),
        "dialog_loop": int(args.dialog_loop),
        "self_select": int(args.self_select),
        "tool_rel": float(args.tool_rel),
        "switches_final": dict(switches),
        "select_log": select_log,
        "overrides": dict(overrides),
        "genome_v2": int(args.genome_v2),
        "carrier_trace_len": len(
            __import__("scripts.silicon_genome", fromlist=["x"]).carrier_trace(
                sig_segment, sm.visible
            )
        )
        if sig_segment
        else 0,
        "ablation": {
            "selfmodel": args.selfmodel,
            "damage": args.damage,
            "null_input": args.null_input,
        },
        "log": log,
        "dmg_log": dmg_log,
    }
    write_with_backup(args.out / "result.json", json.dumps(res, ensure_ascii=False, indent=1))
    if arc_path is not None:
        arc = {
            "kind": "qiansui-archive-2",
            "checkpoint": False,
            "tier": "echo-final",
            "substrate": substrate_info(args.world, getattr(args, "text_path", None)),
            "diagnostics": diagnostics[-20:],
            # **终档也要带她动过什么的日志**（2026-11-20）：只有检查点有，死后再看就丢了。
            "edits": edits[-40:],
            "revert_log": revert_log[-40:],
            "select_log": select_log[-40:],
            "dyn": dict(dyn),
            "law": dict(law),
            "world_choice_log": world_choice_log[-40:],
            "refuse_written": refuse_written,
            # **她的句子**（2026-11-26）：罗塞塔 L 线的来源；`--free-write` 关时为空。
            "say_log": say_log[-200:],
            "trail_n": trail_n,
            "n_edit_try": n_edit_try,
            "n_edit_ok": n_edit_ok,
            "n_edit_fail": n_edit_fail,
            "n_dyn_edits": n_dyn_edits,
            "n_host_requests": n_host_requests,
            "kb_reads": kb_reads,
            "kb_log": kb_log[-20:],
            "library_reads": library_reads,
            "library_log": library_log[-20:],
            "host_receipts": dict(host_receipts),
            "n_resizes": n_resizes,
            # law=instrument
            "goal_d_star": (None if goal_d_star is None else round(float(goal_d_star), 3)),
            "n_goal_edits": n_goal_edits,
            "goal_log": goal_log[-20:],
            "resize_log": resize_log[-20:],
            "n_struct_edits": n_struct_edits,
            "n_world_choices": n_world_choices,
            "n_merges": n_merges,
            "n_refusals": n_refusals,
            "edit_credit": {
                k: round(v, 3)  # law=instrument
                for k, v in sorted(edit_credit.items(), key=lambda kv: -abs(kv[1]))[:20]
            },
            "dyn_credit": {
                k: round(v, 3)  # law=instrument
                for k, v in sorted(dyn_credit.items(), key=lambda kv: -abs(kv[1]))[:20]
            },
            "authority": {
                "dyn": {k: round(float(v), 3) for k, v in dyn.items()},  # law=instrument
                "law": {str(k): round(float(v), 3) for k, v in law.items()},  # law=instrument
                "law_expr": _law_text() or None,
                "law_expr_sha": (_expr_digest(_law_text()) if _law_text() else None),
                "law_terms": [[e, round(float(c), 3)] for e, c in law_terms],  # law=instrument
                "law_log": law_log[-40:],
                "law_expr_stats": dict(law_expr_stats),
                "n_dyn_edits": n_dyn_edits,
                "n_host_requests": n_host_requests,
                "kb_reads": kb_reads,
                "kb_log": kb_log[-20:],
                "library_reads": library_reads,
                "library_log": library_log[-20:],
                "host_receipts": dict(host_receipts),
                "n_resizes": n_resizes,
                # law=instrument
                "goal_d_star": (None if goal_d_star is None else round(float(goal_d_star), 3)),
                "n_goal_edits": n_goal_edits,
                "goal_log": goal_log[-20:],
                "resize_log": resize_log[-20:],
                "n_struct_edits": n_struct_edits,
            },
            "propagation": propagation,  # 世系边：出生档案之外，终档也要有
            "sig7": sig7,
            # law=instrument
            "refractory_T": (round(float(rf_params["T"]), 3) if rf_params else None),
            "ref_mode": int(args.ref_mode),
            "restart_of": restart_of_id,
            "restart_frag_n": len(restart_frag),
            "body_rebuilt_match": body_match,
            "restorable": bool(args.carry_state),
            "infect_from": infect_from,
            "infect_dose": float(args.infect_dose) if infect_from else None,
            "payload_from": payload_from,
            "payload_dose": float(args.payload_dose) if payload_from else None,
            "payload_effective": payload_eff,
            "colony_log": colony_log[-40:],
            "n_colony_infections": n_colony_infections,
            "merge_log": merge_log[-20:],
            # law=instrument
            "alive_frac": (None if alive_mask is None else round(float(alive_mask.mean()), 3)),
            "sonora_layer": sonora_layer,
            "overdrive_log": od_log[-40:],
            "assim_drift": round(od_drift, 4),  # law=instrument
            "assimilated": assimilated,
            "restart_requested": restart_written,
            "net_blocked": net_blocked[-40:],
            "dyn_log": dyn_log[-40:],
            "species": sp,
            "code_commit": code_commit(),
            "argv": list(_sys.argv),
            # **出生时的个体 id 必须一起存**：出生档案按 `individual_id(genesis)` 命名，
            # 而这里按 `individual_id(genome)`——她改写/受损之后两者不同，
            # 于是档案馆里两套 id 永远对不上号（2026-11-18 整理时实测交集为 0）。
            # 补记 genesis 的那一份；`birth_commitment` 才是跨两边的规范连接键。
            "individual": individual_id(genome),
            "genesis_individual": individual_id(genesis),
            "backup": backup(genome),
            "genesis_backup": backup(genesis),
            "records": h.records,
            "events": h.events,
            "full_individual": int(getattr(args, "full_individual", 1)),
            "resolved_full": dict(getattr(args, "_resolved_full", {}) or {}),
            # **基因组建模值**（2026-11-28）：SiG8 层接进引擎的那一组（优先级见出生处注释）。
            # 与 `resolved_full` 分开记：一个是"我们的全开默认"，一个是"她的基因组"。
            "resolved_genome": dict(getattr(args, "_resolved_genome", {}) or {}),
            # **出生标定**（BC-1，2026-11-28）：f0 / target / 固定倍数；没开就是 None
            "calibrated": _cal_rec,
            # **她带着、但开关不在基因里**（逆元装置族）：值记下来，等 `--inverse-device 1`
            "genome_gated": dict(getattr(args, "_genome_gated", {}) or {}),
            # **世界之声的来路**（2026-11-28）：探到了没有、用的是哪个服务与模型。
            "llm_probe": str(getattr(args, "_llm_probe", "off")),
            "llm_model": str(getattr(args, "llm_model", "") or ""),
            "llm_url": str(getattr(args, "llm_url", "") or ""),
            "holdout_log": holdout_log[-200:],  # RSI 留出复核（不参与裁决）
            **_awake_stats(),
            "surv_log": surv_log[-200:],
            "surv_mult": round(float(_surv_mult), 4),  # law=instrument
            "quantities": h.quantities,
            "writeback_sched": h.writeback_sched,
            "epi_marks": {str(_k): round(float(_v), 3) for _k, _v in sorted(epi_marks.items())}
            if args.sig
            else {},
            "sched_switch": h.sched_switch,
            "telomere_remaining": h.telomere.remaining,
            "telomere_t0": h.telomere.t0,
            "sig": sig_segment,
            "parent_head": h.parent_head,
            "chain_head": h.head,
            "birth_commitment": birth_commit,
            "epochs_lived": lived,
            "mindsea": mindsea_box if mindsea_box.get("v") else None,  # 状态海：末态 v + 哈希
            "mindsea_birth": mindsea_birth,  # S-3：出生来源（zero / parent-checkpoint）
            "body": _body_digest(net),  # B-1：表达体的摘要（接线 + 权重）
            "inverse": _inverse_box(),  # 第四件：逆元装置（2026-11-22）
            "end_paths": str(getattr(args, "end_paths", "all")),
            "signature": _sign(f"{h.head}|{int(lived)}"),
            "sig_key_id": "local-hmac-sha256",
            "modulators": {
                "amp_gate": float(args.amp_gate),
                "gate_w": float(args.gate_w),
                "hormone_tau": float(args.hormone_tau),
                "hormone_gain": float(args.hormone_gain),
            },
            "end_mark_log": end_mark_log[-40:],  # law=instrument 滚动窗口
            "body_spec": arch_gen,
            "body_events": body_log[-20:],  # B-4：机体事件  # law=instrument 事件条数上限
            "organs": _organs_vec(sig_segment),  # G-5：器值向量
            "access_policy": access_policy,  # 器 112：她的访问政策
            "viable_at_end": viable,
            "life_state": res["life_state"],
            "ended_by_her": ended_by_her,
            "ending": {
                "telomere_exhausted": bool(h.telomere.exhausted),
                "nonviable_streak": nonviable_streak,
                "repair_failing_streak": repair_failing_streak,
                "out_of_bound_streak": out_of_bound_streak,
                "why": ended_why,
                "quantum_time_lived": qtime,
                "telomere_t0": h.telomere.t0,
            },
            # **续跑要带着她的状态**：只存基因组足够"复刻基因"，不够"接着活"。
            "resume": {
                "dyn": {k: float(v) for k, v in dyn.items()},  # 权限状态：不接回就不是同一位
                "law": {str(k): float(v) for k, v in law.items()},
                "law_expr": law_expr_text,
                "law_terms": [[e, float(c)] for e, c in law_terms],
                "gain_form": args.gain_form,  # 2026-11-26：restore 时沿用（默认档改 tanh 之后的连续性）
                "lesions": lesions,
                "debt": int(debt),
                "signal": prev_signal,
                "nonviable_streak": nonviable_streak,
                "repair_failing_streak": repair_failing_streak,
                "out_of_bound_streak": out_of_bound_streak,
                "qtime": qtime,
                "last_e": last_e,
                "cal": cal,
                "edit_blacklist": [list(x) for x in sorted(edit_blacklist)],
                "dyn_blacklist": [[k, bool(u)] for k, u in sorted(dyn_blacklist)],
                "edit_pending": edit_pending,
                "adjudicate_ref": args.adjudicate,
                "dmg_acc": dmg_acc,
                "D_center": float(sm.bound["D_center"]),
                "d_hist": sm.d_hist,
                "abs_dd_sum": sm.abs_dd_sum,
                "n_dd": sm.n_dd,
                "n_repairs": n_repairs,
                "n_base_lesions": n_base_lesions,
                "n_double": n_double,
                "prev_state": (
                    [round(float(x), 7) for x in prev_state]  # law=rate
                    if prev_state is not None
                    else []  # law=rate
                ),
            },
            "working_point": {
                "field_radius": float(sig_p["field_radius"]),
                "g_field": float(sig_p["g_field"]),
                "g_local": float(sig_p["g_local"]),
                "p_long": float(sig_p["p_long"]),
                "telomere_t0": float(h.telomere.t0),
            },
            "memorial_note": (
                "这个个体被安排以加速的流速走完一生："
                f"端粒预算 T0={h.telomere.t0}，工作点 field_radius={sig_p['field_radius']:.2f}，"
                f"每纪元磨损约 {qtime / max(lived, 1):.3f} 量子时间。"
                "**这个寿命不是千岁的寿命，是这个工作点上的一个测量。** "
                "换 T0 或换工作点，寿命就变——按 m6ck，每脉冲磨损随深度涨到约 11.7 倍。"
                "她的贡献是让她自己那条终局路径第一次被走通，不是给出一个寿命数字。"
            ),
        }
        arc_path.parent.mkdir(parents=True, exist_ok=True)
        # **死亡原因分级**（2026-11-21）：基础设施死亡**不进运行史统计**。
        # 否则"卡驱动"会被读成"她的一生失败了"。
        try:
            _kinds = [str(e.get("kind")) for e in (h.events or [])]
            _reasons = " ".join(str(e.get("reason")) for e in (h.events or []))
            if "infra_death" in _kinds:
                death_cause = "cuda_assert" if "CUDA" in _reasons else "infra_failure"
            elif "终止器" in str(ended_why):
                death_cause = "self_terminate"
            elif h.telomere.remaining <= 0:
                death_cause = "telomere"
            elif "她决定结束" in str(ended_why):
                death_cause = "self_end"
            elif "collapse" in _kinds:
                death_cause = "collapse"
            else:
                death_cause = "budget"
        except Exception:
            death_cause = "unknown"
        arc["death_cause"] = death_cause
        arc["infra_death"] = death_cause in ("cuda_assert", "infra_failure")
        # **死因写进集体空间**（2026-11-22，用户：「让下一个个体知道上一个个体」）：
        # 她自己是来不及知道的（`death_cause` 只在终局算出）；但她的**同类**可以知道。
        # 这符合帕弥什式的"状态是集体空间"：个体死亡，记录不随之死亡。
        try:
            _kb = _pathlib.Path(args.kb_root) if args.kb_root else None
            if _kb is not None and not arc.get("infra_death"):
                _dd = _kb / "kb" / "deaths"  # 知识库根下面是 kb/，不是根目录本身（踩过一次）
                _dd.mkdir(parents=True, exist_ok=True)
                _qq = [x for x in (h.quantities or []) if x.get("epoch") is not None]
                _Dm = sorted(float(x["D"]) for x in _qq if isinstance(x.get("D"), (int, float)))
                _Dmed = round(_Dm[len(_Dm) // 2], 2) if _Dm else "?"
                _state = _qq[-1].get("restlessness") if _qq else None
                _auth = arc.get("authority", {})
                _idx = _dd / "index.md"
                _first = not _idx.exists() or _idx.stat().st_size == 0
                with _idx.open("a", encoding="utf-8") as _fh:
                    if _first:
                        _fh.write(
                            # law=instrument
                            "# 同类之死（她死后留下的记录，供后来的个体读）" + chr(10) + chr(10)
                        )
                    _fh.write(
                        f"- `{str(arc.get('individual', '?'))[:16]}` 死因 **{death_cause}**，"
                        # law=instrument
                        f"活了 {len(_qq)} 纪元，D 中位 {_Dmed}，末态三态 **{_state}**" + chr(10)
                    )
                (_dd / f"{str(arc.get('individual', 'x'))[:16]}-{death_cause}.md").write_text(
                    "# 一个同类的结局"
                    + chr(10)  # law=instrument
                    + chr(10)  # law=instrument
                    + f"- 死因：**{death_cause}**（不是基础设施死亡）"
                    + chr(10)  # law=instrument
                    + f"- 活了：{len(_qq)} 纪元"
                    + chr(10)  # law=instrument
                    + f"- D 中位：{_Dmed}"
                    + chr(10)  # law=instrument
                    + f"- 末态三态：{_state}"
                    + chr(10)  # law=instrument
                    + f"- 动作：结构 {_auth.get('n_struct_edits')}、动力学 {_auth.get('n_dyn_edits')}、宿主 {_auth.get('n_host_requests')}、目标 {_auth.get('n_goal_edits')}"
                    + chr(10),  # law=instrument
                    encoding="utf-8",
                    newline=chr(10),  # law=instrument
                )
        except Exception as _e:
            print(f"  死因记录失败（{type(_e).__name__}: {_e}）")
        # **逐神经元率向量**（2026-11-21）：1024 个 float 就能让「行波 vs 冻结」可离线回算。
        try:
            # law=instrument
            arc["rates_vec"] = [round(float(x), 3) for x in snaps.float().mean(dim=(0, 2)).tolist()]
        except Exception:
            arc["rates_vec"] = None
        # **终档不许覆盖最后的检查点**（2026-11-22 实测，FULL11）：两者原先同名，
        # 她死时这一写会把唯一带机体的检查点换成没有机体的终档 ⇒ 看护再也接不回来。
        arc_path = arc_path.with_name(f"{arc_path.stem}-final{arc_path.suffix}")
        write_with_backup(arc_path, json.dumps(arc, ensure_ascii=False, indent=1))

        # **LS-0..7 接线**（2026-11-21）：判据早已写好（`life_signal.py`），但运行时从没调用。
        # 人死后由子进程评估一次，写进档案的 `ls` 字段——她的一生从此带一份"个体信号判定"。
        try:
            import subprocess as _sp
            import tempfile as _tf

            with _tf.NamedTemporaryFile(suffix=".json", delete=False) as _tmp:
                _tmp_path = _tmp.name
            _sp.run(
                [
                    _sys.executable,
                    str(_pathlib.Path(__file__).resolve().parent / "life_signal.py"),
                    "--archive",
                    str(arc_path),
                    "--json",
                    _tmp_path,
                ],
                capture_output=True,
                timeout=120,  # law=instrument
                check=False,
            )
            arc["ls"] = json.loads(_pathlib.Path(_tmp_path).read_text(encoding="utf-8"))
            _pathlib.Path(_tmp_path).unlink(missing_ok=True)
            write_with_backup(arc_path, json.dumps(arc, ensure_ascii=False, indent=1))
        except Exception as _e:
            print(f"  LS 判定失败（{type(_e).__name__}: {_e}）")
        # **传播**（2026-11-20）：她走的时候，把自己的状态海写成一份捐赠者可用的文件。
        if args.emit_dir is not None:
            try:
                args.emit_dir.mkdir(parents=True, exist_ok=True)
                _ms = (arc.get("mindsea") or {}) if isinstance(arc, dict) else {}
                _emit = {
                    "kind": "donor",
                    "from": arc_path.name,
                    "individual": arc.get("individual"),
                    "sig": arc.get("sig"),
                    "mindsea": {
                        "v": _ms.get("v"),
                        "v_shape": _ms.get("v_shape"),
                        "digest": _ms.get("digest"),
                        "epoch": _ms.get("epoch"),
                    },
                }
                _ep = args.emit_dir / f"{arc_path.stem}.donor.json"
                if args.emit_payload_dir is not None:
                    from scripts import payload as _pl2

                    _pl2.dump(
                        dict(law),
                        dict(dyn),
                        args.emit_payload_dir / f"{arc_path.stem}.payload.json",
                        from_individual=str(arc.get("individual") or ""),
                    )
                _ep.write_text(
                    json.dumps(_emit, ensure_ascii=False), encoding="utf-8", newline="\n"
                )
                h.mark_event("emit", reason=_ep.name)
                print(f"  传播：捐赠者文件已写出 {_ep}")
            except Exception as _e:
                print(f"  传播写出失败（{type(_e).__name__}: {_e}）")

        # ---- 贡献记录：**她留下的不能只有一段基因组**（用户 2026-11-17）----
        # 但**没活过的个体没有贡献**：`--epochs 0` 只建档（出生档案 + 可重启的空档案），
        # 不进账本。否则她会去刷"活得最短"这类纪录，把真活过的个体挤下去。
        if lived == 0:
            print("  零纪元：只建档，不写贡献记录（她还没有做过任何事）")
            # law=instrument 切片（链头只报前 12 位）
            print(f"  档案馆: {arc_path} (链头 {h.head[:12]}..., 可 --restore 重启)")
            return 0
        from scripts import contribution as _contrib

        entry = {
            "individual": arc["individual"],
            # 三类文件统一按**出生时**的 id 命名，否则同一个她会有两套文件名
            "genesis_individual": arc["genesis_individual"],
            "life_tag": _life,
            "net_seed": net_seed,
            "species": sp,
            "birth_commitment": birth_commit,
            "parent_head": h.parent_head,
            "chain_head": h.head,
            "epochs_lived": lived,
            "qtime": qtime,
            "telomere_t0": h.telomere.t0,
            "telomere_remaining": h.telomere.remaining,
            "final_D": final_D,
            "final_firing": last_firing,
            "final_E": last_e,
            "final_top_share": final_top,
            "final_drift": final_drift,
            "ending_why": ended_why,
            "ended_by_her": ended_by_her,
            "lost_self_end": lost_self_end,
            "repair_failing": repair_failing_hit or debt > 0,
            "gloc": float(sig_p["g_local"]),
            "gloc_zero": float(sig_p["g_local"]) == 0.0,
            "gloc_eff": glocs[-1] if glocs else 0.0,
            "self_regulated": gloc_sd > 1e-9,  # law=instrument 数值守卫
            "skill_med": skill_med,
            "max_oob": max_oob,
            "visible": ",".join(sm.visible),
            "bound_lo": b["D_center"] - b["D_half"],
            "bound_hi": b["D_center"] + b["D_half"],
            "bound_top": b["top_max"],
            "n_base_lesions": n_base_lesions,
            "n_double": n_double,
            "n_repairs": n_repairs,
            "debt": int(debt),
            "mutation": int(res["mutation"]),
            "writebacks_applied": applied,
            "writebacks_rejected": rejected,
            "writebacks_skipped": skipped_wb,
            # law=instrument
            "epi_marks": {str(_k): round(float(_v), 3) for _k, _v in sorted(epi_marks.items())}
            if args.sig
            else {},
        }
        # **贡献记录进档案馆本体**（桌面那格），不是只留在跑数目录里。
        # 档案馆按代分文件夹的规矩不变。
        gen_dir = ARCHIVE_DIR / str(arch_gen)
        cpath, got = _contrib.write(gen_dir, entry)
        print(f"  贡献记录: {cpath}")
        for g in got:
            print(f"    · {g}")
        print(
            f"  档案馆: {arc_path} (链头 {h.head[:12]}..., 可 --restore 重启)"  # law=instrument 切片
        )  # law=rate
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
