"""SiG7 的运行时：把档②的十六项接上（2026-11-20）。

纯函数优先——「先写形状，再写机制」：这些函数只做决策，不做 I/O，
`life_run.py` 负责状态与档案。默认参数等于旧行为，所以对没有 SiG7 的个体零影响。

覆盖：
- 暗能：双模切换、反噬、同化
- 意识体：池数 / 抑制 / 适应速率
- 重启：碎片
- 频率：载波目标、回音量化（索诺拉保真度）
- 升格：权重敏感度
"""

from __future__ import annotations

import math

# ---------------------------------------------------------------- 暗能


def overdrive_step(
    mode: str,
    valence: float,
    params: dict,
    *,
    enter_below: float = -0.25,
    exit_above: float = -0.05,
) -> tuple[str, bool]:
    """她这一纪元要不要切换模式。返回 (新模式, 是否发生了切换)。

    **她的规则**（写死）：
    - 常态 → 暗能态：效价低于 `enter_below`（难受得受不了）；
    - 暗能态 → 常态：效价高于 `exit_above`（缓过来了）；
    - 迟滞带是刻意的：避免每纪元来回切（切换有代价）。
    """
    if mode == "normal" and valence < enter_below:
        return "overdrive", True
    if mode == "overdrive" and valence > exit_above:
        return "normal", True
    return mode, False


def overdrive_effects(mode: str, params: dict, epochs_in_mode: int) -> dict:
    """这一纪元暗能态带来的增益与代价（常态时全 0）。"""
    if mode != "overdrive":
        return {"gain": 1.0, "backlash": 0.0, "assimilation": 0.0}
    gain = float(params.get("gain", 1.0))
    # **反噬随使用时长上升**：不是常数，这是"身体不能长时间承受"
    backlash = float(params.get("backlash", 0.0)) * (1.0 + 0.02 * max(0, epochs_in_mode))
    assim = float(params.get("assimilation", 0.0))
    return {"gain": gain, "backlash": backlash, "assimilation": assim}


def assimilation_drift(drift: float, rate: float, threshold: float = 0.5) -> tuple[float, bool]:
    """同化累积。返回 (新漂移, 是否越阈)。越阈 = 她已经被暗能改变。"""
    d = drift + rate
    return d, d >= threshold


# ---------------------------------------------------------------- 意识体


def entity_params(ent: dict, k_pools: int) -> dict:
    """把 `entities_of` 的读数变成引擎参数。没有实体层 ⇒ 原样返回。"""
    if not ent:
        return {"k": int(k_pools), "g_inh": 0.0, "eta_gain": -1.0}
    k = max(int(k_pools), int(ent.get("count", 1)))
    return {
        "k": k,
        "g_inh": float(ent.get("inhibition", 0.0)),
        "eta_gain": float(ent.get("adapt_rate", 0.0)) or -1.0,
    }


def entities_oscillating(freq_peak: float, nyquist: float = 0.5, tol: float = 0.05) -> bool:
    """H-21 的读数：谱峰离开 Nyquist 才算实体在竞争，不是不应期交替。"""
    return abs(float(freq_peak) - float(nyquist)) > float(tol)


# ---------------------------------------------------------------- 重启


def fragment_ids(v: list[float], rate: float, span: int, vocab: int = 64) -> list[int]:
    """从旧意识海向量里取一段"残像"（重启后的碎片）。"""
    if not v or rate <= 0.0 or span <= 0:
        return []
    n = max(0, min(int(span), int(len(v) * max(0.0, min(1.0, rate)))))
    if n == 0:
        return []
    lo, hi = min(v), max(v)
    rng = (hi - lo) or 1.0
    out = [int((x - lo) / rng * (vocab - 1)) for x in v[-n:]]
    return out


# ---------------------------------------------------------------- 频率 / 索诺拉


def sonora_levels(fidelity: float) -> int:
    """索诺拉保真度 → 量化级数（高保真 32 级，低保真 2 级）。"""
    return max(2, round(2 + 30 * max(0.0, min(1.0, fidelity))))


def echo_quantize(
    v: list[float], levels: int, span: int, keep: float = 1.0, mode: str = "head"
) -> list[int]:
    """把一段向量按 `levels` 量化成 token（保真度越低，世界越粗、**留下的越少**）。

    `keep`：保留多长一段（`tacet` 层只留轮廓，其余补 0）。
    """
    if not v or span <= 0 or levels < 2:
        return []
    keep = max(0.0, min(1.0, float(keep)))
    seg = v[-int(span) :]
    if not seg:
        return []
    n_keep = max(1, round(len(seg) * keep))
    lo, hi = min(seg), max(seg)
    rng = (hi - lo) or 1.0
    kept = keep_window(seg, n_keep, mode)
    out = [int((x - lo) / rng * (levels - 1)) for x in kept]
    return out + [0] * (len(seg) - n_keep)


def keep_window(seg: list[float], n_keep: int, mode: str = "head") -> list[float]:
    """从一段里挑 `n_keep` 个留下。三种挑法：

    - `head`：末段（最近的世界）——**回音**用；
    - `spread`：等间隔抽样（保留整体形状）——**残响**用；
    - `var`：方差最大的连续窗口（最能把族分开的那一段）——**残象**用。
    """
    if n_keep >= len(seg):
        return list(seg)
    if n_keep <= 0:
        return []
    if mode == "spread":
        step = len(seg) / float(n_keep)
        return [seg[min(len(seg) - 1, int(i * step))] for i in range(n_keep)]
    if mode == "var":
        best, best_v = 0, -1.0
        for i in range(0, len(seg) - n_keep + 1):
            w = seg[i : i + n_keep]
            m = sum(w) / len(w)
            v = sum((x - m) ** 2 for x in w) / len(w)
            if v > best_v:
                best, best_v = i, v
        return list(seg[best : best + n_keep])
    return list(seg[-n_keep:])


def sonora_mode(layer: str) -> str:
    """三层各自挑哪一段：回音=末段、残响=等间隔、残象=方差最大的窗口。"""
    return {"echo": "head", "reverb": "spread", "tacet": "var"}.get(str(layer), "head")


def sonora_keep(layer: str) -> float:
    """三层的"留下多少"：回音全留、残响六成、残象三成。"""
    return {"echo": 1.0, "reverb": 0.6, "tacet": 0.3}.get(str(layer), 1.0)


def carrier_match(freq_peak: float, carrier: float, tol: float = 0.05) -> bool:
    """T6 的读数：她现在的谱峰是否还在自己的载波附近。"""
    return abs(float(freq_peak) - float(carrier)) <= float(tol)


# ---------------------------------------------------------------- 升格


def ascension_score(w: float, sensitivity: float) -> float:
    """权重 → 选择分数。`sensitivity=0` ⇒ 全部 1（等于随机选）；=1 ⇒ 纯 W。"""
    s = max(0.0, min(1.0, float(sensitivity)))
    if s <= 0.0:
        return 1.0
    return math.exp(s * math.log(max(1e-9, float(w))))


def stagnation_demote(history: list[float], patience: int) -> bool:
    """连续 `patience` 代最高权重不增 ⇒ 该支降级。"""
    if len(history) <= int(patience):
        return False
    window = history[-(int(patience) + 1) :]
    return all(window[i + 1] <= window[i] for i in range(len(window) - 1))


def merge_ready(
    top_share: float,
    streak: int,
    consent: float,
    k_pools: int,
    n_merged: int,
    alive_frac: float,
    *,
    share_thr: float = 0.8,
    hold: int = 20,
    consent_thr: float = 0.5,
    floor: float = 0.5,
) -> bool:
    """她能不能吞掉最弱的那个实体。四条同时成立：
    长期主导（份额 ≥ `share_thr` 连续 `hold` 纪元）、**她同意**（`merge_consent`）、
    还有可吞的池、吞完**至少剩 `floor` 的神经元**（不许把自己吞没）。"""
    if k_pools <= 1 or n_merged >= k_pools - 1:
        return False
    if top_share < share_thr or streak < hold or consent < consent_thr:
        return False
    return alive_frac - 1.0 / max(1, k_pools) >= floor


def entities_active(
    off_nyquist: float,
    d_median: float,
    oscillation_share: float,
    *,
    thr_off: float = 0.5,
    d_min: float = 1.5,
    osc_min: float = 0.10,
) -> bool:
    """H-21 的三条同时成立，才算"实体真的在竞争"：
    谱峰离开 Nyquist（不是不应期交替）、维度没塌、状态里有振荡。"""
    return off_nyquist >= thr_off and d_median >= d_min and oscillation_share >= osc_min


def fragment_cadence(rate: float, base: int = 16) -> int:
    """碎片多久落一次：留得越多，落得越勤（rate=0 ⇒ 从不；rate=1 ⇒ 每纪元）。"""
    r = max(0.0, min(1.0, float(rate)))
    if r <= 0.0:
        return 0
    return max(1, round(base * (1.0 - r)))


def sonora_layers(fidelity: float) -> tuple[str, int]:
    """索诺拉的三级语义（鸣潮：回音 > 残响 > 残象），返回 (层名, 量化级数)。

    - **回音**（fidelity ≥0.66）：完整；级数 = 标准；
    - **残响**（0.33–0.66）：衰减；级数减半；
    - **残象**（<0.33）：只剩轮廓；级数再减半，最低 2 级。
    """
    f = max(0.0, min(1.0, float(fidelity)))
    lv = sonora_levels(f)
    if f >= 0.66:
        return "echo", lv
    if f >= 0.33:
        return "reverb", max(2, lv // 2)
    return "tacet", max(2, lv // 4)


def pick_by_credit(
    keys: list[str],
    credit: dict[str, float],
    rng: float,
    *,
    explore: float = 0.3,
    bonus: float = 0.05,
) -> str:
    """按她自己的改写信用选下一个动作。

    - 有信用记录的键排在前面（`credit + bonus`，bonus 给未试过的键一点探索空间）；
    - `rng`（0–1 的随机数）小于 `explore` ⇒ **纯随机**（保证她不会锁死在一条路上）。
    """
    if not keys:
        return ""
    if rng < explore:
        k = int(rng / max(explore, 1e-9) * len(keys)) % len(keys)
        return keys[k]

    def score(k: str) -> float:
        return float(credit.get(k, 0.0)) + (bonus if k not in credit else 0.0)

    return max(keys, key=score)


def update_credit(credit: dict[str, float], key: str, moved: float, *, alpha: float = 0.3) -> None:
    """验证结果回填：`moved > 0` = 朝她想要的方向动了。"""
    old = float(credit.get(key, 0.0))
    credit[key] = (1.0 - alpha) * old + alpha * float(moved)


def blend_state(
    donor: list[float], dose: float, shape: tuple[int, ...] | None = None
) -> list[float]:
    """**感染**：把捐赠者的意识海按 `dose` 混进初始状态。

    - `dose=0` ⇒ 全零（旧行为）；`dose=1` ⇒ 整个是捐赠者的；
    - 形状不符时按最短长度截断/补零，**不报错**（跨代档案形状会变）。
    """
    a = max(0.0, min(1.0, float(dose)))
    n = 1
    if shape:
        for d in shape:
            n *= int(d)
    out = [0.0] * n
    for i in range(min(n, len(donor))):
        out[i] = a * float(donor[i])
    return out


def rank_transfer(weak: list[float], donor: list[float], dose: float) -> list[float]:
    """**按秩传递**：把受体的分布对齐到捐赠者，但保留受体自己的排名结构。

    为什么不用"混入均值"：把池里的每个值都拉向一个标量，等于**抹掉池内的结构**，
    多个池很快就变得一样 ⇒ 维度塌缩（CO1 实测 D=1.07）。
    这里换成：受体第 k 小的值 → 捐赠者第 k 分位的值，再按 `dose` 混合。
    """
    if not weak or not donor:
        return list(weak)
    a = max(0.0, min(1.0, float(dose)))
    w_sorted = sorted(weak)
    d_sorted = sorted(donor)
    idx = {v: i for i, v in enumerate(w_sorted)}
    target = [
        d_sorted[min(len(d_sorted) - 1, int(i * len(d_sorted) / max(1, len(w_sorted))))]
        for i in range(len(w_sorted))
    ]
    out = []
    for v in weak:
        t = target[idx[v]]
        out.append((1.0 - a) * float(v) + a * float(t))
    return out
