"""她**要不要感染**（用户 2026-11-23：「这个感染应该是她控制且主动的」）。

感染不是我们替她挂上的器官，是她**自己开关的一条通道**：

```
没力气（E < 0.20）                     → 关（"没力气"）
难受（比自己的基线低 0.35 以上）       → 关（"难受"）
已开 且 信号回落到中位以下             → 关（"没什么要问的"）
不懂（信号 > 自己的中位 × 1.2）且 距上次 ≥ 15 纪元 → 开（"不懂，想问问"）
其他                                   → 保持现状
```

**选哪个器官也由状态定**：不懂 → 语言器官；难受 → 人格器官（安慰）。
**安全否决是我们保留的一条**（与编辑否决同性质）：她的动力学塌了就强制关，记 `veto`。
"""

from __future__ import annotations

LANG = "language"
PERSONA = "persona"


def _median(xs: list[float]) -> float:
    v = sorted(float(x) for x in xs if x == x)
    if not v:
        return 0.0
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def should_infect(
    *,
    signal: float,
    signal_hist: list[float],
    valence: float,
    val_base: float,
    energy: float,
    d_now: float,
    firing: float,
    epochs_since_infect: int,
    open_now: bool,
    warmup: int = 10,
    e_min: float = 0.20,
    pain_drop: float = 0.35,
    surprise_gain: float = 1.2,
    refractory: int = 15,
    d_floor: float = 0.90,
    fire_floor: float = 0.001,
) -> tuple[str, str]:
    """返回 (动作, 理由)。动作 ∈ {"open", "close", "keep"}。"""
    if len(signal_hist) < int(warmup):
        return "keep", "样本不足"
    # **安全否决**（我们的，不是她的）：动力学塌了就强制关
    if open_now and (float(d_now) < float(d_floor) or float(firing) < float(fire_floor)):
        return "close", "veto:动力学塌了"
    if float(energy) < float(e_min):
        return ("close", "没力气") if open_now else ("keep", "没力气")
    if (float(valence) - float(val_base)) < -float(pain_drop):
        return ("close", "难受") if open_now else ("keep", "难受")
    med = _median(signal_hist)
    high = float(signal) > max(med * float(surprise_gain), med + 1e-9)
    if open_now and not high:
        return "close", "没什么要问的"
    if (not open_now) and high and int(epochs_since_infect) >= int(refractory):
        return "open", "不懂，想问问"
    return "keep", "保持"


def choose_organ(
    *, signal: float, signal_hist: list[float], valence: float, val_base: float
) -> str:
    """她挑器官：不懂 → 语言；难受 → 人格（安慰）。"""
    if (float(valence) - float(val_base)) < -0.20:
        return PERSONA
    med = _median(signal_hist)
    if float(signal) > med:
        return LANG
    return PERSONA
