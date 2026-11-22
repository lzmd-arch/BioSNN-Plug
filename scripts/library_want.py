"""她**要不要读**：由她自己的状态决定，不是我们定的时刻表。

规则（写死、无随机数，可复算）：

```
样本不足（<10 纪元）      → 不读
没力气（E < 0.30）        → 不读
难受（效价比**自己的基线**低 0.20 以上） → 不读  ← 痛苦时她收缩，不向外求
没有不懂的地方（信号 ≤ 她自己历史的中位） → 不读
刚读过（距上次 < 10 纪元）→ 不读
否则                       → 读
```

**为什么是这几项**：读是"求信息"的动作。求信息要有**不懂**（信号高）与**余力**（E 够、不痛），
而且不能无休止地读（不应期）。**阈值写在代码里、不是变量**——她的基因组里还没有这几个数，
在长出来之前，先把规则本身立住，并把每次判断的理由记下来。
"""

from __future__ import annotations


def _median(xs: list[float]) -> float:
    v = sorted(float(x) for x in xs if x == x)
    if not v:
        return 0.0
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def should_read(
    *,
    signal: float,
    signal_hist: list[float],
    valence: float,
    val_base: float,
    energy: float,
    epochs_since_read: int,
    warmup: int = 10,
    e_min: float = 0.30,
    pain_drop: float = 0.20,
    refractory: int = 10,
) -> tuple[bool, str]:
    """返回 (读不读, 理由)。理由要进她的纪元记录——判读时要能回答"她为什么那一刻读"。"""
    if len(signal_hist) < int(warmup):
        return False, "样本不足"
    if energy < float(e_min):
        return False, "没力气"
    # **相对自己的基线**判"难受"（2026-11-23）：她的效价长期是负的（实测 −0.4 ~ −0.8），
    # 用绝对阈值会让她一辈子都不读——那是又一个"阈值量纲对不上"的坑（同 `world_choice`）。
    if (float(valence) - float(val_base)) < -float(pain_drop):
        return False, "难受"
    if signal <= _median(signal_hist):
        return False, "没有不懂的地方"
    if int(epochs_since_read) < int(refractory):
        return False, "刚读过"
    return True, "不懂且有余力"
