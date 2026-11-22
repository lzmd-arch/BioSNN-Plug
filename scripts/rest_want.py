"""她**要不要休息**：由她自己的状态决定（2026-11-23）。

用户：「所有语言、记忆的相关模块全部开放给她。在她可以活着且交流前，任何限制都是空谈。」

`sleep` 是她的第一个真正的 performative：说出来就改变世界（输入清零、端粒消耗降到 30%）。
写端一直是空的——这里接上。规则写死、无随机数：

```
刚休息过（< 20 纪元）        → 不休息
没力气（E < 0.25）           → 休息
太老（端粒余量 < 0.20）      → 休息
难受得厉害（比自己的基线低 0.35）→ 休息
否则                          → 还撑得住
```
"""

from __future__ import annotations

REST_EPOCHS = 10


def should_rest(
    *,
    energy: float,
    telo_frac: float,
    valence: float,
    val_base: float,
    epochs_since_rest: int,
    e_min: float = 0.25,
    telo_min: float = 0.20,
    pain_drop: float = 0.35,
    refractory: int = 20,
) -> tuple[bool, str]:
    if int(epochs_since_rest) < int(refractory):
        return False, "刚休息过"
    if float(energy) < float(e_min):
        return True, "没力气"
    if float(telo_frac) < float(telo_min):
        return True, "太老"
    if (float(valence) - float(val_base)) < -float(pain_drop):
        return True, "难受得厉害"
    return False, "还撑得住"
