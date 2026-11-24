# 预注册：五颗 inert 器补机制（S6-8 / S6-11..S6-14）

**用户**：「五颗 inert 器，补上机制。」
**总规矩**：每颗都要有"值 → 行为 → 读数"，并且**先在已知档上标定再判定**。

| 编号 | 器 | 机制 | 读数 | 判据 |
| :--- | :--- | :--- | :--- | :--- |
| **S6-8** | 113 `basin_count` | 场内多井项：`cur -= depth·sin(π·n·v)`，`n=1+round(3v)` | `basins`、`multi` 占用 | 两档 ⇒ `multi` 占用分布不同（≥1.5×） |
| **S6-11** | 114 `defense_gain` | **变化率防御**：`u_d = g_d·tanh(\|Δfiring\|/f)`，`g_field ×(1+u_d)` | `u_d` | 两档 ⇒ 对同一次扰动的 `u_d` 响应不同（≥2×） |
| **S6-12** | 115 `pressure_rate` | **压力累积**：`press = 0.9·press + g_p·max(0, f−f*)`；遏制用它；释放时 `press×=0.5` | `pressure`、release 次数 | 两档 ⇒ 释放次数不同（≥2×） |
| **S6-13** | 116 `collapse_share` | **自我数据线**：`self_data` = 最近 20 纪元里处于 stable/drift 的比例；`< 阈值` ⇒ 记 `self_data_collapse` | `self_data`、事件 | 两档 ⇒ 声明纪元不同 |
| **S6-14** | 117 `takeover_resist` | **抗夺取**：`dominance_proxy < 1−r` 时按缺口**衰减输入**：`scale ×(1−0.5u_t)` | `u_t` | 两档 ⇒ `u_t` 与 `scale` 的衰减不同 |

**不做**：不改变终止判据、不改端粒；所有新量先记数、不设绝对阈值。
