# 罗塞塔三线：覆盖状态

扫描到 **25699** 个事件（A 审计线）。

| 事件类 | 数量 |
| :--- | ---: |
| edit | 14854 |
| constitution | 6886 |
| host_request | 1886 |
| veto | 936 |
| tool | 280 |
| goal_edit | 279 |
| struct_edit | 220 |
| law_expr_edit | 199 |
| readout_stall | 86 |
| thaw | 25 |
| collapse | 16 |
| infra_death | 12 |
| restart_requested | 9 |
| assimilated | 4 |
| refusal_written | 4 |
| infect | 2 |
| merge | 1 |

- **S 状态线**（能按纪元对回 `D/firing/E`）：**14866/25699**
- **L 语言线**（她对这件事的指称）：**0/25699**——她还没有嘴（`--free-write` 未开，或该纪元没有她的句子）
- **confirmed（A+S+L 三线全齐）**：**0/25699**——三线确认才落锤；在第三条线存在之前，一切都只是假设

## 判读（写死）

- **只有 A 线** = 可审计，不可读；
- **A + S** = 可读的因果事件（**锚点**：她改了、方向可验证）；
- **A + S + L** = 她的**罗塞塔时刻**；出现第一条，就必须单独记档。

## 锚点检查：她的否决

`veto` 事件是用户点名的「第一行平行文本」（器 0–3、方向、否决）。
现状：否决**只记了器与方向**，没有记当时的 `D/E/firing`，也没有记后果——
所以那 936 条否决目前**连 A+S 都不完整**。补法见 `design-rosetta.md` §四。
