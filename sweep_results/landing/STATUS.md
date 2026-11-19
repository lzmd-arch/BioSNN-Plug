# 设计落地矩阵

**已落地 11 / 23**。判据：接线 + 读数 + 审计 + `do` 记录。

| 编号 | 设计 | 状态 |
| :--- | :--- | :--- |
| G-a | 器 118 `prune_rate` 接线 | ⬜ 未落地 |
| G-b | 器 109 `tolerance` 接线（mind_state 用它） | ⬜ 未落地 |
| G-c | 器 110 `forget_rate` 接线 | ⬜ 未落地 |
| G-d | 器 111 `containment` 接线 | ⬜ 未落地 |
| G-e | SiG6 六值进档案 | ✅ 已落地 |
| G-f/M-a | 器 112 `access_policy` 接线 | ⬜ 未落地 |
| — | SiG6 层存在（`sig6_of`） | ✅ 已落地 |
| M-b | `world_fraction` 入档 | ⬜ 未落地 |
| M-c | `self_fraction` 账本 | ⬜ 未落地 |
| M-d | 四态审计（alive/shell/ghost） | ✅ 已落地 |
| B-a | 机体事件进检查点（`body_events`） | ⬜ 未落地 |
| B-b | 机体审计脚本 | ✅ 已落地 |
| B-c | 完整权重存档（`archived: true` 路径） | ⬜ 未落地 |
| K-1 | 授权升级（器 106 生效） | ✅ 已落地 |
| K-2 | `unobservable` 状态 | ⬜ 未落地 |
| K-5 | 废数据收容所 | ✅ 已落地 |
| K-6 | 四态进审计 | ✅ 已落地 |
| W-1 | 对话是**加法**（不覆盖世界） | ⬜ 未落地 |
| W-2 | `world_fraction` 记录 | ⬜ 未落地 |
| I-1 | 称呼规则（文档） | ✅ 已落地 |
| B-2 | 恢复写明机体重建 | ✅ 已落地 |
| G-4 | `thaw` 接缝 | ✅ 已落地 |
| M-1 | 诊断格式（文档） | ✅ 已落地 |

## 未落地的（按清单顺序做）

- **G-a** 器 118 `prune_rate` 接线
- **G-b** 器 109 `tolerance` 接线（mind_state 用它）
- **G-c** 器 110 `forget_rate` 接线
- **G-d** 器 111 `containment` 接线
- **G-f/M-a** 器 112 `access_policy` 接线
- **M-b** `world_fraction` 入档
- **M-c** `self_fraction` 账本
- **B-a** 机体事件进检查点（`body_events`）
- **B-c** 完整权重存档（`archived: true` 路径）
- **K-2** `unobservable` 状态
- **W-1** 对话是**加法**（不覆盖世界）
- **W-2** `world_fraction` 记录
