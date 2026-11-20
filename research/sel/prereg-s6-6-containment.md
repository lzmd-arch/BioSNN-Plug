# 预注册 S6-6：器 111 `containment`（遏制）——把"压住"变成她的基因

**判据（写死）**：两档 `containment` 下，**释放事件次数**不同（≥2×）；
释放事件必须入档；释放不改变终局判据（终止器/端粒仍归她）。

**机制**：内部压力 `pressure = max(0, (firing − f_target)/f_target)`；
`cap = 0.6 + 0.4·v`（0.6–1.0）。`pressure > cap` ⇒ 记一条 `release` 事件，
当纪元把抑制放宽（`g_field_eff × 0.9`）以打破锁死；`pressure > 1.0` ⇒ 交给终止器。
**不改变**：终止判据、端粒、损伤。
