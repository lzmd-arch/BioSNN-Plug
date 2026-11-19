# 预注册 F-3b：**状态延续**是不是 `D` 的杠杆？

**缘起（F-3 的事后发现，post-hoc）**：F-3 两臂（**开 `--carry-state`**、无对话）的 `D≈5.7`，
而长命个体（**关 carry-state**、每纪元新状态、且有对话探针）非对话 `D` 只有 1.3–2.1。
⇒ 候选解释：**跨纪元的状态延续本身就是高 `D` 的来源**。

## 设计（两臂，各 25 纪元）

- 同基因组（`--net-seed 11`）、同网络种子、`--organs 29`、世界 = 合成族、**对话关**；
- 其它旗与 F-3 相同（`--homeostat 1.0 --attend 1 --stdp 1 --self-edit 1 --selfmodel 1 --telomerase 1 --metab-income 1 --constitution-every 5`）；
- C 臂：`--carry-state 1`；D 臂：`--carry-state 0`。

## 判据（先写死）

- **F3b-1**：`median(D_carry) ≥ 2 × median(D_no-carry)` ⇒ **状态延续是高 `D` 的杠杆**；
- **F3b-2**：差值 <20% ⇒ 延续不是杠杆，回去查探针与衰老；
- **F3b-3（辅助）**：报告两臂的 `multi`、`f_peak`、`E`、`mind_state`。

## 诚实边界

- 只测"有无延续"，不测延续的**机制**（v 的初值、不应期、痕迹的贡献）；
- 25 纪元、单种子；结论只对这套配置。
