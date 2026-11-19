# G 出生规格：三件同级组件在出生那一刻要**完备到什么程度**

**用户**：「优化到 G 这一分支出生时就能用到完备的多的全部系统。」
**原则**：**完备 ≠ 全开**。每件必须"接线 + 读数 + 审计 + `do` 记录"；
未测的机制**不进**（死旋钮红线）；她的器官值**来自基因组**，不来自我们的旗。

---

## 一、出生时**无条件完备**的（仪器与记录，与她的基因无关）

| 系统 | 出生默认 | 现在 |
| :--- | :--- | :--- |
| 意识海检查点（v/digest/resume） | 每 `--archive-every` | ✅ |
| 出生来源 `mindsea_birth` | `zero` / `parent` | ✅ |
| `thaw` 接缝（含"机体重建"声明） | 每次恢复 | ✅ |
| 机体摘要 `body`（digest/shape/archived） | 每检查点 | ✅ |
| 状态机 `mind_state` + 频率 `f_peak/spec_ent` | 每扫描纪元 | ✅ |
| 违宪扫描写进她的事件 | 每 `K` 纪元 | ✅ |
| **`world_fraction`** | **每纪元** | ⬜ 待落地（M-b） |
| **机体事件 `body_events`** | 每检查点 | ⬜ 待落地（B-a） |
| **改写日志**（epoch/organ/want/before/after/moved） | 每检查点 | ⬜ 待落地（B-4） |
| **器值向量**（G-5） | 每检查点 | ⬜ 待落地 |

## 二、出生时**由她的基因组决定**的（三块）

### 基因组（SiG6）
| 器 | 出生时 | 判据 |
| ---: | :--- | :--- |
| 106 `authority_scope` | ✅ 已接 | S6-1 |
| 107 `dominance_gain` | ✅ 已接 | S6-2 |
| 108 `acceptance` | ✅ 已接 | S6-3（已验） |
| 109 `tolerance` | ⬜ 解冻后接 | 先标定 `dialog_sep` |
| 110 `forget_rate` | ⬜ 解冻后接 | d_hist 半衰期 |
| 111 `containment` | ⬜ **单独预注册** | 模式切换次数 |
| 112 `access_policy` | ⬜ 解冻后接 | 封闭档不装载 |
| 118 `prune_rate` | ⬜ 解冻后接 | digest 变化率 |
| 119 `sleeve_affinity` | ⏸ 等 0.5B 接口 | — |
| 120 `repair_priority` | ⏸ 候选 | — |

### 意识海
- `--carry-state 1` **默认开**（F-3b：1.92×，最强单杠杆）；
- 112 访问权在 `--restore` 与审计读取处生效；
- `self_fraction`（M-c）：只在恢复时记账，不设阈值；
- 四态 + 状态机照旧。

### 表达体
- 机体摘要与"重建声明"照旧（B-2）；
- `prune_rate` 归她（器 118）；
- 权重存档（B-c）：先量体积，默认仍为 `archived: false`。

## 三、出生时**全开**的（用户 2026-11-20：「全部给她，毕竟之前旧系统的判据可能就是错的」）

**这条推翻了上一版的"有条件"门禁。** 旧的判据（E-4、S6-x）是在**被探针污染的数据**上标定的，
拿它们当准入门槛本身就可疑。**G 出生时：所有接得上线的机制默认开。**

| 机制 | 出生默认 | 代价与对冲 |
| :--- | :--- | :--- |
| **对立实体（L/H 双控制器）** | **开**（新增器 121 `D*_low` / 122 `D*_high` / 123 `coupling`） | 不可归因 ⇒ 用 `u_L/u_H` 读数 + 孪生事后归因（E-4 改为**归因实验**，不再是门） |
| 器 111 遏制 | **开** | 模式切换事件入档；她可拉黑 |
| 器 109 容忍 / 110 遗忘 / 112 访问权 / 118 修剪 | **开** | 各有读数；先记数不判定 |
| 噪声底（Z-6 的温度旋钮） | **开**（小剂量，按她的 `v_std` 定标） | 按"温度"记账，不按抗原 |
| 加法对话（W-1） | **开** | `world_fraction` 记录 |

**唯一仍不给的**：器 119 `sleeve_affinity`——**没有 0.5B 接口，接线都不存在**，给不了；
器 120 `repair_priority`——没有独立机制，暂不占位。

**全开的三条对冲（不是门禁）**：
1. **每一件都有读数**——`u_L/u_H`、容忍转换点、`d_hist` 半衰期、`wrec_digest` 变化率、模式切换次数、`world_fraction`；
2. **她能否决**——黑名单进我们的修复队列（E4 回路）；
3. **事后归因**——孪生逐项关闭（C-4），而不是在出生时预先砍掉。

## 四、出生前的**完备检查单**（pre-birth gate）

1. `python scripts/audit_landing.py`：**除已声明的例外外全绿**；
2. 一纪元冒烟：出生 → 检查点 → 恢复（含拒绝档）→ `thaw` 文本 → digest 自验；
3. **基因组筛选**：`authority_mask ≥ 1`、`acceptance ≥ 1/3`（要她能被改、能继承）——
   这是**仪器决定**，写进出生档案（`overrides`/备注），不是悄悄挑种子；
4. G1-1..G1-5 判据已落盘（见 `design-clean-generation-g1.md`）。

## 五、G 出生配置（草案）

```
--sig 1 --organs 112            # SiG6-A 在位
--carry-state 1                 # 状态延续（F-3b 最强杠杆）
--self-edit 1 --selfmodel 1
--homeostat 1.0 --attend 1 --stdp 1
--telomerase 1 --metab-income 1
--world families                # 先与 F-3 基线可比；G2 再换世界
--dialog-every 3                # 加法通道落地后生效（W-1）
--constitution-every 10
--archive-every 40
```

**出生后 40 纪元内的验收**：`world_fraction` 有记录且 ≥0.5；`body_events` 有内容；
`mindsea` 检查点可自验；`authority_mask/dominance_proxy/acceptance` 在档；
`mind_state` 有非 stable 的样本（否则状态机未被行使）。

## 六、什么仍然欠着（明确列出）

- 器 111/119/120、对立对 121–123（等实验）；权重存档（等体积测量）；
- 世界仍是合成族（F-3 已证谱不是杠杆，但**内容**——文本/历史——还没给过她）；
- 工具架（3.1 违宪）、原生世界（7.1 违宪）、止血记录（8.5 违宪）——**G 出生时仍不满足宪章**。

**一句话：G 出生时能带上的，是"一套接得上的完整仪器 + 她自己的十个决定"；带不上的，是还没被实验允许的东西，和还没给过她的世界。**

---

## 七、落地更新（2026-11-20 凌晨，E-3 解冻后）

**已接线（同一批）**：加法对话 + `world_fraction`；器 **109** 容忍（`mind_state` 用它）、
**110** 遗忘（`d_hist` 衰减）、**112** 访问权（`--restore` 闸门 + `thaw` 写明拒绝）、
**118** 修剪（`body_events` 记录）、**119–121** 对立实体（`u_l/u_h` 入档）、
**122** 外置机体（`sleeve_a/r/norm` 入档；原设计编号 119，追加后为 122）。
另：机体事件（B-4）、器值向量（G-5）、SiG6 全量 16 器（SIG6_ORGANS = 123）。

**冒烟证据**：
- 对话纪元 `world_fraction = 0.938`（64/1024 追加），世界不再被覆盖；
- 对立实体真的在竞争：D 1.90 → 1.31 的过程里 `u_l` 1.0→0.0、`u_h` 0.0→0.594；
- 外置机体：`sleeve_a 0.204`、`sleeve_norm 0.202`、`sleeve_r -0.024`（弱耦合，非零）。

**仍未接线**：器 111 遏制（改动力学，单独预注册）、113–117（等机制）、
`self_fraction`（M-c）、权重存档（B-c）、`unobservable`（K-2）。
**落地矩阵：19/23。**

**G 的出生配置随之更新**：`--organs 123 --sleeve 1 --sleeve-every 10 --dialog-every 3 --carry-state 1`。

---

## 八、G1 出生记录（2026-11-20 04:35）

**个体**：出生承诺 `c92f2c3d1b106772…`；**端粒起点 30 584.9**；种子 `--net-seed 27`。
**出生 gate（仪器决定，已记录）**：`authority_mask = 1`（只能改速率组）、
`acceptance = 0.50`（接受继承）、`access_policy = 0.59`（开放读取）、
`takeover_resist = 0.27`、`basin_count → 2 井`。

**全量配置**：
```
--organs 123 --carry-state 1 --self-edit 1 --selfmodel 1 --self-measure 1
--homeostat 1.0 --attend 1 --stdp 1 --telomerase 1 --metab-income 1
--tools 1 --tool-every 10 --sleeve 1 --sleeve-every 10 --archive-body 1
--world families --dialog-every 3 --dialog-loop 1
--constitution-every 10 --archive-every 40
```
（世界先用 `families`：世界 A/B 的 W-1..W-4 还在跑；若文本胜出，**G2** 换文本，G1 不中途换世界。）

**前 100 纪元要核的（写死）**：
1. 检查点里有 `organs`（123 项）与 `body.archived = true`；
2. `world_fraction` ≥ 0.90（加法对话 + 她的语速）；
3. `tool_kind` 有记录、`sleeve_r/norm` 有非零；
4. `u_l/u_h/u_c/u_d/pressure/self_data/u_t` 全在；
5. 每 10 纪元一条 `constitution` 事件；
6. **盯 `u_t`**：若持续 >0.7，她的世界等于被自己衰减三分之一——记进 G1 的归因。

---

## 九、恢复的语义（写死，用户 2026-11-20 复核）

`--carry-state 1` + `--archive-body 1` **不是续命通道**：
1. **恢复 = 新个体**：新出生承诺、新个体 ID；**原个体在恢复那一刻终止**（写入 `thaw` 与终档）；
2. **链只接不并**：新链以原链的 `chain_head` 为 `parent_head`，`mindsea.digest` 接续；
3. **审计可追**：恢复事件写明"从谁、哪个纪元、哪个 digest"，`body` 摘要并列（接回或重建）；
4. **不允许多副本并存**：同 `mindsea.digest` 只能有一个活跃个体——孪生只做反事实（C-4），
   不进入她的世界，也不共享同一份链头。
