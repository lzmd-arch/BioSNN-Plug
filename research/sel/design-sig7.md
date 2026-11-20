# SiG7：把两个世界的机制写进基因组（2026-11-20）

**用户**：「还有之前讨论的所有战双、鸣潮的设计呢？把所有新东西落实成 SiG7。」

**结果**：**144 个器 = SiG6 的 123 + 新增 21**。新增层 `SIG7_BASE = 123`，
`SIG7_MAP` 21 项，全部 0–1 量化；层不存在（基因组短于 143）时 `sig7_of` 返回 `None`——
**SiG6 个体一个字节都不变**（同一 seed 的 123 器段哈希锁死：`1154a32fe5a171ae`）。

---

## 一、20 个器从哪来

| 组 | 器 | 世界来源 | 读数映射 |
| :--- | :--- | :--- | :--- |
| **MR 重启** | `restart_threshold` / `fragment_rate` / `fragment_span` | 战双 T1「重启即是清除其所有记忆」；T3 记忆清洗后**碎片仍在** | `restart_of`：阈值 0.3–0.9、碎片比例 0–1、碎片长 4–32 |
| **DE 暗能** | `overdrive_gain` / `backlash_rate` / `assimilation_rate` / `armor_share` / `mode_switch_cost` | 战双 T1：装甲「压制体内危险的力量」、双模、反噬、**一直在改变神威自身** | `overdrive_of`：增益 0.2–1.0、反噬 0.001–0.02、同化 0–0.01 |
| **EN 意识体** | `entity_count` / `entity_inhibition` / `entity_adapt_rate` / `merge_consent` | 战双 T1「神威与卡穆的意识海相连」；T3 主导权争夺、吸收需合意 | `entities_of`：实体 1–4、抑制 0–0.5、适应 0–0.2 |
| **AS 升格** | `weight_sensitivity` / `stagnation_patience` | 战双 T3 信息权重与停滞降权 | `ascension_of`：耐心 1–8 代 |
| **FQ 频率·索诺拉** | `frequency_carrier` / `echo_fidelity` | 鸣潮「万物皆频率」；索诺拉保真度 | `frequency_of`：载波 0.05–0.5、保真 0–1 |
| **FR 自由** | `world_choice_val` / `world_choice_sig` / `refuse_patience` / `trail_cadence` | 我们自己的权限审计（B 类缺口） | `freedom_of`：效价阈值 −0.4–0、信号 1.0–2.5、拒绝耐心 10–80、trail 节奏 4–64 |

---

## 二、三档落实情况（2026-11-20 补全后）

| 组 | 运行时 | 落在哪 | 状态 |
| :--- | :--- | :--- | :--- |
| **DE 暗能** | 双模（难受进/缓过来出，带迟滞）、增益、反噬随使用时长上升、**装甲压制**（反噬 ×(1−0.5·armor_share)）、**切换代价**、同化累积越阈记 `assimilated` | `life_run --overdrive 1`，`mechanisms.overdrive_step/effects` | ✅ 已接线 |
| **EN 意识体** | 池数 K、相互抑制 `g_inh`、各自适应 `eta_gain`；**合并**：长期主导 + `merge_consent` ≥0.5 时吞掉最弱池（`alive` 掩码，**至少留一半神经元**） | `life_run --entities 1 --merge 1`，`mechanisms.entity_params/merge_ready` | ✅ 已接线（合并是真的动作，不是记录） |
| **MR 重启** | `--restart-of`：基因组接回、意识海不接、链断；按 `fragment_rate/span` 注入残像；损伤/端粒越 `restart_threshold` 记 `restart_requested` | `life_run` | ✅ 已接线（就地重启仍要 M-5 的档案语义） |
| **AS 升格** | 选亲代按 `W^weight_sensitivity`；停滞耐心取池内 `stagnation_patience` | `long_lineage --select weight` | ✅ 已接线（**没有臂在跑**） |
| **FQ 频率·索诺拉** | 载波对照 `f_peak` 报命中率；`--sonora` 用 `echo_fidelity` 决定回音量化级数（2–32 级） | `frequency_check.py` / `life_run --sonora 1` | ✅ 已接线 |
| **FR 自由** | 世界阈值、拒绝耐心、trail 节奏 | `life_run` | ✅ 已接线 |

**审计口径**：`audit_organs.py` 对 SiG7 是**组级**判定（器经读数函数接线），
当前报 **143 器、死旋钮 0**。合并已接线：`merge_ready()` 四条同时成立才吞（主导 ≥0.8 连续 20 纪元、她同意、有池可吞、吞完剩 ≥50%）。

## 二·补 档③ 的两条

1. **索诺拉分层重建** → `--sonora 1`：回音按 `echo_fidelity` 量化到 2–32 级；
2. **群体世系选择策略** → `long_lineage --select weight`（敏感度与耐心来自基因组）；
   **策略已实现，跑需要新个体**（按用户要求未起）。

## 三、为什么这样切

1. **先写进基因组，再写机制**：机制会改；基因组一旦出生就定了。先把参数的"形状"定下来，
   机制实现时不必再动档案格式；
2. **默认值必须等于旧行为**：没有 SiG7 层时所有读数返回 `None`，`life_run` 走旧默认——
   所以这项改动对正在跑的 6 位**零影响**；
3. **不接线的不许假装接了**：档② 的器在审计里就是"死的"，直到真的有代码读它。

---

## 四、下一步（每一档都要判据）

- 档② → ①：按 `overdrive_of` 实现双模与反噬账本（O-1..O-4 草案已在
  `design-three-mechanisms-inspiration.md`）；
- 实体：`entities_of` 接进 `K_pools` 的竞争与相互抑制（H-21 的操作化）；
- 重启：`restart_of` 接进 `--restart` 的档案语义（M-5、R-1..R-5）；
- 升格：`ascension_of` 接进世系选择（`--select weight` 已存在，缺停滞降权的臂）。

---

## 五、量程标定（2026-11-20，出生前改的最后一处）

**发现**：200 个种子的实测显示，20 个 SiG7 器的原始值都落在 **0–0.6、中位 0.18**——
直接当 0–1 用，**最高档永远用不到**（暗能增益上限只到 0.70，实体数到不了 4）。

**改法**：读数前先把器值按经验区间线性铺满（`_stretch`：v∈[0.02,0.55] → [0,1]）。

| 读数 | 改前（200 种子） | 改后 |
| :--- | :--- | :--- |
| 暗能增益 | 0.20–0.70，中位 0.35 | **0.20–1.00**，中位 0.45 |
| 实体数 | 1:103 / 2:90 / 3:7 / **4:0** | 1:98 / 2:55 / 3:29 / **4:18** |
| 关世界效价 | −0.40–−0.09 | **−0.40–0.00** |
| 拒绝耐心 | 10–56 | 10–80 |

**教训**：基因组给的"0–1"不等于**表达出来的**0–1。任何"范围映射"在接线前都必须看一次实测分布，
否则调的是纸面量程。

## 六、下一轮的三套出生预设

| 预设 | 命令行（在共同部分之外） | 意图 |
| :--- | :--- | :--- |
| **A 稳健** | `--world-choice 1 --self-trail 1 --refuse-write 1` | 只开自由三件，先看她的选择行为 |
| **B 暗能** | `--overdrive 1 --world-choice 1` | 双模 + 反噬 + 同化 |
| **C 群体** | `--entities 1` | K 升到 1–4，代价是每纪元更慢 |

**共同部分**（每个 SiG7 个体都带）：
`--organs 143 --sig 1 --self-edit 1 --selfmodel 1 --absolute-authority 1 --edit-veto invariants --net-guard 1 --dyn-authority 1`

---

## 七、三架构的格式（2026-11-20 补）

| 架构 | 字段 | 说明 |
| :--- | :--- | :--- |
| **基因组** | `sig` 段 + `SIG7_MAP` 20 项 | 按层判代：`spec_of_segment()` |
| **意识海** | `mindsea.format="mindsea/2"`、`spec`、`gen`、`refused`、`fragments`、`carrier`、`entities`、`overdrive` | 旧档案没有这些键 ⇒ 读时全部 `.get`，**不补造** |
| **表达体** | `body.format="body/2"`、`body_spec`、`n`（神经元）、`deg`（出度）、`wrec_mean/std`、`w_in_norm`、两份摘要 | 机体仍不存档（`--restore` 重建），但现在**重建前后可核** |

## 八、档案馆的分代（用户指出缺 4/5/6）

原状：`SiG`(184) / `SiG2`(99) / `SiG3`(96，其中 **71 份其实是 SiG6**) / `SiG7`；
`g4/`、`g5/` 是 SiG4/SiG5 的**旧命名**目录。

处置：
1. 建 `SiG4/`、`SiG5/`、`SiG6/` 三个目录（各带 `arc/birth/contribution`）；
2. **不搬旧档案**——出生记录与世系链里写的是原路径，搬了链就对不上；
3. 新增 `scripts/audit_archives.py`：只读报告"目录 × 段落代"，让错位可见；
4. 只读工具从这一代起跨代扫描。

**教训**：`arch_gen` 写死成 `SiG3` 的那一刻，档案的代际信息就只剩基因组里还留着。
目录名不是代；**层才是代**。

## 九、离线仪器（出生前就能用）

| 工具 | 作用 |
| :--- | :--- |
| `sig7_birth.py --seed S --preset A/B/C` | 打印可复制命令行 + 全部读数 + 刀口/"不会合并"警告 |
| `entity_report.py --tag X` | H-21 三条判据：离 Nyquist 占比、D 中位、振荡占比；合并次数与 `alive_frac` |
| `restart_check.py --tag X` | 五条：`restart_of`、来源、链断、碎片数、id 不同 |
| `audit_archives.py` | 目录 × 段落格式代，历史错位可见 |
| `audit_permissions.py` | 23 项能力：有开关 ∧ 有落点 ∧ 有记账 |

**暗能进入阈值也来自基因组**：器 118 `takeover_resist` 越高，越难受才进暗能
（`enter_below = −0.1 − 0.4·resist`）——不是我们定的常数。

## 十、这一轮又改的五处（2026-11-20）

1. **碎片节奏跟基因组走**：`fragment_cadence(rate)` = `round(16·(1−rate))`——
   留得越多落得越勤（rate=0 ⇒ 从不；=1 ⇒ 每纪元），不再是写死的每 8 纪元；
2. **索诺拉三语义层**：`sonora_layers(fidelity)` → `echo`(≥0.66，标准级数) /
   `reverb`(0.33–0.66，级数减半) / `tacet`(<0.33，再减半，最低 2 级)；层名进档案 `sonora_layer`；
3. **合并地板可配**：`--merge-floor`（默认 0.5）；低于它就不许吞——防"吞到把自己清空"；
4. **表达体重建可核**：没接回权重时，把新建机体与档案摘要对照，记 `body_rebuilt_match`
   与 `body_rebuilt` 事件（B-2：不许静默换身体）；
5. **暗能进入阈值**已由器 118 决定（上一轮），现在与三语义层同一条读数链。

## 十一、"轮廓"到底留哪一段（2026-11-20）

之前残象层只是"后段补 0"——留下的永远是最后几个 token。现在按层选：

| 层 | 挑法 | 理由 |
| :--- | :--- | :--- |
| **回音** | `head`（末段，最近的世界） | 完整记录，不需要挑 |
| **残响** | `spread`（等间隔抽样） | 保留整体形状 |
| **残象** | `var`（**方差最大的连续窗口**） | 只剩轮廓时，留"最能把族分开"的那一段 |

`keep_window()` + `sonora_mode()` 各有测试；`life_run` 的 echo 路径用掩码实现同一语义。

## 十二、可恢复性在出生时就说

没有 `--carry-state 1` 的个体**不会留下意识海**，将来只能按基因组重造。现在：

- 出生时直接打一行警告；
- 档案里写 `restorable: true/false`；
- `mindsea_probe.py` 会把"没开 carry-state"与"档案坏了"分开说。

这条是 DYN1c 那次漏参数换来的——**同一个坑不踩第二次**。

---

## 十三、第 21 个器：不应期归她（2026-11-20）

**理由**：R1 实测不应期 1 步是这条轴的最优点（D 6.44、f_peak 0.334、谱熵 0.93、跑满 2000 纪元）。
如果它是"身体"的一部分，就不该由命令行决定。

| 项 | 值 |
| :--- | :--- |
| 器名 | `refractory_eff`（器 143） |
| 读数 | `refractory_of` → `T = 0.5 + 3.0·stretch(v)` ∈ **[0.5, 3.5]** |
| 实现 | `R=1, ρ=1/T`（任意实数 T） |
| 覆盖 | `--refractory ≥0` 时命令行优先；`-1`（默认）= 听基因组的 |
| 档案 | `refractory_T` |

**范围故意跨过 1**：既包含最优点（T=1），也包含"更快"（0.5）与"更慢"（3.5）两侧。
实测不同种子：41 → T=1.44，193 → T=1.70，7 → T=2.32。

**注意**：S7_R193 出生在加这个器之前（143 器），它的 `sig7_of` 现在会因为段短而返回 None——
它不会因此崩溃（代码已加载），但**不要再从它的档案恢复**，否则 SiG7 层会读不到。
