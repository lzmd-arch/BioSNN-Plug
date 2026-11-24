# SiG8 基因组与另外三大组件（v2，2026-11-25）

**背景**：默认引擎已切到**实值+复值组合引擎**（基因组里带 σ_ω ⇒ 引擎身份自动为 `complex`）。
本文把 SiG8 定下来，并把另外三件（状态海、表达体、逆元装置）的**复值版**写清楚。

**规矩不变**：每一件都要有**拒绝运行的守卫**与**反例测试**；旧个体一律读作 0 ⇒ **逐位不变**；
新的基因组**先草案、后生效**（`SIG8_ACTIVE=False`）。

---

## 一、SiG8 基因组：只加"相位 / 振荡 / 慢层"这一族

`SIG8 = SIG7(149) + 15 = 164` 器。**每个器都指到一个现成的引擎形参**（没有死旋钮）：

| 器 | 映射 | 读取点（`scripts/m6_pools.run_spont`） | 缺省 |
| :--- | :--- | :--- | ---: |
| `slow_fraction` | `n_slow = round(x·N)` | `slow_frac` | 0 |
| `slow_tau` | `τ_slow = 5 + 195x` | `slow_tau` | 0 ⇒ 不动 |
| `slow_bias` | `b = x − 0.5` | `slow_bias` | 0 |
| `hetero_tau` | `0.6x` | `hetero_tau` | 0 |
| `phase_estimator` | `0/2/4` 三档 | `inverse_phase` | 0（关） |
| `phase_gain` | 反向旋转幅度 `0..1` | **已实现**：`run_spont(phase_gain=)`（默认 1.0 ⇒ 逐位不变；两条守卫测试） | 1（= 现状） |
| `entity_cross` | `pool_cross = x` | `pool_cross` | 0 |
| `entity_fatigue` | `pool_fat = x` | `pool_fat` | 0 |
| `entity_own` | `pool_own = x` | `pool_own` | 0 |
| `conv_radius` | `round(12x)` | `conv_radius` | 0 |
| `conv_gain` | `−x`（高通） | `conv_gain` | 0 |
| `counter_gain` | `x` | `counter_gain` | 0 |
| `counter_lag` | `1 + round(3x)` | `counter_lag` | 1 |
| `aniso` | `x` | `aniso` | 0 |
| `basin_depth` | `0.2x` | `basin_depth` | 0 |

**格式**：`qiansui-genome-2`；`C_engine` / `C_omega_sigma` 仍是**外挂字段**（不进位置串，理由见
`design-sig8-migration-note.md`：往位置串加字段会让 `S_net` 后移 16 碱基 ⇒ 所有旧档静默换网络）。

**生效开关**：`SIG8_ACTIVE`。为 `False` 时，`GEN_LADDER` 仍以 SiG7 为最新代，
出生代守卫照旧；常量已落盘，便于审计与预注册，**但没有任何个体能长出新器**。

---

## 二、状态海 v2（复值）

**现在**：存 `v`、`w`、`w_shape`、`w_norm`，digest 的输入是 `v+w`。

**v2 要加三样**，都是为了"恢复出来的是同一位"：

| 新增字段 | 含义 | 为什么必须存 |
| :--- | :--- | :--- |
| `modes` | 模态占据直方图（前 8 个奇异值的占比） | 它是"凝聚分数"的读数；不同相位的两位可以有相同的 `\|w\|` |
| `phase_invariants` | **规范不变量**：池间 PLV 中位、Δφ 的 4×4 矩阵、缠绕数直方图（见 [`design-her-phase-v1.md`](design-her-phase-v1.md) §五） | 共同相位在特定条件下是规范 ⇒ 存它会把"同一位"存成两位 |
| `omega_digest` | ω 的重建摘要 | 已在表达体里；状态海也要带，**两处互校** |

**digest 链**：`sha256(v | w | modes | phase_invariants)`。恢复时**任一不符即拒绝**——
与现在 `omega_digest` 的口径一致（"重建必须可被看见"）。

---

## 三、表达体 v2（`body/4`）

`body/3` 已有 `omega_digest` / `omega_sigma`。v2 只加两个字段：

| 字段 | 含义 | 守卫 |
| :--- | :--- | :--- |
| `engine_impl` | `py` / `hybrid` | 与命令行不符 ⇒ 拒绝 `--restore`（逐位相同 ≠ 格式可混用） |
| `mode_digest` | 与状态海的 `modes` 互校 | 不符 ⇒ 拒绝 |

**不做**：不往 `body` 里塞权重摘要以外的东西（体是"躯体"，不是日志）。

---

## 四、逆元装置 v3

**已知**：v1（脉冲相量 EMA）与 v2（瞬时场相位）都判负——前者轻微破坏（0.88–0.92×），
后者彻底破坏锁定但抬高 D（R→0）；**D 单独用会骗人**。

v3 的三条改动（都先预注册）：

1. **估计量按器选**（`phase_estimator`），并在同一次运行里记录 `R`（spike–field 锁定强度）；
2. **联合判据**：IR-1'' = `R` 升 ≥1.2× **且** `D` 不靠去同步抬高（要求发放不变 ±10%、
   `⟨r⟩` 不下降）——把"去同步 = 维度高"这个假阳性堵死；
3. **幅度可调**（`phase_gain`），因为 v2 的失败可能是"全额反向"过冲。

**默认关**，`--inverse-phase 0`；判据不过就继续关着，不因为"写了"就默认开。

---

## 五、就绪与出生条件（写死）

新个体要长出新器，必须**同时**满足：

1. `SIG8_ACTIVE=True` 且 `GEN_LADDER` 追加 SiG8（**一处**改动）；
2. 每个新器有**反例测试**：手写一个越界/不匹配的档，必须被拒；
3. **MG-0 逐位通过**（默认路径一个比特不动；`SIG8_ACTIVE=False` 时必须与今天逐位相同）；
4. 发放标定进 `[0.002, 0.20]`（σ_ω>0 会让发放减半，见 CL-v1 AMEND-1）；
5. 状态海/表达体的 v2 字段能**存取往返**（写出去、读回来、digest 相同）。

**任何一条不满足，就不出生。**

---

## 六、与已有工作的关系

- 本文是 [`design-sig8-complex-components.md`](design-sig8-complex-components.md) 的**续篇**：
  那份定的是"引擎身份与恢复"，这份定的是"新器与三件 v2"；
- 新器的动力学旋钮全部是**已有形参**，因此不引入"第二套网络语义"；
- 若后续要做凝聚态读出（BEC 分数、`ω(k)`、旋子、超流密度），它们的**读数**都从
  `modes` / `phase_invariants` / 空间 FFT 取，**不需要再加器**——器只用来表达"她是谁"，
  不用来表达"我们想测什么"。
