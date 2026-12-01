# 架构决策记录（ADR）

> 计划书 §12.4 把 ADR 列为"对抗 bus factor = 1 的核心手段"。本项目单人维护，
> 代码能说明"怎么做"，说不清"**为什么这么做**"和"**试过什么别的**"——ADR 补这一段。

## 什么该写 ADR

每个**重大取舍**一篇。判断标准很简单：如果后来有人问"这里为什么不那样写"，
而且答案不在代码里，就该有一篇 ADR。

## 格式

采用 Michael Nygard 的经典四段式：

| 段落 | 内容 |
| :--- | :--- |
| **Context** | 当时的约束与背景。不写约束的 ADR 无法被重新评估。 |
| **Decision** | 决定了什么。用陈述句，写"我们做了 X"。 |
| **Consequences** | 好处、代价、以及**接受了哪些坏处**。 |
| **Alternatives** | 认真考虑过并否决的方案，以及否决的理由。 |

## 状态

`提议` / `已采纳` / `已废弃`（被哪一篇取代）/ `已取代`。

**ADR 一旦记录就不修改正文。** 改变主意时新写一篇，并在两边互相链接。

## 索引

| 编号 | 标题 | 状态 |
| :--- | :--- | :--- |
| [ADR-0001](ADR-0001-skeleton-as-separate-library.md) | 骨架库独立为 `biosnn-bus` | 已采纳 |
| [ADR-0002](ADR-0002-numpy-core-torch-optional.md) | 骨架库核心基于 numpy，torch 作为可选桥接 | 已采纳 |
| [ADR-0003](ADR-0003-entry-point-plugin-discovery.md) | 插件发现用 entry points 而非全局注册表 | 已采纳 |
| [ADR-0004](ADR-0004-monorepo-uv-workspace.md) | 采用 monorepo + uv workspace，而非双仓库 | 已采纳 |
| [ADR-0005](ADR-0005-versioning-policy.md) | 版本策略：骨架库 semver，研究代码 12 个月免责期 | 已采纳 |
| [ADR-0006](ADR-0006-plugin-interface-fidelity.md) | `ModalityPlugin` 保持计划书 §2.3 的原始签名 | 已采纳 |
| [ADR-0007](ADR-0007-td-ltp-critic-provenance.md) | Critic 采用 TD-LTP，出处为 Frémaux et al. (2013) | 已采纳 |
| [ADR-0008](ADR-0008-spikingjelly-license-and-python-floor.md) | SpikingJelly 采用 OIOSL 1.0，并据此提升开发环境 Python 下限 | 已采纳 |
| [ADR-0009](ADR-0009-w3-behaviour-policy-and-trace-centring.md) | W3 的行为策略改为 Boltzmann 采样，并按采样概率中心化资格痕迹 | 已采纳 |
| [ADR-0010](ADR-0010-eprop-quadratic-storage-and-trace-propagation.md) | e-prop 的二次存储成立，但 §3.1 的补救措施（上 Trace Propagation）不采纳 | 已采纳 |
| [ADR-0011](ADR-0011-gas-modality-as-out-of-repo-plugin.md) | 气体（化学传感）模态以仓库外第三方包提供，不进 packages/ | 已采纳 |
| [ADR-0012](ADR-0012-taaf-locality-and-bus-output-contract.md) | TAAF 的局部性红线、投影层训练规则（待决）、`SpikeBus` 输出形状契约 | 部分采纳 |
| [ADR-0013](ADR-0013-synergy-benchmark-priority-and-arbiter-scope.md) | 协同性基准升为 P0；共享接口方案否（仅作反事实臂）；三方混合维持阶段五 | 已采纳 |
| [ADR-0014](ADR-0014-adaptive-arbitration-unmeasurable-and-fit-retained.md) | 自适应仲裁「不可测量」（非「被证伪」）；`ESArbiter.fit` 保留待命；P4 标题转向 | 已采纳 |
| [ADR-0015](ADR-0015-world-model-as-phase-four-component.md) | 世界模型立为阶段四正式组件（排期不动） | 已采纳 |
| [ADR-0016](ADR-0016-arousal-channel-and-consolidation-experiment.md) | 唤醒通道组件化（含「本能」的命名）＋巩固对比实验排期 | 已采纳 |
| [ADR-0017](ADR-0017-cl-main-route-switch-and-replay-first.md) | CL 主路线切换为 Route R（回放先行）；Route W 保留；阶段四入口改写 | 已采纳 |
| [ADR-0018](ADR-0018-task-aware-cl-gate.md) | 阶段三 CL 门口径改为任务感知 CIL（task-incremental）；纯 CIL 阴性结果保留 | 已采纳 |
| [ADR-0019](ADR-0019-stage-four-entry-decoupled-from-relearn.md) | 阶段四入口与「重学快 3×」解耦；3× 记为未达的开放项 | 已采纳 |
| [ADR-0020](ADR-0020-phase-five-m0-readonly-mcp.md) | 阶段五 M0：只读 MCP 骨架（不接 LLM、不写记忆） | 已采纳 |
| [ADR-0021](ADR-0021-criterion-death-conditions.md) | 判据死亡条件必须先写 | 已采纳 |
| [ADR-0022](ADR-0022-restatement-dashboard.md) | 判据重述仪表板（唯一登记处） | 已采纳 |
| [ADR-0023](ADR-0023-llm-ablation-arm.md) | LLM 协同结论必须带三臂消融 | 已采纳 |
| [ADR-0024](ADR-0024-stub-llm-probe.md) | 先用 stub-LLM 做自主触发探针 | 已采纳 |
| [ADR-0025](ADR-0025-p3-flagship-observation-vs-intervention.md) | 「观察学习 vs 干预学习」设为阶段四旗舰 | 已采纳 |
| [ADR-0026](ADR-0026-mcp-write-tools-and-explicit-arming.md) | MCP 写工具与显式武装（M0 → M1）：默认只读、`--allow-write`、每次调用留审计 | 已采纳 |
| [ADR-0027](ADR-0027-write-tools-are-proposals.md) | 写工具是提案，不是写：改名 `propose.*`，永远只碰替身核 | 已采纳 |
| [ADR-0028](ADR-0028-metacog-gate-threshold-first.md) | 元认知门控：机制照实落地，产品先量阈值（三特征门与单阈值等价；脉冲版只排期） | 已采纳 |
| [ADR-0029](ADR-0029-research-line-archival.md) | 研究线归档：纯 CIL 与 W3 脉冲 actor 归档，阶段五触发器标「暂缓」并写明重开条件 | 已采纳 |
| [ADR-0030](ADR-0030-mainline-shift-to-spiking-sos.md) | 主线切换到脉冲 SoS：三条前提先落地，未落地不跑训练，并写下回退条件 | 已采纳 |
| [ADR-0031](ADR-0031-mainline-to-scale.md) | 主线从脉冲 SoS 切到规模实验：H1' 两次不支持；5k–8k 的精度-规模曲线与资源曲线，判据先落盘 | 已采纳 |
| [ADR-0032](ADR-0032-sel-research-track.md) | SEL 脉冲表达层作为研究项：分阶段、不占主线、不接召回/门控、不发布权重（P2–P5 已由 ADR-0034 收口） | 已采纳 |
| [ADR-0033](ADR-0033-capacity-axis-archival.md) | 容量轴归档：加神经元与加连接都买不到精度（8k 附近是膝点），默认 8k + fan_in 32 | 已采纳 |
| [ADR-0034](ADR-0034-sel-distillation-archival.md) | SEL 脉冲蒸馏路径归档：概念保留，TI-LIF + CWSSA + SSM + KD 停止；产品回退 Phase 2，线 A 是唯一活跃研究线 | 已采纳 |
| [ADR-0035](ADR-0035-local-learning-lm.md) | 局部学习规则的语言模型预训练：作为新支线重开，M0 先行、判据先落盘。M0/M0b 未通过（S0 证明是递推电流尺度缺陷，kill 已撤回）；**S1 把电流标定到 0.5×/1.0× 后仍比无递推差**；**S2 五种子在模板语料上稳定赢 bigram（+7.7pp）；R1b 在合成阶梯上 E +13.6pp / M 打平**；**R0b 在真实语料上两折各输 10–11pp 且都已收敛 → 🔴 硬边界** | 已采纳（合成语料为正、真实文本判红） |
| [ADR-0036](ADR-0036-consciousness-claims-discipline.md) | 智能相关宣称的纪律：词汇白/黑名单、声明阶梯审查（L0–L2，L3 不可达）、双里程碑门禁 | 已采纳 |
| [ADR-0037](ADR-0037-version-renumbering-anchor-v1.md) | 版本重编号：旧 V1 降为 V0.5 存档，人格与记忆核成为 V1 | 已采纳 |
| [ADR-0038](ADR-0038-first-real-termination-ethics.md) | 第一真实终局的伦理前置条件（数百 kHz 档）：时间按她的纪元计、三类结束分开记、跑之前落盘四件、对外表述服从 ADR-0036 | **草案（待审）** |
