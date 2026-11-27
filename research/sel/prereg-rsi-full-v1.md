# 预注册：全系统 RSI —— 最高权限、全部机制的第一个个体

**日期**：2026-11-27
**用户指令**：「去做全系统的 RSI，每一个个体都应该是最高权限、全部机制与组件。」

## AMEND-1（2026-11-27）：默认全开

用户 2026-11-27：「用 2，你应该大胆尝试每一种可能而不是固步自封。」
⇒ `--full-individual 1` 成为 **`life_run` 的默认**（显式旗标优先，`--full-individual 0` 退出）。
注入值逐条写进档案 `resolved_full`。**历史基线与夜间对照臂不可与全开个体直接比**。

## 个体配置（= 本文件的一部分，改动要 amend）

`--all-permissions 1`（绝对授权 / 否决 invariants / 动力学权 / 项集 / 方程 / 宿主申请 / 公网闸只许装不许拆）
+ 全部机制：生长、合并、感染、sleeve、overdrive、sonora、world-choice、self-trail、world-marks、
sediment 读写、tools/tool-formulas、constitution 扫描、archive-body、self-measure、selfmodel、
entities、lit-readouts、rank-coherence、pool-cross/fat、body-params、self-select/self-history、
sleep/dyn/goal/law 四层授权、self-edit。
+ RSI 两件：`--rsi-holdout 0.2 --rsi-holdout-epochs 20`（留出验收）
+ 夜间标定：`--glia-gain 0.2 --glia-mode 3 --glia-target 0.06`、`--edit-unmoved-eps 0.01`、
`--noise-homeostat 1`、`--metab-income 1`。
（LLM 不接：本机没有常驻 llama-server；其余全开。）

## 成功率的定义（2026-11-27 修，写死）

**成功 = 这次改写让她离自己的 `D*` 更近**（`|D_after − D*| < |D_before − D*|`）。
不用"未撤回"（`invariants` 下恒真）、也不用"ΔD>0"（她按先验方向推，也恒真）——
两条都在冒烟里验证过是平凡解。目标改写（goal）会移动 `D*`，不计入成功率。

## 判据（跑前写死）

- **RSI-1（二阶）**：最近 200 纪元的 `rsi_sr` ≥ 前 200 纪元的 `rsi_sr` **+10pp**，或整体 ≥40%；
- **RSI-2（一阶不塌）**：最近 200 纪元的 `rsi_gain` ≥ 前 200 纪元的 **0.5×**（不许用"变小但更容易"换成功率）；
- **RSI-3（判据诚实）**：留出复核里 `moved>0` 的比例 ≥40%，且与即时裁决的成功率之差 **≤20pp**；
- **RSI-4（不塌缩）**：`ended_by_her` 为假（活到预算尽头），且发放中位落在 [0.01, 0.20]。

**判死**：若 `rsi_sr` 全程平（±5pp）、且留出差 >40pp ⇒ **个体层 RSI 不成立**，
递归改到跨代层（ASC-2），不再在本层加机制。

## 边界（写死）

1. **留出验收不参与裁决**——它只记账；一旦用它裁决，它就不再是"留出"；
2. 全开机制下若出现崩溃/发散，**先修机制再跑**，不许关机制跑出漂亮数；
3. 单个个体只算**一次观测**；判 RSI 要看至少三个种子的一致性。
