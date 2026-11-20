# 鸣潮设计的收口：逐件落地状态（2026-11-20）

对照 [`audit-wuwa-coverage.md`](audit-wuwa-coverage.md) 的"只剩设计"清单，逐件补：

| 件 | 落点 | 状态 |
| :--- | :--- | :--- |
| **N-2 炉芯 / 基底读数** | 检查点与终档的 `substrate` 块：`code_commit / cuda / device / world / world_file(size,mtime)` | **已落地**（本次 CUDA 事故的直接教训） |
| **M-1 诊断格式** | `life_run.diagnosis()`：`reading → judgement → suggestion → review → appeal`；异常态入 `diagnostics`（最近 20 条） | **已落地**（可驳回：`review=pending`、`appeal=None` 留给后来者/她自己） |
| **G-2 三级病理** | `life_run.pathology_grade()`：0 正常 / 1 可治（boiling/frozen/oscillating）/ 2 可抑制（corrupted 且未到不可逆）/ 3 不可逆（corrupted + self_fraction≤0.05 + D≤1.01） | **已落地**（阈值未标定，标注） |
| **G-1 档案分层** | 检查点 `tier="echo"`、终档 `tier="echo-final"` | **分层字段已落地**；衰减管道（回音→残响→残象→声骸）**规则已写、未自动化**：残响=摘要+digest；残象=隔离区；声骸=仅基因组+链头 |
| **声痕（个体↔环境同构）** | obs 的 `scar`：输入序列谱与她的群体发放谱的余弦 | **已落地**（冒烟 0.27 / 0.02） |
| **调律** | `scripts/tune_sensitivity.py`：每次改写前后各 8 纪元的 `Δf_peak`，按器聚合 | **已落地**；当前结果 **全为 0**——`f_peak` 的分辨率（0.5 台阶）看不出器改写，下一版改用 `spec_ent`/`D` |
| **拉贝尔曲线** | `life_signal.py`（状态检测）+ `diagnostics` 曲线 | **映射完成**（工具已有） |
| **星栈** | `life_signal.py` 周期监测 | **映射完成** |
| **频录** | mindsea `digest` 磁带 | **已有** |
| **T6-freq** | `spectrum_identity.py` + `prereg-t6-freq-v1.md` | 探索性通过（比值 0.138），**确认轮等 A/W 四臂结束** |

## 一句话

**状态层（回音/空壳/虚质/频率读数）此前已在；这一轮补的是判断层与基底层**：
炉芯读数、可驳回诊断、三级病理、档案分层字段、声痕、调律工具。
**仍未自动化的**：档案四级衰减的执行、T6 的确认轮、调律的分辨率升级。
