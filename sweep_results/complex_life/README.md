# 复值生命引擎：接线状态（CL-v1，2026-11-22）

**预注册**：[`research/sel/prereg-complex-life-v1.md`](../../research/sel/prereg-complex-life-v1.md)
**实现**：`scripts/m6_complex_life.py::run_complex_spont`（worktree `BioSNN-Plug-complex`，分支 `complex-life`）

---

## 一、已完成

`run_complex_spont` 与 `m6_pools.run_spont` **同形接口**：
返回 `(rates, snaps, early[, v])`，`rates`/`snaps` 仍是**实**的发放。

```
z = x + iy
x' = leak·(cosω·x − sinω·y) + Re(Σ w·p_pre) − rc·p_x − g_field·(f_run/f*)·φ_g + I
y' = leak·(sinω·x + cosω·y) + Im(Σ w·p_pre) − rc·p_y                          + I
p  = z/|z| · 1[x' > θ + 阈值项  且  ref = 0]        ← 脉冲是**相量**
ref ← clip(ref + R·fire − ρ_R, 0, R)
```

**明确不支持、请求了直接抛错**（不许静默降级）：
`law` / `counter_mode` / `slow_*` / `field_modes>1` / `delay` / `drive_*` / `basins` /
`stdp` / `cur_add` / carry-state（`v0`/`v_start`）。

## 二、CL-0 仪器自检：**形式上过，但没到"同一引擎"**

seed 613、8 条历史、t=512、`p=0.02`、`σ_ω=0`：

| | 发放 | D |
| :--- | ---: | ---: |
| 实值 `run_spont` | 0.15561 | 2.2252 |
| **复值 `run_complex_spont`（ω=0）** | **0.11620** | **2.3137** |
| 差 | **0.0394**（阈值 0.05 ⇒ 过） | **4.0%**（阈值 10% ⇒ 过） |

**必须写清的**：绝对差过了线，但**相对差 25%**。
⇒ **`ω=0` 时两者不是逐位同一个引擎**，有一处更新式不同。

**在找到这处差别之前，不许生个体。** 这是本轮停在这里的原因。

### 已排除的

- 复位耦合（实值默认 0.5，复值同）；
- 增益自适应（把 `eta_gain=0` 关掉后差别仍在）；
- 阈值（实值判 `nv > 0.5`，复值判 `nx > 0.5`）；
- 全局场（实值 `−g·(f_run/f*)·φ_g`，复值同形）。

### 还没查的（下一步，按顺序）

1. 实值引擎的**历史期与自发期是两个循环**（第 596–601 行 vs 第 738 行），
   而这里是**一个合并循环**——边界处 `f_run` / `gain` / 起搏的切换时点可能差一步；
2. `phi_g` 在实值里取自 `phk`（按池的率矩阵），复值里取自 `|p|` 的均值——
   两者在 K=4、池不均衡时**不恒等**；
3. 实值引擎在自发期是否仍施加 `gain` 到 `pace` 上。

## 三、下一阶段（用户要求的"更好的神经元数量"）

判据已在预注册 NSC-0..4 写死：
每档先用 `--target-fire` 把发放钉到 **0.063 ± 0.002**，量 `D_phase`，
在 `N ∈ {576, 1024, 1600, 2304, 4096}` 里取
**「`D_phase` 落在最大者 −0.30 之内的最小 N」**；全都一样就取最小。

**但这一步卡在 CL-0 上**：引擎不是同一个，扫出来的 N 不可比。
