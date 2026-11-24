# 步进内核 v4（`step_kernel`）

`run_spont` 的**前向子集**：输入期（token 查表）+ 自发期（`pace` 常数电流）、
池项（own / fat / cross）、慢层偏置、两种不应期模式、全局场与"裂脑"池内场。

## 它**不做**什么（都在 Python 侧）

| 留在 Python | 为什么 |
| :--- | :--- |
| 增益更新（`f_i`、`gain = clamp(gain·exp(...))`） | `torch.exp` 与 Rust `f32::exp` 在 4.2% 的输入上位级不同；只能在 Python 算 |
| STDP / `w_in` 可塑性 / 归一化 | 归约顺序不逐位（规格 §八） |
| 世界的 I/O、档案、读数 | 不是算力 |

增益每 4 步更新一次 ⇒ **段长必须整除 4**，驱动方在段边界把新的 `gain` 打进头部。

## 输入/输出布局（小端）

```
u32 magic(0x51533337) n steps_in steps_sp vocab fan
f32 gf f_target theta reset r rho decay tgain fat_rho om_fat pown pfat pcross
f64 f_run0
u32 scope_pool ref_mode
f32 leak[n]
f32 v[n]  f32 ref[n]  u8 z[n]  f32 thr[n]  f32 gain[n]
f32 w_in[vocab*n]  u32 hist[steps_in]  f32 pace[n]
u32 pre[n*fan]  f32 wrec[n*fan]  u32 pid[n]
u32 nk  f32 fat[nk]
```
输出：`u32 len, u8 snaps[(steps_in+steps_sp)*n], f32 v[n], ref[n], thr[n], f64 f_run, u32 nk, f32 fat[nk]`。

## 逐位规则（从 P3.2/P3.5 继承，本内核又踩到两条）

1. **常数同形**：`1.0 - 0.9` 必须在 Python 里算成 f32 再传（`om_fat`），
   在 Rust 里写 `1.0f32 - 0.9f32` 与 torch 的 `1.0 - 0.9`（f64→f32）不是同一个数；
2. **状态必须跨段传递**：`fat` 不传就会每段归零（实测 C2 的假分歧就是这么来的）；
3. **顺序照抄**：`cur` 里池项是 fat → cross → own，`nv = ((leak*v + cur) + rec) - z*reset`；
4. **`pace` 只在自发期**：输入期用 `w_in[tok]*gain`，自发期用它自己的常数向量。

## 验收

`python scripts/hybrid_parity.py` —— 8 个配置、N=1024，与 `run_spont` **逐位**（spikes/v/ref/thr/f_run）。
