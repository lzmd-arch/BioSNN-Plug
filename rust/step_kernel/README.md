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
u32 magic(0x51533338) n b steps_in steps_sp vocab fan
f32 gf f_target theta reset r rho decay tgain fat_rho om_fat pown pfat pcross glocal
f64 f_run0
u32 scope_pool ref_mode gain_spont nidx_k
f32 leak[n]
f32 v[b*n]  f32 ref[b*n]  u8 z[b*n]  f32 thr[b*n]  f32 gain[n]
f32 w_in[vocab*n]  u32 hist[b*steps_in]（批次主序）  f32 pace[n]
u32 pre[n*fan]  f32 wrec[n*fan]  u32 pid[n]
u32 nk  f32 fat[b*nk]  u32 nidx[n*nidx_k]
```
输出：`u32 len, u8 snaps[(steps_in+steps_sp)*b*n], f32 v[b*n], ref[b*n], thr[b*n], f64 f_run, u32 nk, f32 fat[b*nk]`。

`b` 是**批次**（life_run 的历史是 8 条序列）；`gain`/`leak`/`pace` 是逐神经元的 (N,)，各批次共用。

## 逐位规则（从 P3.2/P3.5 继承，本内核又踩到两条）

1. **常数同形**：`1.0 - 0.9` 必须在 Python 里算成 f32 再传（`om_fat`），
   在 Rust 里写 `1.0f32 - 0.9f32` 与 torch 的 `1.0 - 0.9`（f64→f32）不是同一个数；
2. **状态必须跨段传递**：`fat` 不传就会每段归零（实测 C2 的假分歧就是这么来的）；
3. **顺序照抄**：`cur` 里池项是 fat → cross → own，`nv = ((leak*v + cur) + rec) - z*reset`；
4. **`pace` 只在自发期**：输入期用 `w_in[tok]*gain`，自发期用它自己的常数向量。

## 验收

```
python scripts/hybrid_parity.py       # N=1024：14 个配置（含 B=2、B=8）逐位
python scripts/hybrid_parity_big.py   # N=8836：3 个配置逐位
```

life_run 里另有端到端守卫：`--engine-parity N` 让前 N 个纪元两条引擎都跑、`torch.equal` 对拍
（N=8836、B=8 实测「纪元 0：hybrid 与 py 逐位相同」）。

## 常驻会话协议（`--stdio`）

帧 = `u32 len` + payload；payload[0] 是命令：

| cmd | 载荷 | 回包 |
| ---: | :--- | :--- |
| 1 `SETUP` | 旧格式整块（静态量 + 初态 + 第一段） | 旧格式（snaps + v/ref/thr/f_run/fat） |
| 2 `TICK` | `u32 steps_in, u32 steps_sp, f64 f_run, f32 gain[n], u32 hist[b*steps_in]` | `snaps + f_run + fat` |
| 3 `QUERY` | 空 | `v/ref/thr/f_run/fat` |

状态（`v/ref/z/thr/fat/f_run`）留在内核里；每 4 步的往返 **4.8 MB → ~0.3 MB**。

## 速度

| 实现 | N=8836、B=8、256 步 | 相对 |
| :--- | ---: | ---: |
| `run_spont`（torch） | 1.19–1.22 s | 1× |
| 每 4 步一个子进程 | 8.64 s | 0.12× |
| 常驻会话（首版） | 0.56–0.59 s | 1.8× |
| + 热循环优化（f32 缓冲、fan-major、整行写） | 0.46–0.48 s | 2.0× |
| **+ 快路径与去边界检查（unsafe）** | **0.41 s** | **2.17×** |

快路径：池项与局部场全关时（life_run 最常见），`fld`/`loc` 都退化成 `phi_g`，逐神经元不再查
`pid`/`nidx`；`ref_mode=0` 时再用裸指针去掉边界检查（`0..n` 全部在切片内，逐位对拍是它的守卫）。

热循环做了三件事（都不改算式）：`z` 先转 f32 缓冲、`wrec/pre` 转置成 fan-major
（按 j 取整行连续访问）、每批的 `snaps` 整行 `extend_from_slice` 而不是逐元素 `push`。

§8.3-2（≥3×）**还没过**：瓶颈是标量内层循环 + 每步 0.9 MB 的状态读写；
`target-cpu=native` 无收益。再往上要么 `get_unchecked`（unsafe），要么 SIMD 重排。
