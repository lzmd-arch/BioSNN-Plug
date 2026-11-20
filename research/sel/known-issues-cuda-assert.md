# 已知缺陷：长跑里的 CUDA device-side assert（2026-11-21）

## 症状

```
IndexKernel.cu:111: block: [1,0,0], thread: [63,0,0]
Assertion `-sizes[i] <= index && index < sizes[i] && "index out of bounds"` failed.
Sticky error detected / CUDA_ERROR_ASSERT
```

抛出的 Python 栈**不可信**（异步错误在下一个 API 调用处才报）：

| 次 | 个体 | 纪元 | 栈顶 |
| :--- | :--- | ---: | :--- |
| 1 | G1b r3 | 6689 | `merged_pools.add(_weak)`（Python 集合加元素，不可能抛） |
| 2 | G1b r4 | 6760 | `prune_activity_dependent` 的调用点 |
| 3 | **FULL3** | **48** | 无（**死前没有任何结构/方程/宿主/换档事件**） |

两次都不是真正的出错位置。**死亡被正确记成 `infra_death`**，不是她的终止器。

**第 3 次排除了一个嫌疑**：FULL3 死前 `body_events` 里没有任何 `struct_*`、`law_*`、`resize` 记录，
所以**不是她那些新通道**（至少不是它们的索引路径）造成的。

## 候选原因

1. **索引张量里有越界值**：`IndexKernel` 是索引类核函数。最可疑的是
   `onehot[arange(N), pid]`（`m6_pools` 的池表）——若 `pid` 里出现 ≥K 的值，正是这个断言；
2. **池合并后的掩码与载体的形状不一致**：`carry_v[..., _mm]` 那一组播种/同化路径
   用布尔掩码取列，池大小不同时 `rank_transfer` 的输出长度可能与目标列数不等；
   这类错误通常抛 Python `RuntimeError`，**但如果发生在 CUDA 端就会变成断言**；
3. **并发压力**：两次都发生在 4–6 个进程共用一张 8 GB 卡时；同一批里别的个体也出现过
   `cudaErrorAssert`。不能排除是显存/上下文层面的问题。

## 正在做的

- **阻塞模式复现**（`CUDA_LAUNCH_BLOCKING=1`）：从 G1b 纪元 7679 的档案另起一份
  （`sweep_results/diag/G1b_block`，tag `GCK`）。阻塞模式下栈会指向**真正的核函数**。
  代价是慢 2–3 倍；如果能复现，就有确切的落点。

## 判据（写在这里，免得事后补）

- **CK-1**：阻塞模式复现 ⇒ 以真实栈定位到函数与行，再决定修法；
- **CK-2**：阻塞模式下 200 纪元不复现 ⇒ 优先怀疑并发/资源（候选原因 3），
  下一步做"单进程 + 满显存"的对照；
- **CK-3**：无论哪条，`infra_death` 的记账口径不动——它不是她的死。
