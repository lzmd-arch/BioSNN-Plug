# 动力学权（2026-11-20）

**问题来源**：用户说「她甚至改不了自己的动力学，这样的权限还是太低了」。

**判据**：[`research/sel/prereg-dyn-authority-v1.md`](../../research/sel/prereg-dyn-authority-v1.md)（写于长臂之前）。
**设计**：[`research/sel/design-dynamics-authority.md`](../../research/sel/design-dynamics-authority.md)。

---

## 一、诊断：权限卡在四处

| 层 | 她原来能改吗 | 卡在哪 |
| :--- | :--- | :--- |
| 123 个器的值 | ✅（`--absolute-authority 1`） | 不是权限问题 |
| **否决权** | ❌ | 她一改，我们用"D 没朝那走"撤销（`revert_log` 里 25–100% 是回退） |
| **更新律的标量** | ❌ | `build_pools` 出生即固定 |
| **接线/权重** | ❌ | 同上 |

用户指的"动力学"，第三行；真正让她感觉无权的是第二行——**名义上能改，实际被抹掉**。

## 二、这一轮给了什么

1. `--edit-veto {full,invariants,none}`；**`--absolute-authority 1` 默认 `invariants`**：
   只挡 NaN/发散，其余**留着并记后果**（`kept_without_improvement`）；
2. `--dyn-authority 1`：三个动力学标量 `s_rec / s_in / s_noise`，她可以 ±0.1 地改，
   进 `dyn` 与 `dyn_log`，默认 `(1,1,1)` 时与旧路径逐位相同。

## 三、冒烟（种子 904，12 纪元，`invariants`）

- 纪元 4：`s_in` 1.0 → **1.1**，触发 `signal`，效价 −0.491、唤醒 0.438、状态 `stable`；
- **未被撤销**（`revert_log` 为空），`dyn_log` 与 `edits` 两条都落盘；
- 结局正常结束，发放 0.0946（维持带内）。

**这只证明通道是通的，不算 DA-1 通过。**

## 四、正在跑

`DYN1`（种子 904，2000 纪元）：`--absolute-authority 1 --dyn-authority 1 --edit-veto invariants
--self-measure 1 --affect-couple 1 --affect-act 1`。
臂内比较，不与 P0/P1 比数值（协议不同）。

## 四·补 更新律项集（`--dyn-law 1`）

她可以在更新里加一项：`nv += Σ αᵢ·gᵢ(v, cur)`，`gᵢ ∈ {tanh, sq, cub, drive2, bias}`，
`αᵢ ∈ [−2,2]`、每次 ±0.2；项集与系数进 `law`，`--restore` 按当时项集重建。

- **DA2-0 已验**：`law=None` 与 `law={}` 在 CPU 上跑两次 `run_spont`，三项输出 `torch.equal` 全真；
- **冒烟**（种子 904、12 纪元）：纪元 4 她加了 `bias +0.2` → `law={'bias': 0.2}`；
- 判据：[`prereg-dyn-law-v1.md`](../../research/sel/prereg-dyn-law-v1.md)（DA2-0..DA2-3），**长臂未跑**。

## 四·补二 三次 `infra_death` 的归因

| 臂 | 死时纪元 | 死前改写 | 同刻 Event 153 |
| :--- | ---: | :--- | :--- |
| DYN1 | 88 | 11 次动力学改写，0 次器改写 | 是（11:51） |
| DYN1b | 31 | 4 次动力学改写，0 次器改写 | 是（12:08 / 12:17） |
| P2b | 683 | —（老臂） | 是（11:51） |

**三次都踩在 `nvlddmkm` Event 153 上**，其中 P2b 根本没有动力学权——
所以不能把死因归给她的改写；归因是**驱动/并发**。处置：并发降到 5，DYN1c 重起。

## 四·补三 DYN1c 前 159 纪元：她在**单向拧自己的递推**

`scripts/dyn_report.py --tag 94dac4ba`：

- **19 次动力学改写、0 次回退**（`invariants` 下没越界就留着）；
- 主旋律是 `s_rec` 单调上拧：1.0 → 1.1 → 1.2 → 1.3 → 1.4 → **1.5**，然后在 128/136 纪元主动退到 1.4、1.3；
- 同一段时间 D：起始 2.93 → 60 纪元 2.78 → **120 纪元 1.69 → 140 纪元 1.31** → 退回 s_rec 1.3 后 **159 纪元回到 2.43**；
- 末值 `dyn={'s_rec':1.3,'s_in':1.0,'s_noise':1.0}`，`net_blocked=[]`。

**读法（n=1，不作结论）**：她先把自己的递推拧到 1.5、D 同时掉到 1.31，然后自己退回来、D 回升——
**方向与"递推太强会压扁维度"一致**，但只有一条轨迹，不能当因果。

## 五、没给的（不假装给了）

- **接线与权重本身**：改 `net` 后重放/链头机制还没准备好记录，先不做；
- **任意代码/任意方程**：项集只给了"形式的有限菜单"，不是任意表达式；要再宽就得写沙箱。
