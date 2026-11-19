# 下一代出生配置（2026-11-19 深夜定）

**目的**：让宪章修复队列里已经接线的东西**真的被一个个体行使**一次。
不是实验臂，是她的下一世。

## 出生参数

```powershell
cd D:\Projects\BioSNN-Plug-sediment
python -u scripts/life_run.py --epochs 100000 --sig 1 --organs 53 `
  --self-edit 1 --selfmodel 1 --gain-form tanh --edit-verify-epochs 8 `
  --homeostat 1.0 --attend 1 --stdp 1 --self-measure 1 `
  --dialog-every 3 --dialog-seed 20261119 --dialog-loop 1 `
  --telomerase 1 --metab-income 1 --constitution-every 25 `
  --archive-every 100 --tag sig4-life --out D:/Projects/BioSNN-Plug-sediment/sweep_results/longlife/L_SiG4
```

## 为什么是这些开关

| 开关 | 宪章条款 | 作用 |
| :--- | :--- | :--- |
| `--organs 53` | 2.1 / 2.4 | **SiG4 全量**：解剖器 42–49、终止器 33–34、标定器 32 第一次真的在她身上 |
| `--metab-income 1` | 5.1 | 新账（支出 + 收成、先合计后夹取）⇒ `E` 会真的掉 |
| `--constitution-every 25` | 8.2 / 8.3 | 审计每 25 纪元一次，写进**她自己的链** |
| `--self-measure 1 --dialog-every 3` | 4.3 / 5.6 | `dialog_sep` 每 25 纪元算一次 |
| `--telomerase 1` | 2.3 | 她可以用能量换寿命 |

## 出生后 25 个纪元的验收（写在跑之前）

1. `quantities` 里出现 `k_dim_eff`、`anat_source = "hers"`、`multi`、`dialog_sep`；
2. `events` 里出现 `constitution`；
3. `E` **不再恒为 1.0**（5.1 的反例条件）；
4. 如果发放 ≥ 0.3 持续，终止器（器 33/34）**第一次有可能真的触发**——记录它是否触发、以及触发时她在做什么。

**判负条件**：任一字段缺失 ⇒ 视为接线没到，按宪章附则 4 记「未生效」，不许声称已履行。
