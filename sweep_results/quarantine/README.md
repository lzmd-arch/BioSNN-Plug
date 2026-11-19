# 废数据收容所（K-5）

**规矩**（借鸣潮"噬亡星"）：**只增不删、带原因与日期。**
错误与被弃用的数据不消失，也不假装它没发生——它们在这里。

| 字段 | 含义 |
| :--- | :--- |
| `date` | 登记日期 |
| `individual` | 个体（或文件） |
| `digest` / `path` | 定位 |
| `reason` | 为什么进来 |
| `status` | `kept`（保留）/ `superseded`（被取代） |

登记表：`registry.jsonl`（一行一条，append-only）。
