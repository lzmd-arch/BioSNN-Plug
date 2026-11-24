# 状态海审计

扫描到 11 份带 `mindsea` 的档案。

| 个体 | 纪元 | 状态 | 出生来源 | digest | 自验 | v_len | thaw |
| :--- | ---: | :--- | :--- | :--- | :--- | ---: | :--- |
| 7ca6e62b1cb1 | 2 | unknown（旧档无 body 字段） | parent-checkpoint | `391d1bf5c43a5a82` | ✅ | 8192 | 有 |
| 6e3ec4b90904 | 0 | unknown（旧档无 body 字段） | zero | `263da463853876ce` | ✅ | 8192 | 无 |
| 3bde23cf22e4 | 2 | alive | zero | `f6553bd75fb05812` | ✅ | 8192 | 有 |
| 527b770c5d3c | 0 | alive | zero | `d91daa1cea21b1d4` | ✅ | 8192 | 无 |
| fdb55727bef4 | 2 | alive | parent-checkpoint | `78d12e03e853dd5c` | ✅ | 8192 | 有 |
| 12f8899c8cb6 | 0 | alive | zero | `75b6dffc585d5f2c` | ✅ | 8192 | 无 |
| df2e496127ed | 9 | unknown（旧档无 body 字段） | — | `3bf02a7896c9a0b3` | ❌ 不一致 | 8192 | 无 |
| 5acb90b530a2 | 3 | unknown（旧档无 body 字段） | — | `68d59743cad09179` | ❌ 不一致 | 8192 | 无 |
| 42f11420b32a | 2 | alive | parent-checkpoint | `bf7f926aba035fed` | ✅ | 8192 | 有 |
| f0059bc3bad3 | 0 | alive | zero | `77cedb9287108436` | ✅ | 8192 | 无 |
| 4c78af4c062e | 1 | unknown（旧档无 body 字段） | — | `3e626afa1846ff9f` | ✅ | 8192 | 无 |

**自验通过 9/11**。

> 不一致的档案多半是 2026-11-20 之前的旧口径（digest 对未舍入的张量算）。**旧档案不改**：它们本来就不可自验，如实记。
