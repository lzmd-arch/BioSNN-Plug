# 器审计：接线 vs 死旋钮

共 58 个器；**死旋钮 16 个**。

| 器 | 层 | 名字 | 状态 |
| ---: | :--- | :--- | :--- |
| 10 | RATE_MAP | `wear_met` | ✅ 接线 |
| 11 | RATE_MAP | `hetero_base` | ✅ 接线 |
| 12 | RATE_MAP | `hetero_aging` | ✅ 接线 |
| 13 | RATE_MAP | `hetero_lesion` | ✅ 接线 |
| 14 | RATE_MAP | `hetero_debt` | ✅ 接线 |
| 15 | RATE_MAP | `kappa_lesion` | ✅ 接线 |
| 16 | RATE_MAP | `kappa_metab` | ✅ 接线 |
| 17 | RATE_MAP | `kappa_base` | ✅ 接线 |
| 18 | RATE_MAP | `cap0_repair` | ✅ 接线 |
| 19 | RATE_MAP | `repair_per_epoch` | ✅ 接线 |
| 20 | RATE_MAP | `persist_k` | ✅ 接线 |
| 21 | RATE_MAP | `cal_epochs` | ✅ 接线 |
| 24 | LANGUAGE_MAP | `speak_threshold` | ✅ 接线 |
| 25 | LANGUAGE_MAP | `self_weight` | ✅ 接线 |
| 26 | LANGUAGE_MAP | `voice_pace` | ✅ 接线 |
| 27 | LANGUAGE_MAP | `say_temperature` | 💀 死旋钮 |
| 28 | LANGUAGE_MAP | `memory_leash` | 💀 死旋钮 |
| 29 | SHAPE_MAP | `basin_count` | 💀 死旋钮（被 SiG6 器 113 的 basin_count 遮蔽） |
| 30 | SHAPE_MAP | `basin_depth` | 💀 死旋钮（由 SiG6 器 113 推出，不读本体） |
| 31 | SHAPE_MAP | `anisotropy` | 💀 死旋钮 |
| 32 | CAL_MAP | `body_scale` | 💀 死旋钮 |
| 33 | TERM_MAP | `seizure_threshold` | ✅ 接线 |
| 34 | TERM_MAP | `break_strength` | 💀 死旋钮 |
| 35 | REG_MAP | `enhancer_gain` | 💀 死旋钮 |
| 36 | REG_MAP | `repressor_gain` | 💀 死旋钮 |
| 37 | EPI_MAP | `mark_rate` | 💀 死旋钮 |
| 38 | EPI_MAP | `mark_inherit` | 💀 死旋钮 |
| 39 | STRUCT_MAP | `dup_rate` | 💀 死旋钮 |
| 40 | STRUCT_MAP | `recomb_rate` | 💀 死旋钮 |
| 41 | GROWTH_MAP | `organ_growth` | 💀 死旋钮 |
| 42 | ANATOMY_MAP | `anat_0_dn` | ✅ 接线 |
| 43 | ANATOMY_MAP | `anat_0_up` | ✅ 接线 |
| 44 | ANATOMY_MAP | `anat_1_dn` | ✅ 接线 |
| 45 | ANATOMY_MAP | `anat_1_up` | ✅ 接线 |
| 46 | ANATOMY_MAP | `anat_2_dn` | ✅ 接线 |
| 47 | ANATOMY_MAP | `anat_2_up` | ✅ 接线 |
| 48 | ANATOMY_MAP | `anat_3_dn` | ✅ 接线 |
| 49 | ANATOMY_MAP | `anat_3_up` | ✅ 接线 |
| 50 | TOOL_MAP | `tool_trust` | 💀 死旋钮 |
| 51 | TOOL_MAP | `tool_appetite` | ✅ 接线 |
| 52 | TOOL_MAP | `memory_gain` | 💀 死旋钮 |
| 106 | SIG6_MAP | `authority_scope` | ✅ 接线 |
| 107 | SIG6_MAP | `dominance_gain` | ✅ 接线 |
| 108 | SIG6_MAP | `acceptance` | ✅ 接线 |
| 109 | SIG6_MAP | `tolerance` | ✅ 接线 |
| 110 | SIG6_MAP | `forget_rate` | ✅ 接线 |
| 111 | SIG6_MAP | `containment` | ✅ 接线 |
| 112 | SIG6_MAP | `access_policy` | ✅ 接线 |
| 113 | SIG6_MAP | `basin_count` | ✅ 接线 |
| 114 | SIG6_MAP | `defense_gain` | ✅ 接线 |
| 115 | SIG6_MAP | `pressure_rate` | ✅ 接线 |
| 116 | SIG6_MAP | `collapse_share` | ✅ 接线 |
| 117 | SIG6_MAP | `takeover_resist` | ✅ 接线 |
| 118 | SIG6_MAP | `prune_rate` | ✅ 接线 |
| 119 | SIG6_MAP | `D_low` | ✅ 接线 |
| 120 | SIG6_MAP | `D_high` | ✅ 接线 |
| 121 | SIG6_MAP | `entity_coupling` | ✅ 接线 |
| 122 | SIG6_MAP | `sleeve_affinity` | ✅ 接线 |

**死旋钮字面量**（供 `life_run.INERT_ORGANS` 对齐）：

```python
INERT_ORGANS = frozenset({27, 28, 29, 30, 31, 32, 34, 35, 36, 37, 38, 39, 40, 41, 50, 52})
```

