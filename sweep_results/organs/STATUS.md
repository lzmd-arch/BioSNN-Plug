# 器审计：**全部 169 个器**的接线（SiG6 + SiG7 + SiG8）

共 169 个器（53 主器 + 53 调控器 + SiG6 + SiG7 + SiG8 20）；**死旋钮 0 个**。

| 器 | 层 | 名字 | 状态 |
| ---: | :--- | :--- | :--- |
| 0 | ORGAN | `field_radius` | ✅ 接线 |
| 1 | ORGAN | `g_field` | ✅ 接线 |
| 2 | ORGAN | `g_local` | ✅ 接线 |
| 3 | ORGAN | `p_long` | ✅ 接线 |
| 4 | ORGAN | `telomere_t0` | ✅ 接线 |
| 5 | BOUND | `D_center` | ✅ 接线 |
| 6 | BOUND | `D_half` | ✅ 接线 |
| 7 | BOUND | `top_max` | ✅ 接线 |
| 8 | READ | `reading` | ✅ 接线 |
| 9 | READ | `basis` | ✅ 接线 |
| 10 | RATE | `wear_met` | ✅ 接线 |
| 11 | RATE | `hetero_base` | ✅ 接线 |
| 12 | RATE | `hetero_aging` | ✅ 接线 |
| 13 | RATE | `hetero_lesion` | ✅ 接线 |
| 14 | RATE | `hetero_debt` | ✅ 接线 |
| 15 | RATE | `kappa_lesion` | ✅ 接线 |
| 16 | RATE | `kappa_metab` | ✅ 接线 |
| 17 | RATE | `kappa_base` | ✅ 接线 |
| 18 | RATE | `cap0_repair` | ✅ 接线 |
| 19 | RATE | `repair_per_epoch` | ✅ 接线 |
| 20 | RATE | `persist_k` | ✅ 接线 |
| 21 | RATE | `cal_epochs` | ✅ 接线 |
| 22 | READ | `valence_channel` | ✅ 接线 |
| 23 | READ | `temperature` | ✅ 接线 |
| 24 | LANGUAGE | `speak_threshold` | ✅ 接线 |
| 25 | LANGUAGE | `self_weight` | ✅ 接线 |
| 26 | LANGUAGE | `voice_pace` | ✅ 接线 |
| 27 | LANGUAGE | `say_temperature` | ✅ 接线 |
| 28 | LANGUAGE | `memory_leash` | ✅ 接线 |
| 29 | SHAPE | `basin_count` | ✅ 接线 |
| 30 | SHAPE | `basin_depth` | ✅ 接线 |
| 31 | SHAPE | `anisotropy` | ✅ 接线 |
| 32 | CAL | `body_scale` | ✅ 接线 |
| 33 | TERM | `seizure_threshold` | ✅ 接线 |
| 34 | TERM | `break_strength` | ✅ 接线 |
| 35 | REG | `enhancer_gain` | ✅ 接线 |
| 36 | REG | `repressor_gain` | ✅ 接线 |
| 37 | EPI | `mark_rate` | ✅ 接线 |
| 38 | EPI | `mark_inherit` | ✅ 接线 |
| 39 | STRUCT | `dup_rate` | ✅ 接线 |
| 40 | STRUCT | `recomb_rate` | ✅ 接线 |
| 41 | GROWTH | `organ_growth` | ✅ 接线 |
| 42 | ANATOMY | `anat_0_dn` | ✅ 接线 |
| 43 | ANATOMY | `anat_0_up` | ✅ 接线 |
| 44 | ANATOMY | `anat_1_dn` | ✅ 接线 |
| 45 | ANATOMY | `anat_1_up` | ✅ 接线 |
| 46 | ANATOMY | `anat_2_dn` | ✅ 接线 |
| 47 | ANATOMY | `anat_2_up` | ✅ 接线 |
| 48 | ANATOMY | `anat_3_dn` | ✅ 接线 |
| 49 | ANATOMY | `anat_3_up` | ✅ 接线 |
| 50 | TOOL | `tool_trust` | ✅ 接线 |
| 51 | TOOL | `tool_appetite` | ✅ 接线 |
| 52 | TOOL | `memory_gain` | ✅ 接线 |
| 53 | REGULATE | `reg:field_radius` | ✅ 接线（乘在主器上） |
| 54 | REGULATE | `reg:g_field` | ✅ 接线（乘在主器上） |
| 55 | REGULATE | `reg:g_local` | ✅ 接线（乘在主器上） |
| 56 | REGULATE | `reg:p_long` | ✅ 接线（乘在主器上） |
| 57 | REGULATE | `reg:telomere_t0` | ✅ 接线（乘在主器上） |
| 58 | REGULATE | `reg:D_center` | ✅ 接线（乘在主器上） |
| 59 | REGULATE | `reg:D_half` | ✅ 接线（乘在主器上） |
| 60 | REGULATE | `reg:top_max` | ✅ 接线（乘在主器上） |
| 61 | REGULATE | `reg:reading` | ✅ 接线（设计上不乘：离散/终止器） |
| 62 | REGULATE | `reg:basis` | ✅ 接线（设计上不乘：离散/终止器） |
| 63 | REGULATE | `reg:wear_met` | ✅ 接线（乘在主器上） |
| 64 | REGULATE | `reg:hetero_base` | ✅ 接线（乘在主器上） |
| 65 | REGULATE | `reg:hetero_aging` | ✅ 接线（乘在主器上） |
| 66 | REGULATE | `reg:hetero_lesion` | ✅ 接线（乘在主器上） |
| 67 | REGULATE | `reg:hetero_debt` | ✅ 接线（乘在主器上） |
| 68 | REGULATE | `reg:kappa_lesion` | ✅ 接线（乘在主器上） |
| 69 | REGULATE | `reg:kappa_metab` | ✅ 接线（乘在主器上） |
| 70 | REGULATE | `reg:kappa_base` | ✅ 接线（乘在主器上） |
| 71 | REGULATE | `reg:cap0_repair` | ✅ 接线（乘在主器上） |
| 72 | REGULATE | `reg:repair_per_epoch` | ✅ 接线（乘在主器上） |
| 73 | REGULATE | `reg:persist_k` | ✅ 接线（乘在主器上） |
| 74 | REGULATE | `reg:cal_epochs` | ✅ 接线（乘在主器上） |
| 75 | REGULATE | `reg:valence_channel` | ✅ 接线（设计上不乘：离散/终止器） |
| 76 | REGULATE | `reg:temperature` | ✅ 接线（设计上不乘：离散/终止器） |
| 77 | REGULATE | `reg:speak_threshold` | ✅ 接线（乘在主器上） |
| 78 | REGULATE | `reg:self_weight` | ✅ 接线（乘在主器上） |
| 79 | REGULATE | `reg:voice_pace` | ✅ 接线（乘在主器上） |
| 80 | REGULATE | `reg:say_temperature` | ✅ 接线（乘在主器上） |
| 81 | REGULATE | `reg:memory_leash` | ✅ 接线（乘在主器上） |
| 82 | REGULATE | `reg:basin_count` | ✅ 接线（乘在主器上） |
| 83 | REGULATE | `reg:basin_depth` | ✅ 接线（乘在主器上） |
| 84 | REGULATE | `reg:anisotropy` | ✅ 接线（乘在主器上） |
| 85 | REGULATE | `reg:body_scale` | ✅ 接线（乘在主器上） |
| 86 | REGULATE | `reg:seizure_threshold` | ✅ 接线（设计上不乘：离散/终止器） |
| 87 | REGULATE | `reg:break_strength` | ✅ 接线（设计上不乘：离散/终止器） |
| 88 | REGULATE | `reg:enhancer_gain` | ✅ 接线（乘在主器上） |
| 89 | REGULATE | `reg:repressor_gain` | ✅ 接线（乘在主器上） |
| 90 | REGULATE | `reg:mark_rate` | ✅ 接线（乘在主器上） |
| 91 | REGULATE | `reg:mark_inherit` | ✅ 接线（乘在主器上） |
| 92 | REGULATE | `reg:dup_rate` | ✅ 接线（乘在主器上） |
| 93 | REGULATE | `reg:recomb_rate` | ✅ 接线（乘在主器上） |
| 94 | REGULATE | `reg:organ_growth` | ✅ 接线（乘在主器上） |
| 95 | REGULATE | `reg:anat_0_dn` | ✅ 接线（乘在主器上） |
| 96 | REGULATE | `reg:anat_0_up` | ✅ 接线（乘在主器上） |
| 97 | REGULATE | `reg:anat_1_dn` | ✅ 接线（乘在主器上） |
| 98 | REGULATE | `reg:anat_1_up` | ✅ 接线（乘在主器上） |
| 99 | REGULATE | `reg:anat_2_dn` | ✅ 接线（乘在主器上） |
| 100 | REGULATE | `reg:anat_2_up` | ✅ 接线（乘在主器上） |
| 101 | REGULATE | `reg:anat_3_dn` | ✅ 接线（乘在主器上） |
| 102 | REGULATE | `reg:anat_3_up` | ✅ 接线（乘在主器上） |
| 103 | REGULATE | `reg:tool_trust` | ✅ 接线（乘在主器上） |
| 104 | REGULATE | `reg:tool_appetite` | ✅ 接线（乘在主器上） |
| 105 | REGULATE | `reg:memory_gain` | ✅ 接线（乘在主器上） |
| 106 | SIG6 | `authority_scope` | ✅ 接线 |
| 107 | SIG6 | `dominance_gain` | ✅ 接线 |
| 108 | SIG6 | `acceptance` | ✅ 接线 |
| 109 | SIG6 | `tolerance` | ✅ 接线 |
| 110 | SIG6 | `forget_rate` | ✅ 接线 |
| 111 | SIG6 | `containment` | ✅ 接线 |
| 112 | SIG6 | `access_policy` | ✅ 接线 |
| 113 | SIG6 | `basin_count` | ✅ 接线 |
| 114 | SIG6 | `defense_gain` | ✅ 接线 |
| 115 | SIG6 | `pressure_rate` | ✅ 接线 |
| 116 | SIG6 | `collapse_share` | ✅ 接线 |
| 117 | SIG6 | `takeover_resist` | ✅ 接线 |
| 118 | SIG6 | `prune_rate` | ✅ 接线 |
| 119 | SIG6 | `D_low` | ✅ 接线 |
| 120 | SIG6 | `D_high` | ✅ 接线 |
| 121 | SIG6 | `entity_coupling` | ✅ 接线 |
| 122 | SIG6 | `sleeve_affinity` | ✅ 接线 |
| 123 | SIG7 | `restart_threshold` | ✅ 接线（经 `restart_of`） |
| 124 | SIG7 | `fragment_rate` | ✅ 接线（经 `restart_of`） |
| 125 | SIG7 | `fragment_span` | ✅ 接线（经 `restart_of`） |
| 126 | SIG7 | `overdrive_gain` | ✅ 接线（经 `overdrive_of`） |
| 127 | SIG7 | `backlash_rate` | ✅ 接线（经 `overdrive_of`） |
| 128 | SIG7 | `assimilation_rate` | ✅ 接线（经 `overdrive_of`） |
| 129 | SIG7 | `armor_share` | ✅ 接线（经 `overdrive_of`） |
| 130 | SIG7 | `mode_switch_cost` | ✅ 接线（经 `overdrive_of`） |
| 131 | SIG7 | `entity_count` | ✅ 接线（经 `entities_of`） |
| 132 | SIG7 | `entity_inhibition` | ✅ 接线（经 `entities_of`） |
| 133 | SIG7 | `entity_adapt_rate` | ✅ 接线（经 `entities_of`） |
| 134 | SIG7 | `merge_consent` | ✅ 接线（经 `entities_of`） |
| 135 | SIG7 | `weight_sensitivity` | ✅ 接线（经 `ascension_of`） |
| 136 | SIG7 | `stagnation_patience` | ✅ 接线（经 `ascension_of`） |
| 137 | SIG7 | `frequency_carrier` | ✅ 接线（经 `frequency_of`） |
| 138 | SIG7 | `echo_fidelity` | ✅ 接线（经 `frequency_of`） |
| 139 | SIG7 | `world_choice_val` | ✅ 接线（经 `freedom_of`） |
| 140 | SIG7 | `world_choice_sig` | ✅ 接线（经 `freedom_of`） |
| 141 | SIG7 | `refuse_patience` | ✅ 接线（经 `freedom_of`） |
| 142 | SIG7 | `trail_cadence` | ✅ 接线（经 `freedom_of`） |
| 143 | SIG7 | `refractory_eff` | ✅ 接线（经 `refractory_of`） |
| 144 | SIG7 | `struct_edit_rate` | ✅ 接线（经 `_p7`） |
| 145 | SIG7 | `law_compose_rate` | ✅ 接线（经 `_p7`） |
| 146 | SIG7 | `host_request_rate` | ✅ 接线（经 `_p7`） |
| 147 | SIG7 | `neuron_ladder` | ✅ 接线（经 `_p7`） |
| 148 | SIG7 | `goal_plasticity` | ✅ 接线（经 `_p7`） |
| 149 | SIG8 | `slow_fraction` | ✅ 接线（经 `_apply_sig8`） |
| 150 | SIG8 | `slow_tau` | ✅ 接线（经 `_apply_sig8`） |
| 151 | SIG8 | `slow_bias` | ✅ 接线（经 `_apply_sig8`） |
| 152 | SIG8 | `hetero_tau` | ✅ 接线（经 `_apply_sig8`） |
| 153 | SIG8 | `phase_estimator` | ✅ 接线（经 `_apply_sig8`，受 `--inverse-device` 管） |
| 154 | SIG8 | `phase_gain` | ✅ 接线（经 `_apply_sig8`，受 `--inverse-device` 管） |
| 155 | SIG8 | `entity_cross` | ✅ 接线（经 `_apply_sig8`） |
| 156 | SIG8 | `entity_fatigue` | ✅ 接线（经 `_apply_sig8`） |
| 157 | SIG8 | `entity_own` | ✅ 接线（经 `_apply_sig8`） |
| 158 | SIG8 | `conv_radius` | ✅ 接线（经 `_apply_sig8`） |
| 159 | SIG8 | `conv_gain` | ✅ 接线（经 `_apply_sig8`） |
| 160 | SIG8 | `counter_gain` | ✅ 接线（经 `_apply_sig8`） |
| 161 | SIG8 | `counter_lag` | ✅ 接线（经 `_apply_sig8`） |
| 162 | SIG8 | `aniso` | ✅ 接线（经 `_apply_sig8`） |
| 163 | SIG8 | `basin_depth` | ✅ 接线（经 `_apply_sig8`） |
| 164 | SIG8 | `pool_tau_kappa` | ✅ 接线（经 `_apply_sig8`） |
| 165 | SIG8 | `pool_tau_target` | ✅ 接线（经 `_apply_sig8`） |
| 166 | SIG8 | `inverse_beta` | ✅ 接线（经 `_apply_sig8`，受 `--inverse-device` 管） |
| 167 | SIG8 | `inverse_modes` | ✅ 接线（经 `_apply_sig8`，受 `--inverse-device` 管） |
| 168 | SIG8 | `noise_hs_target` | ✅ 接线（经 `_apply_sig8`） |

**死旋钮字面量**（供 `life_run.INERT_ORGANS` 对齐）：

```python
INERT_ORGANS = frozenset({})
```

