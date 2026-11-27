"""速率器：**她活多久，由她的基因组说**

用户 2026-11-18：「设计寿命应当是千年甚至亿年，但那个跨度要等她真正存活之后再谈。」
"真正存活"的第一条是：**不死于我们的常数**。

定律性审计查出 43 个 `law=rate`，其中这几组直接决定她的寿命。这一批测试守：

1. **老个体逐位不变**：只有 10 个器的个体读不到速率器 ⇒ 回退值 ⇒ 行为不变；
2. **新个体的寿命由她自己带**：22 个器的个体，12 个速率参数**各不相同**且都在区间内；
3. **孪生关系**：22 器个体的前 10 个器与 10 器个体相同 ⇒ 两者可直接比较，
   差异只能来自那 12 个速率器。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.silicon_genome import (
    BOUND_MAP,
    ORGAN_MAP,
    RATE_MAP,
    birth,
    engine_params,
    express,
    rate_params,
)


def test_old_individuals_have_no_rate_organs() -> None:
    """只有 10 个器的老个体读不到速率器 —— 回退值就是她原来的常数。"""
    seg = birth(11, n_organs=10)
    assert rate_params(seg) == {}


def test_new_individuals_carry_their_own_rates() -> None:
    """22 个器：12 个速率参数全在区间内，且**逐个体不同**。"""
    a = rate_params(birth(11, n_organs=22))
    b = rate_params(birth(12, n_organs=22))
    assert set(a) == {name for name, _lo, _hi in RATE_MAP}
    # **调控层会乘 0.5–1.5 的增益**（`regulatory_gain`，宪章 §2.4）：器值先落进
    # 区间 `[lo, hi]`，再乘增益 ⇒ 实际值只能保证在 `[lo·0.5, hi·1.5]` 内。
    # 这条测试原来断言的是 `[lo, hi]`——它在调速层接线之后就一直红着（2026-11-28 查实）。
    for name, lo, hi in RATE_MAP:
        assert lo * 0.5 - 1e-9 <= a[name] <= hi * 1.5 + 1e-9, name
    assert any(abs(a[k] - b[k]) > 1e-9 for k in a), "两个个体的速率完全相同 ⇒ 没接线"


def test_twins_differ_only_in_the_rate_organs() -> None:
    """22 器个体的**前 10 个器**与 10 器个体相同 ⇒ 差异只能来自速率器。"""
    old = birth(23, n_organs=10)
    new = birth(23, n_organs=22)
    eo, en = engine_params(old), engine_params(new)
    for k in eo:
        assert abs(eo[k] - en[k]) < 1e-9, k
    assert len(express(new)) == len(ORGAN_MAP) + len(BOUND_MAP) + 2 + len(RATE_MAP)
    assert len(express(old)) == len(ORGAN_MAP) + len(BOUND_MAP) + 2


def test_rate_ranges_are_centred_on_the_old_constants() -> None:
    """区间的中点要落在**现行的模块常数**上，否则物种平均被悄悄挪了。"""
    cents = {
        "wear_met": 6.0,
        "hetero_base": 0.02,
        "hetero_aging": 0.60,
        "hetero_lesion": 0.030,
        "hetero_debt": 0.004,
        "kappa_lesion": 2.0,
        "kappa_metab": 3.0,
        "kappa_base": 1.0,
        "cap0_repair": 1.5,
        "repair_per_epoch": 12.0,
        "persist_k": 3.0,
        "cal_epochs": 4.0,
    }
    for name, lo, hi in RATE_MAP:
        mid = (lo + hi) / 2.0
        assert abs(mid - cents[name]) < 1e-9, f"{name}: 中点 {mid} ≠ 现行 {cents[name]}"
