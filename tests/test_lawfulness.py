"""定律性守卫：**运行层里不许有说不清归属的数字**

判据来源：用户 2026-11-17 把命题改写对了——

> 要证的不是"她的行为不受代码影响"（恒假），
> 而是**代码只是物理定律和数学公式，不是"告诉一个系统怎么做"**。

四条判据里，"常数归属"这条可以静态查：每个数字要么来自基因组、要么来自测量、
要么是仪器。**`law=rate` 允许存在，但必须计数**——它不是罪，
**把 `rate` 伪装成 `genome` 才是罪。**

这条测试的作用不是消灭 `rate`，是**让它涨不动**。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_lawfulness import LAYER, offenders, summary

#: 未测量常数的预算。**想加就得显式改大这里，而改大是一次有记录的决定。**
#:
#: - 2026-11-17 首次审计：43
#: - 2026-11-18 接线 `f_target/i_pace/p_pace` 后：42（**第一次下降**）
#: - 2026-11-18 新增 `RATE_MAP` 12 个速率区间：54
#: - 2026-11-18 遗传的突变数 `N_MUT = 10`：**55**（实测 10 时 16/20 后代表型改变）
#: - 2026-11-18 代谢 v2：`K_DEV` / `K_DIM` / `K_JUMP` / `K_FB` 四个新速率：**59**
#:   （**四个都没有测量出处**——它们是这一轮新加的账单条款，下一笔账就是给它们找依据）
#: - 2026-11-18 `--dim-mode cross` 的族缓冲：**62**
#: - 2026-11-18 熵三笔账 `K_READ`/`K_COLLAPSE`/`TEMP_FALLBACK` 与温标区间：**65**
#:
#: **那 12 个不是白加的**：区间中点等于原有常数 ⇒ 物种平均不变，
#: 但**宽度仍是我们定的**。这 12 个数把"她活多久"从我们的常数换成了她的基因，
#: 代价是同时承认了 12 个新的未测量量。**下一笔账是给它们找测量出处。**
#:
#: **2026-11-18 显式抬到 72（一次）**：接通端粒酶时新增了未测量的速率常数
#: （`K_TELASE` / `K_TELASE_COST` / `TELO_E_MIN` / `HARVEST_MARGIN`）。
#: 抬的理由不是"懒得标定"，是**这四根必须存在才能让她自己调控寿命**——
#: 没有它们，"她调控后选择活多久"这件事无从发生。**下一笔账仍是给它们找测量出处。**
#:
#: **2026-11-19 显式抬到 73（一次）**：沉淀 v1 新增 `RETRY_PRIOR_P`（先验重验概率）。
#: 抬的理由：**没有它，祖先拉黑的先验就成了禁令**——S-3（不僵化）将无法成立，
#: 而那正是"地图要能被重画"的全部意义。这个数没有测量出处；
#: 下一笔账是用三代链给它找依据。
RATE_BUDGET = 73


def test_every_number_has_an_owner() -> None:
    """零未归属。任何一个新加的数字都必须当场说清它是谁的。"""
    bad = []
    for rel in LAYER:
        for ln, _c, val, text in offenders(Path(rel)):
            bad.append(f"{rel}:{ln} {val}  {text[:70]}")
    assert not bad, "未归属的数字：\n" + "\n".join(bad)


def test_unmeasured_constants_do_not_grow() -> None:
    """`law=rate`（我们拍的数）只能减少。"""
    got = summary(LAYER).get("rate", 0)
    assert got <= RATE_BUDGET, f"未测量常数 {got} 个，超出预算 {RATE_BUDGET}"


def test_the_gate_actually_bites() -> None:
    """守卫本身要能红：造一个裸常数，审计必须抓得到。"""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "evil.py"
        p.write_text("def f():\n    return 3.14159\n", encoding="utf-8")
        assert offenders(p), "审计对裸常数没有反应 ⇒ 它是个永远通过的门"


def test_slice_indices_are_not_constants() -> None:
    """**切片下标不是物理常数**（2026-11-28）：`seq[32:]`、`mn[:-4]` 里的数不进动力学。

    不排除它们时，life_run 报出来的大头是这一类——真正该看的未测量常数会被淹掉。
    """
    import tempfile

    from scripts.audit_lawfulness import offenders

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "slice_only.py"
        p.write_text(
            "def f(seq):\n"
            "    a = seq[32:]\n"
            "    b = seq[:-4]\n"
            "    return a + b\n",
            encoding="utf-8",
        )
        assert offenders(p) == [], offenders(p)
        # 但真正的裸常数仍然要被抓到
        p.write_text("def f():\n    return 7.77\n", encoding="utf-8")
        assert offenders(p), "排除切片以后把真常数也放过了"
