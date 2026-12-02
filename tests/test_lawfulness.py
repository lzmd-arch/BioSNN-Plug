"""定律性守卫：**运行层里不许有说不清归属的数字**

判据来源：用户 2026-11-17 把命题改写对了——

> 要证的不是"她的行为不受代码影响"（恒假），
> 而是**代码只是物理定律和数学公式，不是"告诉一个系统怎么做"**。

四条判据里，"常数归属"这条可以静态查：每个数字要么来自基因组、要么来自测量、
要么是仪器。**`law=rate` 允许存在，但必须计数**——它不是罪，
**把 `rate` 伪装成 `genome` 才是罪。**

## 2026-11-30 改成**增量棘轮**（方案 C，用户拍板 A+C）

原来的两条是「未归属 = 0」与「`rate` ≤ 预算」。查下来前者守不住：542 个未归属逐个标注
会把 `rate` 从 77 推到 250–350，而那是预算 73 的 3–5 倍 —— 因为**73 量的一直是标注覆盖率，
不是常数个数**（台账 v108）。

所以守卫改成「**存量记账、新增必声明**」：

- 历史未归属按**内容键**记在 `scripts/lawfulness_baseline.json`（键不含行号 ⇒
  加空行、改行号都不算新增；**改了一个未归属的数字**会改变那一行文本 ⇒ 记成新键 ⇒ 红）；
- **新增的未归属常数必须显式 `--rebaseline` 重录一次**，那次 diff 就是声明；
- 存量由 A 批次分批清偿（台账 v108 的 A），每清一批就把基线写小。

这条门今天就能绿，而且它守的正是真问题：**不许再涨**。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_lawfulness import (
    BASELINE_PATH,
    LAYER,
    new_unowned,
    offenders,
    summary,
    unowned_keys,
)

#: `law=rate` 的上限。**注意它量的是"被标注出来的未测量常数"**，不是系统里的常数总数。
#: A 批次把存量标注出来时，这个数会**显式地**跟着涨——每次涨都要在同一个提交里写清原因。
#:
#: - 2026-11-17 首次审计：43
#: - 2026-11-18 接线 `f_target/i_pace/p_pace` 后：42（**第一次下降**）
#: - 2026-11-18 新增 `RATE_MAP` 12 个速率区间：54
#: - 2026-11-18 遗传的突变数 `N_MUT = 10`：**55**
#: - 2026-11-18 代谢 v2 四个新速率：**59**
#: - 2026-11-18 `--dim-mode cross` 的族缓冲：**62**
#: - 2026-11-18 熵三笔账与温标区间：**65**
#: - 2026-11-18 端粒酶四根新速率：**72**
#: - 2026-11-19 沉淀 v1 的 `RETRY_PRIOR_P`：**73**
#: - 2026-11-30 方案 C 落地时的实测值：**77**（超预算 4；见 v108）
#: - 2026-11-30 **A 批次 1**（`silicon_genome.py` 44 + `selfmodel.py` 1 全部标注）：**113**。
#:   涨的原因不是新增机制，是**把一直没标注的映射量程标出来了**——基因组 → 表型的区间端点
#:   （`0.3 + 0.6·x`、`5.0 + 195.0·x` 一类）本来就是我们定的数，只是以前没进计数。
#:   只有 1 条走了 `law=measured:sig7-200seeds`（有实测出处）。另有 1 行混着结构计数与量程端点，**按更严的一侧记成 rate**（宁可多计）。
#: - 2026-11-30 **A 批次 2b**（`main()` 之外那 63 个逐条判：42 仪器 / 21 速率，17 个因行长先跳过）：**131**。
#: - 2026-11-30 **A 批次 2c**（`main()` 前 72 个逐条判：24 仪器 / 36 速率，10 个因行长跳过）：**167**。
#: - 2026-12-01 **A 批次 2d**（`main()` 再 64 个逐条判；另把 21 条超长的 `ap.add_argument` 拆行标注）：**172**。
#: - 2026-12-01 **A 批次 2e**（`main()` 剩下 75 个短行一次判完，41 仪器 / 34 速率）：**214**。
#: - 2026-12-01 **A 批次 2f**（剩 94 个全是超长行，改用上方独行注释）：**222**。
#: - 2026-12-01 **A 批次 2g 收尾**：四个文件的未归属清零，**存量基线文件变空**；
#:   真实 rate 在 236 —— 这才是「我们拍的常数」的实际规模，棘轮从这儿重新起算。
# 236 → **237**（2026-12-01，台账 v123）：`--viability-guard` 的**撤回窗口 3 个纪元**
# 是判断常数（`law=rate`），没有测量来源；多出来的就是它一个。
# 237 → **238**（2026-12-01，同上）：可存活闸的**塌陷判据 0.34**（跌到改写前的 1/3
# 以下才算它造成的）。1001 上实测：不加这条，闸在纪元 3/11 误触启动瞬态。
# 238 → **239**（2026-12-02，台账 v132）：`RESEED_FRAC = 0.1` —— 重播种把状态
# 推开多远（占她当前标准差的比例），判断常数、无测量来源。
# 239 → **242**（2026-12-02，台账 v133）：水平恒温器的三个判断常数显式声明了——
# 每纪元步长上下限 [0.85, 1.15]、乘子下限 0.2、以及新旗标 --fire-homeostat-max 的默认顶 6.0。
# 它们原来只在相邻注释里共用一个 law= 标记，拆开写之后各自计数。
# 242 → **243**（2026-12-02，台账 v147）：基因组解析缓存的格数 `_DECODE_CACHE = 8`
# —— 同时活着的段数（一个个体一条），判断常数、无测量来源。
RATE_BUDGET = 243


def test_baseline_exists() -> None:
    """基线**文件**必须在——内容可以是空的，存量还清之后它本来就该是空的。

    要防的是"有人把文件删了让比对无处可依"，不是"文件里还有没有欠账"。
    """
    assert BASELINE_PATH.exists(), (
        f"缺少 {BASELINE_PATH.name}：跑 `python scripts/audit_lawfulness.py --rebaseline`"
    )


def test_no_new_unowned_numbers() -> None:
    """**新增**的未归属常数必须当场说清是谁的（存量记账见模块文档）。"""
    new = new_unowned()
    assert not new, (
        "新增的未归属常数：\n"
        + "\n".join(f"  {n}× {k}" for k, n in sorted(new.items()))
        + "\n\n要么给它 `# law=...`，要么显式 `--rebaseline`（那次 diff 就是声明）。"
    )


def test_the_ratchet_bites() -> None:
    """守卫本身要能红：**改掉**一个未归属的数字，内容键必须变。"""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "evil.py"
        p.write_text("def f():\n    return 3.14159\n", encoding="utf-8")
        before = unowned_keys(p)
        assert before, "审计对裸常数没有反应 ⇒ 它是个永远通过的门"
        p.write_text("def f():\n    return 2.71828\n", encoding="utf-8")
        after = unowned_keys(p)
        assert set(after) - set(before), "改了一个未归属的数字却没记成新键 ⇒ 棘轮形同虚设"


def test_line_shifts_do_not_create_new_keys() -> None:
    """**行号不该进键**：加空行、插注释、挪位置都不许判成"新增"。"""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "same.py"
        p.write_text("def f():\n    return 3.14159\n", encoding="utf-8")
        before = unowned_keys(p)
        p.write_text(
            "import os\n\n\ndef f():\n    # 一句无害的注释\n    return 3.14159\n",
            encoding="utf-8",
        )
        assert unowned_keys(p) == before


def test_unmeasured_constants_do_not_grow() -> None:
    """`law=rate`（我们拍的数）只能按 A 批次的记录往上抬，不许悄悄涨。"""
    got = summary(LAYER).get("rate", 0)
    assert got <= RATE_BUDGET, (
        f"未测量常数 {got} 个，超出记录值 {RATE_BUDGET}。涨可以，但要在同一个提交里写下为什么涨。"
    )


def test_the_gate_actually_bites() -> None:
    """守卫本身要能红：造一个裸常数，审计必须抓得到。"""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "evil2.py"
        p.write_text("def f():\n    return 3.14159\n", encoding="utf-8")
        assert offenders(p), "审计对裸常数没有反应 ⇒ 它是个永远通过的门"


def test_slice_indices_are_not_constants() -> None:
    """**切片下标不是物理常数**（2026-11-28）：`seq[32:]`、`mn[:-4]` 里的数不进动力学。

    不排除它们时，life_run 报出来的大头是这一类——真正该看的未测量常数会被淹掉。
    """
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "slice_only.py"
        p.write_text(
            "def f(seq):\n    a = seq[32:]\n    b = seq[:-4]\n    return a + b\n",
            encoding="utf-8",
        )
        assert offenders(p) == [], offenders(p)
        # 但真正的裸常数仍然要被抓到
        p.write_text("def f():\n    return 7.77\n", encoding="utf-8")
        assert offenders(p), "排除切片以后把真常数也放过了"
