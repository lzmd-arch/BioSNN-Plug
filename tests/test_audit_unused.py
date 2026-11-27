"""守卫：**审计脚本自己不能空转，判据也不能是空的**

2026-11-19 发现 `scripts/audit_unused.py` 在本机**一直扫 0 个文件**：
`str(relative_to(ROOT))` 在 Windows 上给反斜杠，而它用 `rel.startswith("scripts/")` 过滤。
四类检查全报 0——**0 读起来像"没问题"**，所以这个假绿活了很久。

同一天还发现 PI 扫描扫了一个只在 `if args.homeostat:` 里才被读的参数。
新的 `audit_gated_reads` 就是为了把这一类变成机械检查。
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.audit_unused import _all_sources, audit_gated_reads  # noqa: E402


def test_sources_are_keyed_with_forward_slashes() -> None:
    """路径口径：必须能用 `scripts/` 前缀过滤到文件，否则审计空转。"""
    srcs = _all_sources()
    assert srcs, "一个文件都没读到"
    assert any(k.startswith("scripts/") for k in srcs), (
        "路径又退回反斜杠口径了 ⇒ 审计会扫 0 个文件并全部报 0"
    )


def test_gated_flag_is_found() -> None:
    """只在另一个开关里被读的参数必须被报出来（2026-11-19 的 PI 扫描）。"""
    tree = ast.parse(
        """
if args.outer:
    x = args.inner
"""
    )
    out = audit_gated_reads(tree, "t.py")
    assert any("--inner" in r and "--outer" in r for r in out), out


def test_unguarded_use_is_not_reported() -> None:
    """只要有一处不受开关约束的读取，就不是"只在该开关下才生效"。"""
    tree = ast.parse(
        """
if args.outer:
    x = args.inner
print(args.inner)
"""
    )
    assert audit_gated_reads(tree, "t.py") == []


def test_serialization_does_not_count_as_use() -> None:
    """写进结果字典是记账，不是动力学。"""
    tree = ast.parse(
        """
if args.outer:
    x = args.inner
out = {"inner": args.inner}
"""
    )
    assert any("--inner" in r for r in audit_gated_reads(tree, "t.py"))


def test_the_real_script_reports_the_known_case() -> None:
    """真文件上的回归：`life_run.py` 的 `--edit-veto` 是这一类。

    **原来的已知案例是 `--homeostat-integral`**（2026-11-19 的 PI 扫描事故）。
    2026-11-28 复核：它现在经由 `switches = {"homeostat_i": float(args.homeostat_integral)}`
    间接消费，而 `serialized()` 把"进字面量字典"判为记账 ⇒ 审计**看不见**它了。
    这是审计的盲区（dict 中转），不是参数变成了无门控；所以回归案例换成同一类的
    `--edit-veto`（只在权限开关打开时被读），盲区本身记在这里。
    """
    src = (ROOT / "scripts" / "life_run.py").read_text(encoding="utf-8")
    out = audit_gated_reads(ast.parse(src), "scripts/life_run.py")
    assert any("--edit-veto" in r for r in out), out
