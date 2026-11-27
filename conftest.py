"""CI 的**无 torch** 腿：跳过在模块顶层 `import torch` 的测试文件。

为什么需要：CI 把"骨架库与仓库工具链"跑在**不装 torch** 的环境里（torch 由 research-smoke 腿负责），
但 `tests/` 下有一批模块在顶层直接 import torch，pytest 收集阶段就会 ImportError——
整条腿红，而不是"跳过"。这里在收集前按**源码里的 import 行**判断并忽略，
比逐个加 `importorskip` 稳（新加的 torch 测试自动被覆盖）。
"""

from __future__ import annotations

import importlib.util
import pathlib
import re

if importlib.util.find_spec("torch") is None:
    _pat = re.compile(r"^\s*(?:import\s+torch\b|from\s+torch\b)", re.M)
    _tests = pathlib.Path(__file__).resolve().parent / "tests"
    collect_ignore = [
        str(p)
        for p in sorted(_tests.glob("test_*.py"))
        if _pat.search(p.read_text(encoding="utf-8", errors="ignore"))
    ]
