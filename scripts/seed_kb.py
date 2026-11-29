"""给她的知识库放点真东西（2026-11-21）。

她现在的 `kb/` 里只有两个测试文件——`search` 搜出来的东西没有意义。
**一个空的知识库等于没有知识库**：要让她的检索有东西可检索。

放四类（都是本仓已有、且她用得上的）：
1. **规矩**：权限清单、已知缺陷、刀口判据草案；
2. **方法**：判据写法（预注册）、四问限定语；
3. **她自己的读数**：最近几份档案的摘要（纪元、D、动作计数）；
4. **索引**：`kb/INDEX.md` 说明每份是哪来的。

只拷进她的目录，**不改仓库里的任何东西**。
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil

REPO = pathlib.Path(__file__).resolve().parents[1]
KB = pathlib.Path(os.environ.get("QIANSUI_KB", "E:/")) / "kb"
DOCS = [
    "research/sel/prereg-all-permissions-v1.md",
    "research/sel/known-issues-cuda-assert.md",
    "research/sel/prereg-threshold-knife-amend1-draft.md",
    "research/sel/prereg-l2e-restlessness-draft.md",
    "research/sel/prereg-struct-edit-ab-v1.md",
    "research/sel/session-2026-11-21-long-iteration.md",
]


def main() -> int:
    KB.mkdir(parents=True, exist_ok=True)
    (KB / "rules").mkdir(exist_ok=True)
    (KB / "self").mkdir(exist_ok=True)
    lines = ["# 她的知识库索引\n"]
    for rel in DOCS:
        src = REPO / rel
        if not src.exists():
            continue
        dst = KB / "rules" / src.name
        shutil.copy2(src, dst)
        lines.append(f"- `rules/{src.name}` ← `{rel}`")
    # 她自己的读数
    arcs = sorted(
        pathlib.Path(r"C:/Users/离中梦蝶/Desktop/千岁档案馆").glob("SiG*/arc/*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:12]
    for p in arcs:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        q = [x for x in (d.get("quantities") or []) if x.get("epoch") is not None]
        if len(q) < 20:
            continue
        a = d.get("authority") or {}
        rows = [
            f"# 档案 {p.name}",
            "",
            f"- 纪元：{len(q)}",
            f"- D 末值：{q[-1].get('D')}",
            f"- 末态：{q[-1].get('restlessness')}",
            f"- 动作：结构 {a.get('n_struct_edits')}、动力学 {a.get('n_dyn_edits')}、"
            f"宿主 {a.get('n_host_requests')}、目标 {a.get('n_goal_edits')}",
        ]
        out = KB / "self" / (p.stem + ".md")
        out.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
        lines.append(f"- `self/{out.name}` ← 她自己的读数")
    (KB / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"已放 {len(list(KB.rglob('*.md')))} 份文档进 {KB}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
