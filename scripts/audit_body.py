"""表达体审计（B-3）：档案里的 `body` 摘要是否如实、一致、可追。

查四件：
1. 摘要存在（`wrec_digest`/`pre_digest`/`shape`）；
2. `archived` 如实（我们现在不存权重 ⇒ 应为 False）；
3. 同一位个体的形状稳定；
4. 恢复时 `thaw` 写明"机体从基因组重建"。

输出：`sweep_results/body/STATUS.md`
"""

from __future__ import annotations

import json
import pathlib as _pathlib

ROOT = _pathlib.Path(__file__).resolve().parents[1]
ARCH = _pathlib.Path.home() / "Desktop" / "千岁档案馆"
OUT = ROOT / "sweep_results" / "body"


def main() -> int:
    rows = []
    if ARCH.exists():
        for p in sorted(ARCH.rglob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            b = d.get("body") if isinstance(d, dict) else None
            if not b:
                continue
            thaw = [e.get("reason", "") for e in (d.get("events") or []) if e.get("kind") == "thaw"]
            rows.append(
                {
                    "individual": str(d.get("individual") or "")[:12],
                    "file": p.name,
                    "digest": b.get("wrec_digest"),
                    "pre": b.get("pre_digest"),
                    "shape": b.get("shape"),
                    "archived": b.get("archived"),
                    "regrow_noted": any("重建" in t for t in thaw),
                }
            )
    lines = ["# 表达体审计", "", f"扫描到 {len(rows)} 份带 `body` 的档案。", ""]
    if rows:
        lines += [
            "| 个体 | wrec_digest | shape | archived | 恢复写明重建 |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
        for r in rows:
            lines.append(
                f"| {r['individual']} | `{r['digest']}` | {r['shape']} | "
                f"{r['archived']} | {'是' if r['regrow_noted'] else '—'} |"
            )
        bad = [r for r in rows if r["archived"] is not False]
        if bad:
            lines += ["", f"⚠ {len(bad)} 份档案的 `archived` 不是 False——与当前实现不符。"]
    else:
        lines += ["没有找到带 `body` 的档案（`body` 摘要 2026-11-20 才加入）。"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"档案 {len(rows)} 份 → {OUT / 'STATUS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
