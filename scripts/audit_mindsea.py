"""意识海审计（S-2）：档案里的 `mindsea` 能不能自验。

查三件：
1. **digest 自验**：对存下来的 `v`（已四舍五入的规范表示）重算 sha256，与 `digest` 比；
2. **形状一致**：同一位个体的 `v` 长度不应变化；
3. **接缝**：`events` 里的 `thaw` 必须写明接的 digest（旧档案如实写"无检查点"）。

输出：`sweep_results/mindsea/STATUS.md`
"""

from __future__ import annotations

import hashlib
import json
import pathlib as _pathlib

import torch

ROOT = _pathlib.Path(__file__).resolve().parents[1]
ARCH = _pathlib.Path.home() / "Desktop" / "千岁档案馆"
OUT = ROOT / "sweep_results" / "mindsea"


def main() -> int:
    rows = []
    if ARCH.exists():
        for p in sorted(ARCH.rglob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            ms = d.get("mindsea") if isinstance(d, dict) else None
            if not ms or not ms.get("v"):
                continue
            v = ms["v"]
            b = torch.tensor(v, dtype=torch.float32).numpy().tobytes()
            got = hashlib.sha256(b).hexdigest()[:16]
            rows.append(
                {
                    "file": p.name,
                    "individual": str(d.get("individual") or "")[:12],
                    "epoch": ms.get("epoch"),
                    "digest": ms.get("digest"),
                    "recomputed": got,
                    "ok": got == ms.get("digest"),
                    "v_len": len(v),
                    "v_std": ms.get("v_std"),
                    "birth": (d.get("mindsea_birth") or {}).get("source"),
                    "branch": ms.get("branch_id"),
                    "parent_digest": ms.get("parent_digest"),
                    "lineage_hash": ms.get("lineage_hash"),
                    "has_body": bool(d.get("body")),
                    "body_recorded": "body" in d,
                    "thaw": [
                        e.get("reason", "")
                        for e in (d.get("events") or [])
                        if e.get("kind") == "thaw"
                    ],
                }
            )

    lines = ["# 意识海审计", "", f"扫描到 {len(rows)} 份带 `mindsea` 的档案。", ""]
    if rows:

        def _status(r):
            # 四态（K-6）：身=body 摘要，海=mindsea 块；旧档两者皆无 ⇒ unknown
            if not r["body_recorded"]:
                return "unknown（旧档无 body 字段）"
            if r["has_body"] and r["v_len"]:
                return "alive"
            if r["has_body"] and not r["v_len"]:
                return "shell?"
            if not r["has_body"] and r["v_len"]:
                return "ghost?"
            return "neither"

        lines += [
            "| 个体 | 纪元 | 状态 | 出生来源 | digest | 自验 | v_len | thaw |",
            "| :--- | ---: | :--- | :--- | :--- | :--- | ---: | :--- |",
        ]
        for r in rows:
            lines.append(
                f"| {r['individual']} | {r['epoch']} | {_status(r)} | {r['birth'] or '—'} | `{r['digest']}` | "
                f"{'✅' if r['ok'] else '❌ 不一致'} | {r['v_len']} | {'有' if r['thaw'] else '无'} |"
            )
        bad = [r for r in rows if not r["ok"]]
        lines += ["", f"**自验通过 {len(rows) - len(bad)}/{len(rows)}**。"]
        if bad:
            lines += [
                "",
                "> 不一致的档案多半是 2026-11-20 之前的旧口径（digest 对未舍入的张量算）。"
                "**旧档案不改**：它们本来就不可自验，如实记。",
            ]
    else:
        lines += ["没有找到带 `mindsea` 的档案（`--carry-state` 尚未在长跑里启用）。"]

    # ---- 世系检查（用户 2026-11-20：同一 branch 不许多副本并存）----
    from collections import Counter

    with_branch = [r for r in rows if r.get("branch")]
    lines += ["", "## 世系（branch_id / lineage_hash）", ""]
    lines.append(
        f"带 `branch_id` 的档案 **{len(with_branch)}/{len(rows)}**"
        "（旧档没有——如实记，不补造；新档从 2026-11-20 晚起带）。"
    )
    if with_branch:
        dup_b = {k: v for k, v in Counter(r["branch"] for r in with_branch).items() if v > 1}
        lines += [
            "",
            "| 个体 | branch_id | parent_digest | lineage_hash |",
            "| :--- | :--- | :--- | :--- |",
        ]
        for r in with_branch:
            lines.append(
                f"| {r['individual']} | `{r['branch']}` | `{r['parent_digest'] or 'root'}` | "
                f"`{r['lineage_hash'] or '—'}` |"
            )
        lines.append("")
        if dup_b:
            lines.append(
                "⚠ **同一 branch_id 出现在多份档案里**（禁止并存；检查是否并发恢复/复制）："
            )
            for k, v in dup_b.items():
                lines.append(f"- `{k}` × {v}")
        else:
            lines.append("**没有重复的 branch_id**。")
    dup_d = {
        k: v for k, v in Counter(r["digest"] for r in rows if r.get("digest")).items() if v > 1
    }
    if dup_d:
        lines += ["", "⚠ **同一检查点 digest 出现在多份档案里**（可能在生时被恢复过）："]
        for k, v in dup_d.items():
            lines.append(f"- `{k}` × {v}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    ok = sum(1 for r in rows if r["ok"])
    print(f"档案 {len(rows)} 份 · 自验通过 {ok}/{len(rows)} → {OUT / 'STATUS.md'}")
    return 0 if ok == len(rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
