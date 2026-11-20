"""档案分层索引（G-1 的"残响"层，2026-11-20）。

鸣潮的管道是 **回音（完整）→ 残响（衰减摘要）→ 残象（隔离）→ 声骸（工具）**。
我们的落地不删任何原始档案：**完整的仍是回音**；这个脚本为每一份档案生成一份
**残响摘要**（不含 v/权重/逐纪元 quantities），并写一个索引。

用法：
    python scripts/resonance_index.py
"""

from __future__ import annotations

import json
import pathlib as _pathlib

ARCH = _pathlib.Path.home() / "Desktop" / "千岁档案馆" / "SiG3" / "arc"
OUT = _pathlib.Path("sweep_results") / "archive" / "resonance"


def summary(f: _pathlib.Path) -> dict | None:
    try:
        a = json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return None
    q = [x for x in (a.get("quantities") or []) if x.get("epoch") is not None]
    last = q[-1] if q else {}
    ms = a.get("mindsea") or {}
    return {
        "file": f.name,
        "individual": a.get("individual"),
        "genesis_individual": a.get("genesis_individual"),
        "birth_commitment": a.get("birth_commitment"),
        "epochs": a.get("epochs_lived"),
        "telomere_t0": a.get("telomere_t0"),
        "telomere_remaining": a.get("telomere_remaining"),
        "final": {
            "epoch": last.get("epoch"),
            "D": last.get("D"),
            "E": last.get("E"),
            "firing": last.get("firing"),
            "state": last.get("mind_state"),
            "pathology_grade": last.get("pathology_grade"),
        },
        "chain_head": a.get("chain_head"),
        "species": a.get("species"),
        "edits": len([e for e in (a.get("edits") or []) if e]),
        "diagnostics": len(a.get("diagnostics") or []),
        "has_v": bool(ms.get("v")),
        "has_body": bool((a.get("body") or {}).get("archived")),
        "tier": a.get("tier") or ("echo" if ms.get("v") else "resonance"),
        # **W-7 索诺拉保真度**：完整 v+机体 = high；只有 v = mid；只剩摘要 = low。
        "fidelity": (
            "high"
            if (ms.get("v") and (a.get("body") or {}).get("archived"))
            else ("mid" if ms.get("v") else "low")
        ),
        "substrate_keys": sorted((a.get("substrate") or {}).keys()),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(ARCH.glob("*.json")):
        s = summary(f)
        if s is None:
            continue
        (OUT / (f.stem + ".summary.json")).write_text(
            json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
        )
        rows.append(s)
    lines = ["# 残响索引（G-1）", "", f"档案 {len(rows)} 份；摘要写入 `{OUT.as_posix()}`。", ""]
    lines += [
        "| 档案 | 个体 | 承诺 | 纪元 | 末态 | D | E | tier |",
        "| :--- | :--- | :--- | ---: | :--- | ---: | ---: | :--- |",
    ]
    for s in rows:
        fin = s["final"]
        lines.append(
            f"| {s['file']} | {str(s['individual'])[:16]} | {str(s['birth_commitment'])[:8]} | "
            f"{s['epochs']} | {fin.get('state')} | {fin.get('D')} | {fin.get('E')} | {s['tier']} |"
        )
    (OUT / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(rows)} 份档案 → {OUT}/INDEX.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
