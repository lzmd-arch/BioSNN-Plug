"""沉淀 v1：**先验有没有用**（S-2）

判据写在 `research/sel/prereg-sediment-v1.md`，**跑之前**。
本脚本只负责跑两臂、收数、落盘，不自己发明判据。

两臂的基因组完全相同（同一亲代、同一 `--net-seed` ⇒ 突变逐位相同），
唯一差别是 `--sediment-read`：读不读祖先写下的那几条拉黑记录。
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import subprocess
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
LIFE = ROOT / "scripts" / "life_run.py"
OUT = ROOT / "sweep_results" / "sediment_v1"
COMMON = [
    "--self-edit",
    "1",
    "--selfmodel",
    "1",
    "--gain-form",
    "tanh",
    "--edit-verify-epochs",
    "8",
    "--homeostat",
    "1.0",
    "--sediment-write",
    "1",
    "--tag",
    "sediment-v1",
]


def one(parent: _pathlib.Path, seed: int, read: int, epochs: int) -> dict | None:
    arm = "A" if read else "B"
    work = OUT / f"{arm}_s{seed}"
    work.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-u",
        str(LIFE),
        "--epochs",
        str(epochs),
        "--net-seed",
        str(seed),
        "--inherit",
        str(parent),
        "--parent",
        str(parent),
        "--sediment-read",
        str(read),
        "--out",
        str(work),
        *COMMON,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    rp = work / "result.json"
    if not rp.exists():
        print(f"  {arm} seed {seed} **失败** {p.stderr[-200:]}", flush=True)
        return None
    d = json.loads(rp.read_text(encoding="utf-8"))
    return {
        "seed": seed,
        "arm": arm,
        "reverts": int(d.get("n_reverts") or 0),
        "edits": len(d.get("edits") or []),
        "skill": d.get("skill_med"),
        "D": d.get("final_D"),
        "firing": d.get("final_firing"),
        "inherited": len(d.get("blacklist_inherited") or []),
        "blacklist": len(d.get("edit_blacklist") or []),
        "sig_len": len(d.get("sig") or ""),
        "fails": int(d.get("sediment_write_failures") or 0),
    }


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", required=True, help="带黑名单的亲代档案（json，含 sig）")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", default="119,2072,1423")
    a = ap.parse_args()
    parent = _pathlib.Path(a.parent)
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    OUT.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    print(
        f"{'臂':>2} {'种子':>6} {'回退':>4} {'改写':>4} {'skill':>7} {'末态D':>6} 继承/拉黑 段长",
        flush=True,
    )
    for sd in seeds:
        for read in (0, 1):
            r = one(parent, sd, read, a.epochs)
            if r is None:
                continue
            rows.append(r)
            print(
                f"{r['arm']:>2} {sd:>6} {r['reverts']:>4} {r['edits']:>4} "
                f"{float(r['skill'] or 0):>7.3f} {float(r['D'] or 0):>6.2f} "
                f"{r['inherited']}/{r['blacklist']} {r['sig_len']}",
                flush=True,
            )

    def mean(arm: str, key: str) -> float:
        vals = [float(r[key] or 0) for r in rows if r["arm"] == arm]
        return sum(vals) / len(vals) if vals else 0.0

    out = {"parent": str(parent), "epochs": a.epochs, "rows": rows}
    (OUT / "result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )

    ra, rb = mean("A", "reverts"), mean("B", "reverts")
    sa, sb = mean("A", "skill"), mean("B", "skill")
    ea, eb = mean("A", "edits"), mean("B", "edits")
    s2 = ra < rb and sa > sb
    trivial = ea < 0.5 * eb if eb > 0 else True

    lines = [
        "# 沉淀 v1：先验有没有用",
        "",
        f"亲代 `{parent.name}`；每臂 {a.epochs} 纪元；种子 {seeds}。",
        "判据见 `research/sel/prereg-sediment-v1.md`（写于跑之前）。",
        "",
        "| 臂 | 种子 | 回退 | 改写 | skill | 末态 D | 继承/拉黑 | 段长 | 写失败 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['arm']} | {r['seed']} | {r['reverts']} | {r['edits']} | "
            f"{float(r['skill'] or 0):.3f} | {float(r['D'] or 0):.2f} | "
            f"{r['inherited']}/{r['blacklist']} | {r['sig_len']} | {r['fails']} |"
        )
    lines += [
        "",
        "## 判读",
        "",
        f"- **S-1（继承）**：臂 A 出生解出先验 "
        f"{sorted({r['inherited'] for r in rows if r['arm'] == 'A'})} 条 ⇒ "
        f"{'过' if any(r['inherited'] for r in rows if r['arm'] == 'A') else '**不过**'}",
        f"- **S-2**：回退 A={ra:.2f} vs B={rb:.2f}；skill A={sa:.3f} vs B={sb:.3f} ⇒ "
        f"{'过' if s2 and not trivial else '不过' if not s2 else '**不可判读**'}",
        f"- **R-1（防平凡解）**：改写 A={ea:.1f} vs B={eb:.1f} ⇒ "
        f"{'**触发：不做事的人不犯错**' if trivial else '未触发'}",
        "",
        "> 探针：每臂每种子一次，60 纪元只覆盖分岔之前。方向性判据，不是效应量判据。",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines[-8:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
