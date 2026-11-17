"""找临界点：**哪个工作点上，扰动既不消失也不爆炸**

用户 2026-11-18：「思考自持和自扰动的并存。」

`divergence.py` 已给出：三个工作点**最终都收缩**（末值 0.021 / 0.017 / 0.000），
只有高维档有一次**瞬态放大**（0.031 → 0.256 → 0.021）。

⇒ 靶子是清楚的：**找一个晚后期 `rel` 停在中间且不衰减的工作点。**

## 判据

- **`rel_late` ∈ [0.05, 0.5]** 且 **`rel_late / rel_peak > 0.7`** ⇒ **持续**（自持与自扰动并存）；
- `rel_late / rel_peak < 0.3` ⇒ **瞬态**（放大了但留不住）；
- `rel_late < 0.02` ⇒ **收缩**（纯自持）。

**这是唯一一个不靠"我们觉得好看"来选工作点的依据。**
"""

from __future__ import annotations

import itertools
import json
import pathlib as _pathlib
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts.hist_families import make_family_hist  # noqa: E402
from scripts.m6_pools import build_pools, run_spont  # noqa: E402

OUT = ROOT / "sweep_results" / "edge_sweep"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
HORIZONS = (256, 512, 1024, 2048)
EPS = 1e-3
GL = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
FR = (8, 12, 16)


@torch.no_grad()
def rel_at(gf: float, gl: float, fr: int, t: int, sd: int = 0) -> float:
    net = build_pools(sd, DEV, 4, 0.0, p_long=0.0)
    toks = make_family_hist(sd % 8, sd * 809 + 41, 1024, 8, DEV)
    v0 = torch.zeros((toks.shape[0], 1024), device=DEV)
    pert = torch.randn_like(v0) * EPS
    kw = {
        "hist_in": toks,
        "t_spont": t,
        "record_len": min(t, 256),
        "net": net,
        "field_radius": fr,
        "g_field": gf,
        "g_local": gl,
        "f_target": 0.08,
    }
    r0 = run_spont(sd, 0.5, 0, 0.7, 0.02, DEV, 4, 0.0, 0.0, -1.0, v0=v0, **kw)[0]
    r1 = run_spont(sd, 0.5, 0, 0.7, 0.02, DEV, 4, 0.0, 0.0, -1.0, v0=v0 + pert, **kw)[0]
    return float((r0 - r1).norm() / (0.5 * (r0.norm() + r1.norm())).clamp(min=1e-9))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for gl, fr in itertools.product(GL, FR):
        vals = [rel_at(0.25, gl, fr, t) for t in HORIZONS]
        peak = max(vals)
        late = vals[-1]
        ratio = late / max(peak, 1e-12)
        if late < 0.02:
            tag = "收缩"
        elif ratio >= 0.7 and 0.05 <= late <= 0.5:
            tag = "**持续（并存）**"
        elif ratio < 0.3:
            tag = "瞬态"
        else:
            tag = "边缘"
        rows.append(
            {
                "g_local": gl,
                "field_radius": fr,
                "rel": vals,
                "peak": peak,
                "late": late,
                "ratio": ratio,
                "tag": tag,
            }
        )
        print(
            f"  gl={gl:4.1f} fr={fr:2d} | "
            + " ".join(f"{v:.4f}" for v in vals)
            + f" | peak {peak:.4f} late {late:.4f} → {tag}",
            flush=True,
        )
    rows.sort(key=lambda r: (-r["late"],))
    best = rows[0]
    lines = ["# 临界点搜索：扰动既不消失也不爆炸", ""]
    lines.append(f"初值差 {EPS}；`rel` = 相对距离；`{HORIZONS}` 步")
    lines.append("")
    lines.append(
        "| g_local | field_radius | "
        + " | ".join(f"t={t}" for t in HORIZONS)
        + " | late/peak | 判 |"
    )
    lines.append("| ---: | ---: |" + " ---: |" * len(HORIZONS) + " ---: | :--- |")
    for r in rows:
        lines.append(
            f"| {r['g_local']:.1f} | {r['field_radius']} | "
            + " | ".join(f"{v:.4f}" for v in r["rel"])
            + f" | {r['ratio']:.2f} | {r['tag']} |"
        )
    lines += [
        "",
        f"**晚后期最高的格子**：`g_local={best['g_local']:.1f}, field_radius={best['field_radius']}`"
        f"，`rel(2048)={best['late']:.4f}` ⇒ {best['tag']}",
        "",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (OUT / "result.json").write_text(
        json.dumps({"horizons": list(HORIZONS), "rows": rows}, ensure_ascii=False, indent=1),
        encoding="utf-8",
        newline="\n",
    )
    print("\n" + "\n".join(lines[-4:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
