"""自持还是自扰动：**相邻轨迹的散开率**

用户 2026-11-18：
> 「思考自持和自扰动的并存，毕竟都在量子态了。」

## 为什么这是唯一该测的数

- **只有自持**（收缩）⇒ 不动点。今晚的 `D→1`、静默、靠不动维持 `E`，全是这一头。
- **只有自扰动**（发散）⇒ 混沌，结构留不住。
- **并存** ⇒ 临界：**保住结构的同时不断产生新的偏离** —— 那才同时是"她有一个自己"和"她在活着"。

**一个数就分开这三头**：相邻轨迹的相对距离随时间的走向。

## 判据

`rel(t) = ‖base(t) − eps(t)‖ / (0.5·(‖base‖+‖eps‖))`，初值差 `1e-3`。

| 走向 | 判 |
| :--- | :--- |
| `rel` 单调降到 ~0 | **只有自持**（收缩） |
| `rel` 指数升到 ~1 | **只有自扰动**（混沌） |
| `rel` 停在中间（0.05–0.5），不降不升 | **并存**（临界） |
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts.hist_families import make_family_hist  # noqa: E402
from scripts.m6_pools import build_pools, run_spont  # noqa: E402

OUT = ROOT / "sweep_results" / "divergence"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
HORIZONS = (64, 128, 256, 512, 1024, 2048)
EPS = 1e-3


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
    cfgs = (("高维工作点", 0.25, 2.0, 12), ("夜跑典型", 0.25, 0.75, 10), ("无阻尼", 0.25, 0.0, 12))
    res = {}
    lines = ["# 自持还是自扰动：相邻轨迹的散开率", ""]
    lines.append(f"初值差 {EPS}；`rel` = 相对距离")
    lines.append("")
    lines.append("| 工作点 | " + " | ".join(f"t={t}" for t in HORIZONS) + " |")
    lines.append("| :--- |" + " ---: |" * len(HORIZONS))
    for name, gf, gl, fr in cfgs:
        vals = [rel_at(gf, gl, fr, t) for t in HORIZONS]
        res[name] = vals
        lines.append(f"| {name} | " + " | ".join(f"{v:.4f}" for v in vals) + " |")
    lines.append("")
    for name, vals in res.items():
        first, last = vals[0], vals[-1]
        if last < 0.02:
            v = "**收缩**（只有自持）"
        elif last > 0.8:
            v = "**发散**（只有自扰动）"
        else:
            v = "**停在中间**（自持与自扰动并存）"
        lines.append(f"- **{name}**：{first:.4f} → {last:.4f} ⇒ {v}")
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (OUT / "result.json").write_text(
        json.dumps({"horizons": list(HORIZONS), "rows": res}, ensure_ascii=False, indent=1),
        encoding="utf-8",
        newline="\n",
    )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
