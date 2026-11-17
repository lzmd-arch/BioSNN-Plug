"""M-3：**维持高维要付钱吗**

`design-entropy-objective.md` 里写过但一直没跑的那一条：

> 同样活动下，`D` 大 ⇒ `E` 掉得快。

用户 2026-11-18 追问：「坍缩的信息熵哪去了。」
三个去处：维持分布、坍缩、读出。**这一条测第一个。**

## 做法

固定活动水平（同族、同种子、同 `g_local`），**只改 `field_radius`** 把 `D` 拉开，
在 `--metab-v2` 的账本下跑，看**每纪元 `E` 的下降**。

## 判据

| 结果 | 含义 |
| :--- | :--- |
| `D` 大的档 `E` 掉得更快，且与 `D` 单调 | **维持高维有代价** ⇒ 熵记在代谢账上 |
| 与 `D` 无关 | `K_DIM` 是空转的旋钮 ⇒ **"熵有代价"在我们系统里不成立** |
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts.hist_families import make_family_hist  # noqa: E402
from scripts.life_run import K_DIM, metabolic_state  # noqa: E402
from scripts.m6_pools import build_pools, run_spont  # noqa: E402

OUT = ROOT / "sweep_results" / "m3_entropy_cost"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
FR = (6, 8, 10, 12, 16, 20)
T = 512


def edim(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    g = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(g).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


@torch.no_grad()
def one(fr: int, sd: int) -> dict:
    net = build_pools(sd, DEV, 4, 0.0, p_long=0.0)
    toks = make_family_hist(sd % 8, 700 + sd, 1024, 8, DEV)
    rates, snaps, _e = run_spont(
        sd,
        0.5,
        0,
        0.7,
        0.02,
        DEV,
        4,
        0.0,
        0.0,
        -1.0,
        hist_in=toks,
        t_spont=T,
        record_len=T,
        net=net,
        field_radius=fr,
        g_field=0.25,
        g_local=2.0,
        f_target=0.08,
    )
    z = rates.cpu()
    d_now = edim(z)
    e_dev = metabolic_state(snaps.cpu(), f_target=0.08, k_dev=0.06)
    # `--metab-v2` 的另外两项
    e_after = max(0.0, e_dev - K_DIM * d_now)
    return {
        "fr": fr,
        "seed": sd,
        "D": d_now,
        "firing": float(z.mean()),
        "E_before_dim": e_dev,
        "E_after_dim": e_after,
        "dim_cost": e_dev - e_after,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [one(fr, sd) for fr in FR for sd in (0, 1, 2)]
    agg = []
    for fr in FR:
        rs = [r for r in rows if r["fr"] == fr]
        agg.append(
            {
                "fr": fr,
                "D": sorted(r["D"] for r in rs)[1],
                "firing": sorted(r["firing"] for r in rs)[1],
                "e_dev": sorted(r["E_before_dim"] for r in rs)[1],
                "dim_cost": sorted(r["dim_cost"] for r in rs)[1],
            }
        )
    lines = ["# M-3：维持高维要付钱吗", ""]
    lines.append(f"固定活动与 `g_local=2.0`，只扫 `field_radius`；`K_DIM = {K_DIM}`")
    lines.append("")
    lines.append("| field_radius | D | 发放 | 偏离工作点的 E | **维度维持成本** |")
    lines.append("| ---: | ---: | ---: | ---: | ---: |")
    for a in agg:
        lines.append(
            f"| {a['fr']} | {a['D']:.2f} | {a['firing']:.4f} | {a['e_dev']:.4f} | "
            f"**{a['dim_cost']:.5f}** |"
        )
    ds = [a["D"] for a in agg]
    cs = [a["dim_cost"] for a in agg]
    mono = all(cs[i] <= cs[i + 1] + 1e-12 for i in range(len(cs) - 1))
    lines.append("")
    lines.append(
        f"- `D` 从 {min(ds):.2f} 到 {max(ds):.2f}，跨度 {max(ds) / max(min(ds), 1e-9):.2f}×"
    )
    lines.append(f"- 维度成本从 {min(cs):.5f} 到 {max(cs):.5f}，**单调 = {mono}**")
    lines.append("")
    scale = max(cs) - min(cs)
    dev_scale = max(a["e_dev"] for a in agg) - min(a["e_dev"] for a in agg)
    if scale > 0.05 * max(dev_scale, 1e-9) and mono:
        verdict = "**维持高维有代价**，且与 `D` 单调 ⇒ 熵记在代谢账上。"
    else:
        verdict = (
            f"**维度成本相对太小**（{scale:.5f} vs 偏离项 {dev_scale:.5f}）"
            " ⇒ `K_DIM` 目前是空转的旋钮。"
        )
    lines += [f"**判**：{verdict}", ""]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (OUT / "result.json").write_text(
        json.dumps(agg, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
