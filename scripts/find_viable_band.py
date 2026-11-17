"""存不存在"既有结构、又在耗散"的工作点

用户 2026-11-18 定下的目标：**稳态熵生产**。
它翻译成两个可测量：

- **有结构**：`D` 不塌（`D ≥ 1.5`）
- **在耗散**：发放落在基因组工作点附近（`0.8·f_target ≤ 发放 ≤ 1.2·f_target`）

**先确认这个带存不存在，再谈任何机制。** 不存在 ⇒ 照登，别再造机制。

不做完整运行环，只跑一次 `run_spont`——快，而且问题就出在动力学本身。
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

OUT = ROOT / "sweep_results" / "viable_band"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
F_TARGET = 0.08
LO, HI = 0.8 * F_TARGET, 1.2 * F_TARGET
D_MIN = 1.5


@torch.no_grad()
def probe(sd: int, fr: int, gl: float, gf: float, pl: float) -> dict:
    net = build_pools(sd, DEV, 4, 0.0, p_long=pl)
    toks = make_family_hist(sd % 8, sd * 809 + 41, 1024, 8, DEV)
    rates, _s, _e = run_spont(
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
        t_spont=1536,
        record_len=512,
        net=net,
        field_radius=fr,
        g_field=gf,
        g_local=gl,
        f_target=F_TARGET,
    )
    z = rates.cpu()
    pn = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    gg = pn @ pn.T / pn.shape[0]
    ev = torch.linalg.svdvals(gg).clamp(min=0)
    return {
        "D": float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24)),
        "firing": float(z.mean()),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for fr, gl, gf, pl in itertools.product(
        (8, 12, 16, 20, 24), (0.0, 0.25, 0.5, 1.0, 2.0), (0.1, 0.25, 0.5), (0.0,)
    ):
        r = probe(fr, fr, gl, gf, pl)
        ok_d = r["D"] >= D_MIN
        ok_f = LO <= r["firing"] <= HI
        rows.append(
            {
                "field_radius": fr,
                "g_local": gl,
                "g_field": gf,
                "p_long": pl,
                **r,
                "ok_D": ok_d,
                "ok_firing": ok_f,
                "in_band": ok_d and ok_f,
            }
        )
    rows.sort(key=lambda x: (x["in_band"], x["ok_D"] and x["ok_firing"], -x["D"]), reverse=True)
    good = [r for r in rows if r["in_band"]]
    print(f"格点数 {len(rows)}，落在带里的 {len(good)} 个")
    for r in rows[:8]:
        print(
            f"  fr={r['field_radius']:2d} gl={r['g_local']:4.2f} gf={r['g_field']:.2f} "
            f"D={r['D']:5.2f} 发放={r['firing']:.4f}  {'**带内**' if r['in_band'] else ''}"
        )
    (OUT / "result.json").write_text(
        json.dumps(
            {"f_target": F_TARGET, "band": [LO, HI], "D_min": D_MIN, "rows": rows},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"\n判：{'带存在，见上' if good else '**带不存在**——这个引擎上没有“既有结构又在耗散”的工作点'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
