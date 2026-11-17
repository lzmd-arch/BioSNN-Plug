"""测她自己的身体：**每个器对哪个读数有影响、方向是什么**

用户 2026-11-18：「我们只有教会她必要且客观的东西，那么她才能决定自己选择如何进化。」

要教她的第一样东西不是答案，是**因果表**：
`∂(读数) / ∂(器)`。它必须是**测出来的**，不是我们猜的——否则就不是客观知识。

做法：固定她的其余参数，一次只动一个器，看她自己的读数怎么变。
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

OUT = ROOT / "sweep_results" / "anatomy"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = (0, 1, 2)
BASE = {"field_radius": 12, "g_field": 0.25, "g_local": 2.0, "p_long": 0.0}
STEPS = {
    "field_radius": (9, 12, 15, 18),
    "g_field": (0.1, 0.25, 0.5, 0.9),
    "g_local": (0.0, 1.0, 2.0, 4.0),
    "p_long": (0.0, 0.1, 0.25, 0.4),
}


@torch.no_grad()
def probe(sd: int, **over: float) -> dict:
    p = {**BASE, **over}
    net = build_pools(sd, DEV, 4, 0.0, p_long=float(p["p_long"]))
    toks = make_family_hist(sd % 8, sd * 809 + 41, 1024, 8, DEV)
    rates, _snaps, _e = run_spont(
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
        t_spont=1024,
        record_len=256,
        net=net,
        field_radius=int(p["field_radius"]),
        g_field=float(p["g_field"]),
        g_local=float(p["g_local"]),
        f_target=0.08,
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
    res: dict = {}
    for organ, values in STEPS.items():
        rows = []
        for v in values:
            for sd in SEEDS:
                r = probe(sd, **{organ: v})
                rows.append({"value": v, "seed": sd, **r})
        # 方向：取两端之差（跨种子中位）
        lo = [x for x in rows if x["value"] == values[0]]
        hi = [x for x in rows if x["value"] == values[-1]]
        med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
        d_d = med([x["D"] for x in hi]) - med([x["D"] for x in lo])
        d_f = med([x["firing"] for x in hi]) - med([x["firing"] for x in lo])
        res[organ] = {
            "values": values,
            "dD": d_d,
            "d_firing": d_f,
            "sign_D": 0 if abs(d_d) < 0.15 else (1 if d_d > 0 else -1),
            "sign_firing": 0 if abs(d_f) < 0.01 else (1 if d_f > 0 else -1),
            "rows": rows,
        }
        print(
            f"  {organ:14s} {values[0]}→{values[-1]}: "
            f"ΔD {d_d:+.2f}  Δ发放 {d_f:+.4f}  ⇒ D 方向 {res[organ]['sign_D']:+d}，"
            f"发放方向 {res[organ]['sign_firing']:+d}",
            flush=True,
        )
    (OUT / "anatomy.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    print("\n写到", OUT / "anatomy.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
