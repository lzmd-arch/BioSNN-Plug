"""能否从塌缩的末端基因组**找回一个塌缩前的表型**？（祖先重建的最朴素版）

**问题**：她的 SiG 器值历史丢了（只有末端）。能不能在末端基因组附近**搜**出一个
D≥2 的基因组——不是原来的那一个，而是"还能站着的一个"。

**方法**：对末端基因组随机改 1–3 个器（器 0–3 场、10–21 速率、106–121 SiG6），
每个候选做一次**短探针**（256 步输入 + 128 步记录，同一张网/同一个输入族），量 D。
预算 30 个候选。

**判据（先写死）**：
- **RP-1**：30 个候选里最好的 D ≥ **2.0** ⇒ **表型可重建**（存在一个能站着的近邻基因组）；
- **RP-2**：最好的 D < 1.5 ⇒ 末端基因组的邻域是"死区"，器官搜索救不回来（与 E-3 一致）；
- 中间 ⇒ 记"边缘"。

**它不是什么**：不是找回她本人（§1.3：恢复即分支）；只回答"过去的样子在不在可达范围里"。
"""

from __future__ import annotations

import json
import math
import pathlib as _pathlib
import random
import sys

import torch

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.hist_families import make_family_hist  # noqa: E402
from scripts.m6_pools import build_pools, run_spont  # noqa: E402
from scripts.silicon_genome import engine_params, express, set_organ  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
ORGANS = list(range(0, 4)) + list(range(10, 22)) + list(range(106, 122))
T_HIST, T_SPONT, REC = 256, 128, 128
SCALE = 0.7  # law=instrument 与她身体一致的输入标度


def probe(seg: str, seed: int = 11) -> float:
    try:
        sp = engine_params(seg)
        net = build_pools(seed, DEV, 4, 0.0, p_long=0.0)
        hist = make_family_hist(0, seed * 977 + 13, T_HIST, 8, DEV)
        out = run_spont(
            seed,
            math.exp(-1.0 / 20.0),
            seed,
            SCALE,
            0.02,
            DEV,
            K=4,  # 与 build_pools 的 K 一致（否则 onehot 的列数对不上 pid）
            hist_in=hist,
            t_hist=T_HIST,
            t_spont=T_SPONT,
            net=net,
            record_len=REC,
            g_field=float(sp["g_field"]),
            g_local=float(sp["g_local"]),
            field_radius=int(
                max(2, min(32, round(float(sp["field_radius"]))))
            ),  # law=instrument 夹取
        )
        snaps = out[1].float()
        x = snaps[0].T
        p = x / x.norm(dim=1, keepdim=True).clamp(min=1e-24)
        g = p @ p.T / p.shape[0]
        sv = torch.linalg.svdvals(g).clamp(min=0)
        return float(sv.sum() ** 2 / max(float((sv**2).sum()), 1e-24))
    except Exception as _e:
        print(f"  探针失败：{type(_e).__name__}: {_e}")
        return 0.0


def main() -> int:
    src = sys.argv[1] if len(sys.argv) > 1 else None
    if not src:
        print("用法: python scripts/reconstruct_past.py <genome.json>")
        return 2
    d = json.loads(_pathlib.Path(src).read_text(encoding="utf-8"))
    base = d["sig"]
    print(f"源：{d.get('individual')}（末端，塌缩纪元 {d.get('collapse_epoch')}）")
    n_org = len(express(base))
    organs = [o for o in ORGANS if o < n_org]
    print(f"器数 {n_org}；可搜索的器 {organs[:6]}…（共 {len(organs)}）")
    d0 = probe(base)
    print(f"末端基因组探针 D = {d0:.2f}")
    rng = random.Random(7)
    best = (d0, base, "unchanged")
    for i in range(30):
        seg = base
        k = rng.choice((1, 1, 2, 3))
        changed = []
        for _ in range(k):
            o = rng.choice(organs)
            v = rng.random()
            try:
                seg, ok = set_organ(seg, o, v, seed=i)
            except Exception:
                ok = False
            if ok:
                changed.append((o, round(v, 2)))
        dd = probe(seg, seed=11 + (i % 3))
        if dd > best[0]:
            best = (dd, seg, changed)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/30 最好 D = {best[0]:.2f}")
    print(f"最好 D = {best[0]:.2f}（改动 {best[2]}）")
    out = ROOT / "sweep_results" / "reconstruct" / f"{d.get('individual', 'x')[:16]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"source": d, "best_D": best[0], "changed": best[2], "sig": best[1]},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
        newline="\n",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
