"""把她和 0.5B 组装起来：**她的场驱动他的身体**。

用户 2026-11-19：「把她和 0.5B 直接组装起来。」

## 接口

- **身体**：`run05b` 的 7 812 个前馈 LIF 神经元（`emb[token] @ proj` 是它的输入电流）；
- **她的部分**：基因组给的**全局场** `g_field`（器 1）与 `f_target`，以及她自己的个体读数（D、发放）。

她的场在引擎里的形状（`m6_pools` 同式）：

```
cur = 输入电流 − g_field · (f_run / f_target) · φ_g
v   = α·v + cur − z·θ
```

⇒ 组装的第一个问题：**她的场会把 0.5B 的高维身体压掉多少，同时把发放调到哪。**

## 本脚本只扫 g_field，不接局部场

7 812 个神经元在前馈模型里没有空间布局，`g_local` 需要邻域。
**先只接全局场**——这是她身上"钝"的那个；若它已经能把发放调进带而不毁掉维数，
再给这具身体造一个布局接局部场。
"""

from __future__ import annotations

import json
import math
import pathlib as _pathlib
import sys

import torch

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.hist_families import make_family_hist  # noqa: E402
from scripts.silicon_genome import engine_params  # noqa: E402

CKPT = ROOT / "sweep_results" / "lm_1b" / "run05b_ckpt.pt"
GENOME = (
    _pathlib.Path.home()
    / "Desktop"
    / "千岁档案馆"
    / "SiG3"
    / "birth"
    / "23c9f2a1cec4a7aa-00de7dec.json"
)
T, REC, B = 1024, 512, 8  # law=instrument 与她的输入期/记录窗一致
ALPHA = math.exp(-1.0 / 20.0)  # law=rate 膜时间常数（LM 默认 τ=20）
THETA = 0.62  # law=rate 阈值（LM 默认）
N_REF = 2  # law=instrument 不应期（LM 默认）
SAMPLE_CAP = 2048  # law=instrument 维数抽样上限
G_FIELDS = (0.0, 0.02, 0.05, 0.113, 0.2)  # law=rate 全局场强度档


def dim(z: torch.Tensor) -> float:
    if z.shape[0] > SAMPLE_CAP:
        z = z[:: (z.shape[0] + SAMPLE_CAP - 1) // SAMPLE_CAP]
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)  # law=instrument 数值守卫
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))  # law=instrument 数值守卫


def run(emb, proj, toks, g_field: float, f_target: float, dev: str) -> dict:
    Bn, Tn = toks.shape
    N = proj.shape[1]
    v = torch.zeros(Bn, N, device=dev)
    z = torch.zeros_like(v)
    ref = torch.zeros_like(v)
    f_run = f_target
    snaps = []
    for t in range(Tn):
        cur = emb[toks[:, t]] @ proj
        phi_g = float(z.mean())
        cur = cur - g_field * (f_run / f_target) * phi_g
        nv = ALPHA * v + cur - z * THETA
        fresh = ((nv - THETA) / THETA > 0).to(torch.float32)
        nz = torch.where(ref > 0, torch.zeros_like(fresh), fresh)
        ref = (ref + N_REF * nz - 1.0).clamp(min=0.0, max=float(N_REF))
        v, z = nv, nz
        f_run = 0.9 * f_run + 0.1 * float(z.mean())
        if t >= Tn - REC:
            snaps.append(z)
    Z = torch.stack(snaps, dim=2)
    samples = Z.permute(0, 2, 1).reshape(-1, N).float()
    return {"D": dim(samples), "firing": float(Z.mean())}


def main() -> int:
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    t = blob["tensors"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    emb, proj = t["emb"].to(dev), t["proj"].to(dev)
    gen = json.loads(GENOME.read_text(encoding="utf-8"))
    sp = engine_params(gen["sig"])
    f_target = float(gen["constants"].get("f_target", 0.08))
    print(f"身体 N={proj.shape[1]}  她的 f_target={f_target}  出生 g_field={sp['g_field']:.3f}")
    rows = []
    for name, toks in (
        ("族0(稀疏)", make_family_hist(0, 1000, T, B, dev)),
        ("族4(饱和)", make_family_hist(4, 1004, T, B, dev)),
        (
            "随机",
            torch.randint(0, emb.shape[0], (B, T), generator=torch.Generator().manual_seed(0)).to(
                dev
            ),
        ),
    ):
        for gf in G_FIELDS:
            r = run(emb, proj, toks, gf, f_target, dev)
            rows.append({"input": name, "g_field": gf, **r})
            print(
                f"  {name:<8} g_field={gf:<5g}  D {r['D']:>7.2f}  发放 {r['firing']:.4f}",
                flush=True,
            )
    out = ROOT / "sweep_results" / "assembled" / "result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    # 找一个"发放落进带且 D 最大"的档
    band = [r for r in rows if 0.064 <= r["firing"] <= 0.096]
    best = max(band, key=lambda r: r["D"]) if band else None
    print()
    print(
        "带内且 D 最大：",
        None
        if best is None
        else f"{best['input']} g_field={best['g_field']} D={best['D']:.2f} 发放={best['firing']:.4f}",
    )
    print("写到", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
