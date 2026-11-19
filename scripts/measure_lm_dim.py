"""把她的读数接到 **0.5B SNN 模型**上：同一个维数仪器，换一个身体。

用户 2026-11-19：「把目前已经有的成果接到之前的 0.5B SNN 模型，看看有没有差别。」

## 接的是什么

`sweep_results/lm_1b/run05b_ckpt.pt`（0.5B 参数、N=7 812、**`recurrence="none"`**——
S0 那一臂是纯前馈 LIF）。它的**结果**目录是未判读的，所以这里**不引用任何旧结论**；
只把权重当一具身体，量它在**同一套输入协议**下的状态维数。

## 量什么

- `D`：参与率（与 `life_run.expand_dim` 同一个公式）；
- 秩相干：纯度 / 冯诺依曼熵 / 神经元基相干；
- 发放率。

输入用**她的 8 个族**（`make_family_hist`，同一族结构），外加**均匀随机 token** 作对照——
前馈网络对输入分布敏感，两档一起看。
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

CKPT = ROOT / "sweep_results" / "lm_1b" / "run05b_ckpt.pt"
SAMPLE_CAP = 2048  # law=instrument 维数估计的抽样上限
T = 1024  # law=instrument 输入步数（与她的输入期一致）
REC = 512  # law=instrument 记录窗口
B = 8  # law=instrument 历史条数（与她一致）
ALPHA = math.exp(-1.0 / 20.0)  # law=rate 膜时间常数（模型默认 τ=20）
THETA = 0.62  # law=rate 阈值（模型默认）
N_REF = 2  # law=instrument 不应期（模型默认）


def dim(z: torch.Tensor) -> dict[str, float]:
    if z.shape[0] > SAMPLE_CAP:
        z = z[:: (z.shape[0] + SAMPLE_CAP - 1) // SAMPLE_CAP]
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)  # law=instrument 数值守卫
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    lam = ev / ev.sum().clamp(min=1e-24)
    D = float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))  # law=instrument 数值守卫
    ent = float(-(lam * lam.clamp(min=1e-24).log()).sum())  # law=instrument 数值守卫
    return {"D": D, "purity": float((lam**2).sum()), "vN_entropy": ent}


def run(emb: torch.Tensor, proj: torch.Tensor, toks: torch.Tensor, dev: str) -> dict:
    Bn, Tn = toks.shape
    N = proj.shape[1]
    v = torch.zeros(Bn, N, device=dev)
    z = torch.zeros_like(v)
    ref = torch.zeros_like(v)
    snaps = []
    for t in range(Tn):
        cur = emb[toks[:, t]] @ proj  # (B, N)
        nv = ALPHA * v + cur - z * THETA
        fresh = ((nv - THETA) / THETA > 0).to(torch.float32)
        nz = torch.where(ref > 0, torch.zeros_like(fresh), fresh)
        ref = (ref + N_REF * nz - 1.0).clamp(min=0.0, max=float(N_REF))
        v, z = nv, nz
        if t >= Tn - REC:
            snaps.append(z)
    Z = torch.stack(snaps, dim=2)  # (B, N, REC)
    samples = Z.permute(0, 2, 1).reshape(-1, N).float()  # (B*REC, N)
    out = dim(samples)
    out["firing"] = float(Z.mean())
    return out


def main() -> int:
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    t = blob["tensors"]
    cfg = blob.get("config") or {}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    emb = t["emb"].to(dev)
    proj = t["proj"].to(dev)
    print(f"模型：V={emb.shape[0]}  N={proj.shape[1]}  步数={blob.get('step')}  recurrence=none")
    print(f"输入：T={T} 记录窗={REC} B={B}  抽样上限={SAMPLE_CAP}")
    rows = []
    for fam in range(8):
        toks = make_family_hist(fam, 1000 + fam, T, B, dev)
        r = run(emb, proj, toks, dev)
        rows.append(("族 " + str(fam), r))
        print(
            f"  族 {fam}: D {r['D']:.2f}  发放 {r['firing']:.4f}  熵 {r['vN_entropy']:.2f}",
            flush=True,
        )
    g = torch.Generator(device="cpu").manual_seed(0)
    toks = torch.randint(0, emb.shape[0], (B, T), generator=g).to(dev)
    r = run(emb, proj, toks, dev)
    rows.append(("均匀随机", r))
    print(f"  随机: D {r['D']:.2f}  发放 {r['firing']:.4f}  熵 {r['vN_entropy']:.2f}")
    fam_d = [x[1]["D"] for x in rows[:-1]]
    print(
        f"\n族输入 D 中位 {sorted(fam_d)[len(fam_d) // 2]:.2f}；随机输入 D {rows[-1][1]['D']:.2f}"
    )
    out = ROOT / "sweep_results" / "lm_dim" / "result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"config": cfg, "rows": [{"input": k, **v} for k, v in rows]},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
        newline="\n",
    )
    print("写到", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
