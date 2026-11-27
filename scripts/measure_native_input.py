"""原生输入 vs 合成 8 符号：**同一个身体、同一个仪器，只换世界的宽度**。

用户 2026-11-19 纠正：「32 符号也不宽，输入结构要是**原生且高维**。」

- **原生**：真文本（`D:/AxoData/.../skypile_tok/corpus.u16`，uint16，V=32000）；
- **高维**：上下文里每个位置都可能不同，而不是 8 个符号里抽一个。

量：`D`（参与率）、纯度、冯诺依曼熵、发放。
"""

from __future__ import annotations

import json
import math
import pathlib as _pathlib

import numpy as np
import torch

ROOT = _pathlib.Path(__file__).resolve().parents[1]
CKPT = ROOT / "sweep_results" / "lm_1b" / "run05b_ckpt.pt"
CORPUS = _pathlib.Path("D:/AxoData/sel/lm/corpus/skypile_tok/corpus.u16")
T, REC, B = 1024, 512, 8
ALPHA = math.exp(-1.0 / 20.0)
THETA = 0.62
N_REF = 2
SAMPLE_CAP = 2048


def stats(z: torch.Tensor) -> dict:
    if z.shape[0] > SAMPLE_CAP:
        z = z[:: (z.shape[0] + SAMPLE_CAP - 1) // SAMPLE_CAP]
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    lam = ev / ev.sum().clamp(min=1e-24)
    return {
        "D": float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24)),
        "purity": float((lam**2).sum()),
        "vN_entropy": float(-(lam * lam.clamp(min=1e-24).log()).sum()),
    }


def run(emb, proj, toks, dev, g_field: float = 0.0, f_target: float = 0.08):
    Bn, Tn = toks.shape
    N = proj.shape[1]
    v = torch.zeros(Bn, N, device=dev)
    z = torch.zeros_like(v)
    ref = torch.zeros_like(v)
    snaps = []
    f_run = f_target
    for t in range(Tn):
        cur = emb[toks[:, t]] @ proj
        if g_field:
            cur = cur - g_field * (f_run / f_target) * float(z.mean())
        nv = ALPHA * v + cur - z * THETA
        fresh = ((nv - THETA) / THETA > 0).to(torch.float32)
        nz = torch.where(ref > 0, torch.zeros_like(fresh), fresh)
        ref = (ref + N_REF * nz - 1.0).clamp(min=0.0, max=float(N_REF))
        v, z = nv, nz
        f_run = 0.9 * f_run + 0.1 * float(z.mean())
        if t >= Tn - REC:
            snaps.append(z)
    Z = torch.stack(snaps, dim=2)
    out = stats(Z.permute(0, 2, 1).reshape(-1, Z.shape[1]).float())
    out["firing"] = float(Z.mean())
    return out


def main() -> int:
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    t = blob["tensors"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    emb, proj = t["emb"].to(dev), t["proj"].to(dev)
    data = np.memmap(CORPUS, dtype=np.uint16, mode="r")
    n = len(data)
    print(f"原生语料 {n:,} tokens")
    windows = []
    g = np.random.default_rng(20261119)
    for _k in range(B):
        off = int(g.integers(0, n - T - 1))
        windows.append(torch.from_numpy(np.asarray(data[off : off + T], dtype=np.int64)))
    toks = torch.stack(windows).to(dev)  # (B, T)
    rows = []
    for gf in (0.0, 0.113, 0.5, 1.0, 2.0):
        r = run(emb, proj, toks, dev, g_field=gf)
        rows.append({"g_field": gf, **r})
        print(
            f"g_field={gf:<5g} D {r['D']:>7.2f}  纯度 {r['purity']:.3f}  熵 {r['vN_entropy']:.2f}  发放 {r['firing']:.4f}",
            flush=True,
        )
    out = ROOT / "sweep_results" / "native_input" / "result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8", newline=chr(10)
    )
    print("写到", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
