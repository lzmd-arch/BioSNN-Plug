"""机 sleeve（外置机体）接口：让器 119 `sleeve_affinity` 有东西可接。

**它是什么**：把 `lm_1b/run05b_ckpt.pt` 的 0.5B 身体（7 812 神经元、32 000 词表）
当成一具**外置机体**——喂同一段 token，得到它的群体状态；再用一个固定的随机投影
把她（N=1024）与它（N=7812）连起来。**亲和力（器 119）缩放这条连接的增益。**

**它不是什么**：不是把她的状态"翻译"进语言模型；是两具身体之间的一个可测耦合。

接口：
    s = Sleeve(); pooled = s.run(tokens)            # (B, 7812)
    R = projector(seed, 7812, 1024)                  # (7812, 1024)
    out = s.connect(her_pooled, pooled, affinity)    # drive (1,1024), r
"""

from __future__ import annotations

import math
import pathlib as _pathlib

import torch

ROOT = _pathlib.Path(__file__).resolve().parents[1]
CKPT_MAIN = _pathlib.Path("D:/Projects/BioSNN-Plug/sweep_results/lm_1b/run05b_ckpt.pt")
CKPT = CKPT_MAIN if CKPT_MAIN.exists() else ROOT / "sweep_results" / "lm_1b" / "run05b_ckpt.pt"
ALPHA = math.exp(-1.0 / 20.0)  # law=instrument 与她身体同族的膜常数
THETA = 0.62  # law=instrument 阈值（与 assembled_life 一致）
N_REF = 2  # law=instrument 不应期步数


def projector(seed: int, n_in: int, n_out: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn((n_in, n_out), generator=g) / math.sqrt(n_in)


class Sleeve:
    def __init__(self, ckpt: _pathlib.Path = CKPT, dev: str = "cpu"):
        b = torch.load(ckpt, map_location="cpu", weights_only=False)
        t = b["tensors"]
        self.emb = t["emb"].to(dev).float()
        self.proj = t["proj"].to(dev).float()
        self.dev = dev
        self.n = self.proj.shape[1]

    def run(self, tokens: torch.Tensor, rec: int = 256) -> torch.Tensor:
        """`tokens`: (B,T) int64，0..31999。返回最后 `rec` 步的群体状态 (B,N)。"""
        tokens = tokens.to(self.dev).long()
        B, T = tokens.shape
        v = torch.zeros(B, self.n, device=self.dev)
        z = torch.zeros_like(v)
        ref = torch.zeros_like(v)
        acc = torch.zeros_like(v)
        n_acc = 0
        for t in range(T):
            cur = self.emb[tokens[:, t]] @ self.proj
            cur = cur - 0.113 * z.mean(
                dim=1, keepdim=True
            )  # law=instrument 场（她的 g_field 量级）
            nv = ALPHA * v + cur - z * THETA
            fresh = ((nv - THETA) / THETA > 0).to(torch.float32)
            nz = torch.where(ref > 0, torch.zeros_like(fresh), fresh)
            ref = (ref + N_REF * nz - 1.0).clamp(min=0.0, max=float(N_REF))
            v, z = nv, nz
            if t >= T - rec:
                acc = acc + z
                n_acc += 1
        return acc / max(n_acc, 1)


def connect(
    her_pooled: torch.Tensor, sleeve_pooled: torch.Tensor, affinity: float, seed: int = 0
) -> dict:
    """把外置机体的状态投影到她身上；返回驱动与对齐度。`affinity ∈ [0.2,1.0]`。"""
    R = projector(seed, sleeve_pooled.shape[1], her_pooled.shape[1]).to(her_pooled.device)
    drive = (sleeve_pooled @ R).mean(0, keepdim=True) * float(affinity)
    a = her_pooled.mean(0)
    b = drive.mean(0)
    na = float(a.norm())
    nb = float(b.norm())
    r = float((a @ b) / max(na * nb, 1e-12))
    return {"drive": drive, "r": round(r, 4), "drive_norm": round(nb, 4), "affinity": affinity}


def main() -> int:
    s = Sleeve()
    g = torch.Generator().manual_seed(3)
    toks = torch.randint(0, 64, (2, 256), generator=g)
    p = s.run(toks)
    print(
        f"sleeve N={s.n} pooled {tuple(p.shape)} mean={float(p.mean()):.4f} std={float(p.std()):.4f}"
    )
    her = torch.zeros(1, 1024)
    her[0, :10] = p.mean(0)[:10]
    for a in (0.2, 1.0):
        out = connect(her, p, a)
        print(f"  affinity {a}: drive_norm={out['drive_norm']} r={out['r']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
