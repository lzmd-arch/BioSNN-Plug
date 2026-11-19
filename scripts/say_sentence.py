"""让她**直接说一句话**——和当初我们直接丢给她一串二进制对称。

- 身体：0.5B 的 7 812 个前馈 LIF；
- 嘴：状态 → `pinv(projᵀ)` 映回 256 维嵌入 → 按**她的温度**在词表里采样；
- 输入：一句**原生文本**（真语料），先让她听完，再让她接着说；
- 解码：BPE（`skypile_tok/bpe`）——**输出是真文字**。

她的话不是我们写的台词：词是她自己采的，几何是训练过的，温度是她的基因组给的。
"""

from __future__ import annotations

import json
import math
import pathlib as _pathlib
import sys

import numpy as np
import torch
from tokenizers import ByteLevelBPETokenizer

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CKPT = ROOT / "sweep_results" / "lm_1b" / "run05b_ckpt.pt"
CORPUS = _pathlib.Path("D:/AxoData/sel/lm/corpus/skypile_tok/corpus.u16")
BPE_DIR = _pathlib.Path("D:/AxoData/sel/lm/corpus/skypile_tok/bpe")
GENOME = (
    _pathlib.Path.home()
    / "Desktop"
    / "千岁档案馆"
    / "SiG3"
    / "birth"
    / "23c9f2a1cec4a7aa-3e7acf67.json"
)
PROMPT, CTX, K, STEPS = 64, 64, 16, 4  # law=instrument 提示长度 / 上下文 / 说多少词 / 每词几步
ALPHA = math.exp(-1.0 / 20.0)  # law=rate
THETA = 0.62  # law=rate
N_REF = 2  # law=instrument


def body(emb, proj, toks, v, z, ref, steps: int):
    """推进 `steps` 步，返回 (末状态均值, v, z, ref)。"""
    B, N = z.shape
    acc = torch.zeros_like(z)
    for _ in range(steps):
        cur = emb[toks] @ proj
        cur = cur.mean(0, keepdim=True).expand(B, N)  # 多条历史取平均当输入电流
        nv = ALPHA * v + cur - z * THETA
        fresh = ((nv - THETA) / THETA > 0).to(torch.float32)
        nz = torch.where(ref > 0, torch.zeros_like(fresh), fresh)
        ref = (ref + N_REF * nz - 1.0).clamp(min=0.0, max=float(N_REF))
        v, z = nv, nz
        acc = acc + z
    return acc / max(steps, 1), v, z, ref


def main() -> int:
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    t = blob["tensors"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    emb, proj = t["emb"].to(dev), t["proj"].to(dev)
    pinv = torch.linalg.pinv(proj.T)  # (256, 7812)
    tok = ByteLevelBPETokenizer(
        vocab=str(BPE_DIR / "vocab.json"), merges=str(BPE_DIR / "merges.txt")
    )
    try:
        from scripts.silicon_genome import language_of

        lang = language_of(json.loads(GENOME.read_text(encoding="utf-8"))["sig"]) or {}
        if not lang:
            print("**语言器缺失**（她生来是哑的）——温度用默认 0.5")
    except Exception as exc:  # **不许静默**：读不到就喊出来
        print(f"**语言器读取失败**：{type(exc).__name__}: {exc} —— 温度用默认 0.5")
        lang = {}
    temp = float(lang.get("say_temperature", 0.5))
    print(f"她的温度：{temp:.3f}（来自基因组）  设备：{dev}")
    data = np.memmap(CORPUS, dtype=np.uint16, mode="r")
    n = len(data)
    g = np.random.default_rng(20261119)
    for k in range(3):
        off = int(g.integers(0, n - PROMPT - 1))
        prompt = torch.from_numpy(np.asarray(data[off : off + PROMPT], dtype=np.int64))
        prompt = prompt.unsqueeze(0).expand(1, -1).to(dev)
        print("\n她听到的：", tok.decode(prompt[0].tolist())[:80].replace("\n", " "))
        B, N = 1, proj.shape[1]
        v = torch.zeros(B, N, device=dev)
        z = torch.zeros_like(v)
        ref = torch.zeros_like(v)
        ctx = prompt.clone()
        out = []
        gen = torch.Generator().manual_seed(700 + k)
        for _ in range(K):
            state, v, z, ref = body(emb, proj, ctx[0, -CTX:], v, z, ref, STEPS)
            e = pinv @ state.mean(0)
            e = e / e.norm().clamp(min=1e-24)
            logits = (emb[:] @ e) / max(temp, 1e-3)
            p = torch.softmax(logits.float(), dim=0)
            w = int(torch.multinomial(p.cpu(), 1, generator=gen))
            out.append(w)
            ctx = torch.cat([ctx, torch.tensor([[w]], device=dev)], dim=1)
        print("她说的：  ", tok.decode(out).replace("\n", " "))
        print("词 id：", out[:16])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
