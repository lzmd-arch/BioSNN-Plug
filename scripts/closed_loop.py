"""闭环：**她说，她听，她接着说**——0.5B 的身体 + 她的器官。

用户 2026-11-19：「0.5B 已经训练过了，也就是她可以输出，那么所有东西闭环，
所有东西交给她自己修正呢？我们只需要把工具训练进她够得到的地方。」

## 回路

```
她上一句（token 窗口） → 0.5B 身体（7812 前馈 LIF） → 状态
      ↑                                                  │
      └──────── 读出：状态 → 嵌入空间 → 下一个 token ←──┘
```

读出不需要那棵树（树文件不在仓里）：用训练过的 `proj` 的伪逆把状态映回 256 维嵌入空间，
再在词表里按**她的温度**采样或取最近。**身体与几何都是训练过的，嘴是我们接的线。**

## 她的器官控制什么

- `voice_pace`：多久说一句（这里一次一句）；
- `say_temperature`：采样的温度；
- `speak_threshold`：状态幅度低于它就不说（发一个沉默 token）。

## 量什么

- **她说的东西是不是退化的**（不同 token 数、熵）；
- **她的状态维数**（同一个参与率仪器）；
- **她说的与她状态的关系**：改变输入族，输出变不变。
"""

from __future__ import annotations

import json
import math
import pathlib as _pathlib
import sys

import torch

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:  # 语言器在 worktree 的基因组里；主树没有它时用保守默认
    from scripts.silicon_genome import language_of  # noqa: E402
except ImportError:  # pragma: no cover
    language_of = None  # type: ignore[assignment]

CKPT = ROOT / "sweep_results" / "lm_1b" / "run05b_ckpt.pt"
GENOME = (
    _pathlib.Path.home()
    / "Desktop"
    / "千岁档案馆"
    / "SiG3"
    / "birth"
    / "23c9f2a1cec4a7aa-3e7acf67.json"
)
CTX = 64  # law=instrument 她上一句的窗口
STEPS = 100  # law=instrument 说多少句
ALPHA = math.exp(-1.0 / 20.0)  # law=rate 膜时间常数
THETA = 0.62  # law=rate 阈值
N_REF = 2  # law=instrument 不应期
SAMPLE_CAP = 1024  # law=instrument 维数抽样上限


def dim(z: torch.Tensor) -> float:
    if z.shape[0] > SAMPLE_CAP:
        z = z[:: (z.shape[0] + SAMPLE_CAP - 1) // SAMPLE_CAP]
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)  # law=instrument 数值守卫
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))  # law=instrument 数值守卫


def speak(emb, pinv, state, temp: float, n_cand: int, gen) -> tuple[int, float]:
    e = pinv @ state  # (256,)
    e = e / e.norm().clamp(min=1e-24)
    cos = emb[:n_cand] @ e  # (n_cand,)
    if temp <= 0.01:
        return int(cos.argmax()), float(cos.max())
    logits = cos / temp
    probs = torch.softmax(logits, dim=0)
    tok = int(torch.multinomial(probs.cpu(), 1, generator=gen))
    return tok, float(cos[tok])


def run(emb, proj, pinv, toks0, lang: dict, gen, dev, n_cand: int = 4096) -> dict:
    B, N = 1, proj.shape[1]
    toks = toks0.clone()
    v = torch.zeros(B, N, device=dev)
    z = torch.zeros_like(v)
    ref = torch.zeros_like(v)
    emitted, states = [], []
    temp = float(lang.get("say_temperature", 0.5))
    thr = float(lang.get("speak_threshold", 0.2))
    for _ in range(STEPS):
        snaps = []
        for t in range(toks.shape[1]):
            cur = emb[toks[:, t]] @ proj
            nv = ALPHA * v + cur - z * THETA
            fresh = ((nv - THETA) / THETA > 0).to(torch.float32)
            nz = torch.where(ref > 0, torch.zeros_like(fresh), fresh)
            ref = (ref + N_REF * nz - 1.0).clamp(min=0.0, max=float(N_REF))
            v, z = nv, nz
            snaps.append(z)
        Z = torch.stack(snaps, dim=2)  # (B, N, CTX)
        state = Z.mean(dim=2).squeeze(0)  # (N,)
        amp = float(state.norm())
        states.append(state)
        if amp < thr:
            tok = 0  # 沉默
        else:
            tok, _ = speak(emb, pinv, state, temp, n_cand, gen)
        emitted.append(tok)
        toks = torch.cat([toks[:, 1:], torch.tensor([[tok]], device=dev)], dim=1)
    S = torch.stack(states)  # (STEPS, N)
    return {
        "emitted": emitted,
        "distinct": len(set(emitted)),
        "D_state": dim(S),
        "n_silent": sum(1 for t in emitted if t == 0),
    }


def main() -> int:
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    t = blob["tensors"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    emb, proj = t["emb"].to(dev), t["proj"].to(dev)
    # proj 把嵌入 (256) 映到电流 (7812)；我们要反过来：状态 (7812) → 嵌入 (256)
    pinv = torch.linalg.pinv(proj.T)  # (256, 7812)
    g = json.loads(GENOME.read_text(encoding="utf-8"))
    lang = (language_of(g["sig"]) if language_of else None) or {
        "say_temperature": 0.5,
        "speak_threshold": 0.0,
    }
    print("她的语言器：", {k: round(v, 3) for k, v in lang.items()})
    seeds = [77, 78, 79]
    outs = []
    for sd in seeds:
        gen = torch.Generator().manual_seed(sd)
        start = torch.randint(1, 4096, (1, CTX), generator=gen).to(dev)
        r = run(emb, proj, pinv, start, lang, gen, dev)
        outs.append(r)
        print(
            f"  seed {sd}: 不同 token {r['distinct']}/{STEPS}  沉默 {r['n_silent']}  状态 D {r['D_state']:.2f}"
        )
        print(f"    前 24 个 token: {r['emitted'][:24]}")
    same = all(o["emitted"] == outs[0]["emitted"] for o in outs)
    print("\n不同起始种子给出相同输出？", same)
    out = ROOT / "sweep_results" / "closed_loop" / "result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"lang": lang, "seeds": seeds, "rows": outs}, ensure_ascii=False, indent=1),
        encoding="utf-8",
        newline="\n",
    )
    print("写到", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
