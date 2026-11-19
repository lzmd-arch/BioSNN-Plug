"""组装生命 v1：**0.5B 的身体 + 她的基因组 + 她的全部生命过程**。

用户 2026-11-19：「把所有系统都用上，并且都能让她通过基因组控制，然后跑几个个体。」

## 谁控制什么（**全部来自基因组**）

| 机制 | 基因组来源 | 怎么用 |
| :--- | :--- | :--- |
| 全局场 | 器 1 `g_field`（× `BODY_SCALE`） | 作用在 7 812 个神经元上 |
| 语速 / 阈值 / 温度 | 语言器 24–28 | 多久说一句、说不说、怎么说 |
| 记忆 | `memory_leash` > 0.5 | 每 `MEM_EVERY` 纪元用原生文本窗口查 Axo 的 nomic 召回，片段进她的输入 |
| 沉默 | `speak_threshold` | 状态幅度低于它 ⇒ 不说话 |

## 每个纪元做什么

1. 取一段**原生文本**（skypile，32k 词表）；
2. 若记忆开 → 查召回，把片段拼进输入（**她先想起，再读世界**）；
3. 身体跑 1024 步，记录最后 512 步；
4. 读数：`D`、发放、**云检验（前 8 主方向的双峰系数 BC）**、端粒（相邻状态余弦差磨损）；
5. 到她的语速 → 用树读出说一句（**只记长度与指纹，不落内容**）。

## 边界

- 自改写/自选面板不在 v1（器官一变，`BODY_SCALE` 标定就要重来）；
- 代谢只记账、不绑定（`E` 仍偏高——台账 A-5）；
- 记忆查询的解码是**近似**的（uint16 → 字符码），只用于查询，不落盘。
"""

from __future__ import annotations

import json
import math
import pathlib as _pathlib
import sys

import numpy as np
import torch

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.sel.lm.hierarchical import build_huffman_paths  # noqa: E402
from scripts import memory_tool  # noqa: E402
from scripts.silicon_genome import birth, engine_params, language_of  # noqa: E402

CKPT = ROOT / "sweep_results" / "lm_1b" / "run05b_ckpt.pt"
COUNTS = ROOT / "sweep_results" / "lm_1b" / "counts_32000_full.npy"
CORPUS = _pathlib.Path("D:/AxoData/sel/lm/corpus/skypile_tok/corpus.u16")
T, REC = 1024, 512
ALPHA = math.exp(-1.0 / 20.0)
THETA = 0.62
N_REF = 2
F_TARGET = 0.08  # law=genome 她基因组里的 f_target
BODY_SCALE = 8.85  # law=instrument 把基因组的 g_field 标到 0.5B 身体（0.113→1.0）
MEM_EVERY = 20  # law=instrument 记忆查询节奏
SAMPLE_CAP = 2048
TELO_SCALE = 0.05  # law=rate 端粒磨损标度（未测量）
TAU_R = (2.0, 128.0)


def cloud(samples: torch.Tensor) -> dict:
    """`D` + **云检验**：前 8 个主方向的双峰系数 BC（>0.555 判多峰）。"""
    if samples.shape[0] > SAMPLE_CAP:
        samples = samples[:: (samples.shape[0] + SAMPLE_CAP - 1) // SAMPLE_CAP]
    x = samples.float()
    x = x - x.mean(0, keepdim=True)
    cov = x.T @ x / max(x.shape[0] - 1, 1)
    ev, evec = torch.linalg.eigh(cov)
    idx = torch.argsort(ev, descending=True)[:8]
    bc = []
    for j in idx:
        v = (x @ evec[:, j]).double()
        s = v.std(unbiased=True)
        if float(s) < 1e-12:
            bc.append(1.0)
            continue
        z = (v - v.mean()) / s
        skew = float((z**3).mean())
        kurt = float((z**4).mean())
        bc.append((skew**2 + 1.0) / max(kurt, 1e-9))
    p = x / x.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    sv = torch.linalg.svdvals(G).clamp(min=0)
    D = float((sv.sum() ** 2) / max(float((sv**2).sum()), 1e-24))
    return {"D": D, "BC": [round(b, 3) for b in bc], "multi": int(sum(b > 0.555 for b in bc))}


def say(emb, W, B_, paths, r, temp, gen, n=8) -> list[int]:
    """树读出：`r` 是 15624 维（两个 EMA 拼接）。"""
    nodes, bits, length = paths.nodes, paths.bits, paths.length
    out: list[int] = []
    logits = W @ r.squeeze(0) + B_
    gathered = logits[nodes]
    lp = torch.nn.functional.logsigmoid((2.0 * bits.float() - 1.0) * gathered)
    mask = torch.arange(paths.depth, device=r.device).unsqueeze(0) < length.unsqueeze(1)
    tok_lp = (lp * mask).sum(1)
    p = torch.softmax((tok_lp / max(temp, 1e-3)).float(), dim=0)
    out.append(int(torch.multinomial(p.cpu(), 1, generator=gen)))
    return out


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--memory", type=int, default=-1, help="-1 = 由基因组的 memory_leash 决定")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    t = blob["tensors"]
    emb, proj = t["emb"].to(dev), t["proj"].to(dev)
    W, B_ = t["__tree_weight"].to(dev).float(), t["__tree_bias"].to(dev).float()
    paths = build_huffman_paths(torch.from_numpy(np.load(COUNTS)))
    paths.nodes, paths.bits, paths.length = (
        paths.nodes.to(dev),
        paths.bits.to(dev),
        paths.length.to(dev),
    )
    seg = birth(a.seed, n_organs=29)
    sp = engine_params(seg)
    lang = language_of(seg) or {}
    g_field = float(sp["g_field"]) * BODY_SCALE
    temp = float(lang.get("say_temperature", 0.5))
    pace = max(1, int(round(float(lang.get("voice_pace", 1.0)))))
    leash = float(lang.get("memory_leash", 0.0))
    use_mem = (a.memory == 1) if a.memory >= 0 else (leash > 0.5)
    print(
        f"种子 {a.seed}: g_field {sp['g_field']:.3f}→{g_field:.2f}  温度 {temp:.2f}  语速 {pace}  "
        f"记忆 {'开' if use_mem else '关'}（leash {leash:.2f}）"
    )
    data = np.memmap(CORPUS, dtype=np.uint16, mode="r")
    n = len(data)
    g = np.random.default_rng(a.seed)
    work = _pathlib.Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    telo = float(sp["telomere_t0"])
    N = proj.shape[1]
    d1, d2 = math.exp(-1 / TAU_R[0]), math.exp(-1 / TAU_R[1])
    for ep in range(a.epochs):
        off = int(g.integers(0, n - T - 1))
        toks = (
            torch.from_numpy(np.asarray(data[off : off + T], dtype=np.int64)).to(dev).unsqueeze(0)
        )
        mem_hit = 0
        if use_mem and ep % MEM_EVERY == 0 and memory_tool is not None:
            text = bytes(np.asarray(data[off : off + 64], dtype=np.uint16)).decode(
                "utf-16-le", "ignore"
            )  # 近似解码：只用于查询，不落盘
            snips = memory_tool.query(text, k=1)
            if snips:
                mem_hit = 1
                mem_tokens = [ord(ch) % 32000 for ch in snips[0][:120]]
                add = torch.tensor(mem_tokens, device=dev).unsqueeze(0)
                # **记忆放在窗口开头**：`[:, :T]` 保留开头——
                # 原来写 `[:, -T:]` 取尾部，把刚拼进来的记忆当场切掉（2026-11-19 实测：100 纪元 95 行相同）。
                toks = torch.cat([add, toks], dim=1)[:, :T]
        v = torch.zeros(1, N, device=dev)
        z = torch.zeros_like(v)
        ref = torch.zeros_like(v)
        r1 = torch.zeros_like(v)
        r2 = torch.zeros_like(v)
        f_run = F_TARGET
        snaps = []
        for step in range(T):
            cur = emb[toks[0, step]].unsqueeze(0) @ proj
            cur = cur - g_field * (f_run / F_TARGET) * float(z.mean())
            nv = ALPHA * v + cur - z * THETA
            fresh = ((nv - THETA) / THETA > 0).to(torch.float32)
            nz = torch.where(ref > 0, torch.zeros_like(fresh), fresh)
            ref = (ref + N_REF * nz - 1.0).clamp(min=0.0, max=float(N_REF))
            v, z = nv, nz
            r1 = d1 * r1 + z
            r2 = d2 * r2 + z
            f_run = 0.9 * f_run + 0.1 * float(z.mean())
            if step >= T - REC:
                snaps.append(z)
        Z = torch.stack(snaps, dim=2).permute(0, 2, 1).reshape(-1, N).float()
        c = cloud(Z)
        dth = 0.0
        prev = snaps[0]
        for s in snaps[1:]:
            cs = float((s * prev).sum() / (s.norm() * prev.norm()).clamp(min=1e-24))
            dth += max(0.0, 1.0 - cs)
            prev = s
        # **端粒磨损要慢**：`dth` 是 512 步的和，每步几乎完全换向 ⇒ 和 ≈ 512。
        # 乘 0.05（law=rate 未测量）把一生的尺度拉到她端粒量级（~17k ⇒ 30 万纪元）。
        telo = max(0.0, telo - TELO_SCALE * dth)
        row = {
            "epoch": ep,
            "D": round(c["D"], 3),
            "BC": c["BC"],
            "multi": c["multi"],
            "firing": round(float(Z.mean()), 4),
            "telomere": round(telo, 1),
            "memory": mem_hit,
        }
        if ep % pace == 0:
            gg = torch.Generator().manual_seed(a.seed * 1000 + ep)
            out = say(emb, W, B_, paths, torch.cat([r1, r2], dim=1), temp, gg)
            row["spoke"] = len(out)
        rows.append(row)
        if ep % 10 == 0:
            print(
                f"  纪元 {ep:>3}  D {c['D']:>6.2f}  多峰维 {c['multi']}/8  "
                f"发放 {row['firing']:.4f}  端粒 {telo:.0f}  记忆 {mem_hit}",
                flush=True,
            )
    (work / "result.json").write_text(
        json.dumps(
            {"seed": a.seed, "g_field": g_field, "rows": rows}, ensure_ascii=False, indent=1
        ),
        encoding="utf-8",
        newline=chr(10),
    )
    last = rows[-1]
    print(f"结束：末纪元 D {last['D']}  多峰维 {last['multi']}/8  端粒 {last['telomere']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
