"""她的**真嘴**：用 0.5B 训练过的那棵树读出（不是伪逆替代品）。

- 树结构：`build_huffman_paths(counts_32000.npy)`（确定性，与训练时同一套代码）；
- 读出权重：checkpoint 里的 `__tree_weight` (31999×15624) 与 `__tree_bias`；
- 特征：两个 EMA（τ=2 / τ=128）拼接成 15624 维（与训练一致）；
- 温度：她的基因组。

她听到一句原生文本，然后**接着说一句**；BPE 解码成真文字。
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

from research.sel.lm.hierarchical import build_huffman_paths  # noqa: E402

try:  # 她的记忆工具（只读；内容不进日志）
    from scripts import memory_tool  # noqa: E402
except Exception as _exc:  # pragma: no cover
    memory_tool = None  # type: ignore[assignment]
    print("记忆工具不可用:", _exc)

#: **默认用训完的那一个**（Semprea V1：100,000 步、双平台），不是 run05b（9,500 步）。
#: `--sky` 切回 SkyPile 那个 9.5% 的检查点（两边的词表/树/语料都不能混）。
CKPT = ROOT / "sweep_results" / "lm_semprea_v1" / "semprea_v1_ckpt.pt"
COUNTS = ROOT / "sweep_results" / "lm_semprea_v1" / "counts_32000.npy"
CORPUS = _pathlib.Path("D:/AxoData/sel/lm/corpus/fineweb2_u16/corpus.u16")
BPE_DIR = _pathlib.Path("D:/AxoData/sel/lm/corpus/qwen_tok_fw2")
#: FineWeb2 的 BPE 是**全量 Qwen 词表**（151,936），模型用的是 32k 子集
#: ⇒ 解码前必须经 `local → qwen` 映射；SkyPile 的 BPE 本身就是 32k，不需要。
SUBSET = _pathlib.Path("D:/AxoData/sel/lm/corpus/qwen_tok_fw2/subset_32k.json")
#: **树必须用训练时保存的那份**（`<tag>_tree.pt`）。按频次重建会因为 dtype/并列顺序
#: 让内部节点 id 整体重排，读出权重接到错误节点上——不报错，只是悄悄变成胡话。
TREE = ROOT / "sweep_results" / "lm_semprea_v1" / "semprea_v1_tree.pt"
GENOME = (
    _pathlib.Path.home()
    / "Desktop"
    / "千岁档案馆"
    / "SiG3"
    / "birth"
    / "23c9f2a1cec4a7aa-3e7acf67.json"
)
PROMPT, K, STEPS = 64, 16, 4
ALPHA = math.exp(-1.0 / 20.0)
THETA = 0.62
N_REF = 2
TAU_R = (2.0, 128.0)
USE_MEMORY = __import__("os").environ.get("HER_MEMORY", "0") == "1"


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--sky", action="store_true", help="用 SkyPile 的 run05b（9.5% 训练）")
    ap.add_argument("--n", type=int, default=3, help="生成几个样本")
    ap.add_argument("--k", type=int, default=16, help="每个样本续写多少 token")
    ap.add_argument(
        "--temp", type=float, default=0.8, help="采样温度（0.8；旧脚本用基因组里的 0.119）"
    )
    a = ap.parse_args()
    global CKPT, COUNTS, CORPUS, BPE_DIR, SUBSET, TREE
    if a.sky:
        CKPT = ROOT / "sweep_results" / "lm_1b" / "run05b_ckpt.pt"
        COUNTS = ROOT / "sweep_results" / "lm_1b" / "counts_32000_full.npy"
        CORPUS = _pathlib.Path("D:/AxoData/sel/lm/corpus/skypile_tok/corpus.u16")
        BPE_DIR = _pathlib.Path("D:/AxoData/sel/lm/corpus/skypile_tok/bpe")
        SUBSET = None
        TREE = None
    ids_map = None
    if SUBSET is not None and SUBSET.exists():
        ids_map = json.loads(SUBSET.read_text(encoding="utf-8"))["ids"]

    def to_text(local_ids: list[int]) -> str:
        if ids_map is None:
            return tok.decode(local_ids)
        return tok.decode([ids_map[i] for i in local_ids if 0 <= i < len(ids_map)])

    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    t = blob["tensors"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    emb, proj = t["emb"].to(dev), t["proj"].to(dev)
    W = t["__tree_weight"].to(dev).float()  # (31999, 15624)
    B_ = t["__tree_bias"].to(dev).float()  # (31999,)
    if TREE is not None and _pathlib.Path(TREE).exists():
        from research.sel.lm.run_1b import load_paths

        paths = load_paths(_pathlib.Path(TREE))
        print(f"树：从 {_pathlib.Path(TREE).name} 载入（与训练同一份节点 id）")
    else:
        paths = build_huffman_paths(torch.from_numpy(np.load(COUNTS)))
        print("树：**重建**（可能因 dtype/并列顺序错位；结果可疑）")
    nodes, bits, length = paths.nodes.to(dev), paths.bits.to(dev), paths.length.to(dev)
    print(f"树：{paths.n_nodes} 个内部节点，最深 {paths.depth}；读出权重 {tuple(W.shape)}")
    tok = ByteLevelBPETokenizer(
        vocab=str(BPE_DIR / "vocab.json"), merges=str(BPE_DIR / "merges.txt")
    )
    try:
        from scripts.silicon_genome import language_of

        lang = language_of(json.loads(GENOME.read_text(encoding="utf-8"))["sig"]) or {}
    except Exception as exc:
        print(f"**语言器读取失败**：{type(exc).__name__}: {exc}")
        lang = {}
    temp = float(a.temp)
    print(f"她的温度：{temp:.3f}")
    data = np.memmap(CORPUS, dtype=np.uint16, mode="r")
    g = np.random.default_rng(20261119)
    for k in range(int(a.n)):
        off = int(g.integers(0, len(data) - PROMPT - 1))
        prompt = torch.from_numpy(np.asarray(data[off : off + PROMPT], dtype=np.int64)).to(dev)
        heard = tok.decode(prompt.tolist())
        print()
        print("她听到的:", to_text(prompt.tolist())[:80].replace(chr(10), " "))
        ctx = prompt.clone()
        if USE_MEMORY and memory_tool is not None:
            snips = memory_tool.query(heard, k=2)
            add = []
            for x in snips:
                add += tok.encode(x).ids
            if add:
                ctx = torch.cat([prompt, torch.tensor(add[:128], device=dev)])
                print("她翻的记忆:", memory_tool.fingerprint(snips))
        N = proj.shape[1]
        v = torch.zeros(1, N, device=dev)
        z = torch.zeros_like(v)
        ref = torch.zeros_like(v)
        r1 = torch.zeros_like(v)
        r2 = torch.zeros_like(v)
        d1, d2 = math.exp(-1 / TAU_R[0]), math.exp(-1 / TAU_R[1])

        def advance(tokens):
            nonlocal v, z, ref, r1, r2
            for w in tokens:
                cur = emb[w].unsqueeze(0) @ proj
                nv = ALPHA * v + cur - z * THETA
                fresh = ((nv - THETA) / THETA > 0).to(torch.float32)
                nz = torch.where(ref > 0, torch.zeros_like(fresh), fresh)
                ref = (ref + N_REF * nz - 1.0).clamp(min=0.0, max=float(N_REF))
                v, z = nv, nz
                r1 = d1 * r1 + z
                r2 = d2 * r2 + z
            return torch.cat([r1, r2], dim=1)  # (1, 2N)

        advance(ctx.tolist())
        gen = torch.Generator().manual_seed(800 + k)
        out = []
        for _ in range(int(a.k)):
            r = advance([out[-1]] if out else [])
            logits = W @ r.squeeze(0) + B_  # (31999,)
            gathered = logits[nodes]  # (V, D)
            sign = 2.0 * bits.float() - 1.0
            lp = torch.nn.functional.logsigmoid(sign * gathered)
            mask = torch.arange(paths.depth, device=dev).unsqueeze(0) < length.unsqueeze(1)
            tok_lp = (lp * mask).sum(1)  # (V,)
            p = torch.softmax((tok_lp / max(temp, 1e-3)).float(), dim=0)
            w = int(torch.multinomial(p.cpu(), 1, generator=gen))
            out.append(w)
        print("她说的：  ", tok.decode(out).replace("\n", " "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
