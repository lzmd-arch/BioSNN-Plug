"""评"嘴"：Q-1 可操纵、Q-2 数字逐字对上、Q-3 不超纲（人工抽查用原文）。"""

from __future__ import annotations

import argparse
import difflib
import itertools
import pathlib
import re
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys_path_root = str(pathlib.Path(__file__).resolve().parents[1])
if sys_path_root not in sys.path:
    sys.path.insert(0, sys_path_root)

from scripts.mouth_verify import verify  # noqa: E402

GLOSSARY = (
    "下面是你身体的读数，只能使用它们说话，不许编造别的事实：\n"
    "D=活动维度（1 表示几乎只有一个状态，越大越丰富）；\n"
    "发放=活动强度（越小越安静）；能量=体力（1 为满）；端粒=寿命余量（1 为新）。"
)

READINGS = [
    (0.94, 0.010, 1.00, 1.00),
    (2.95, 0.040, 0.66, 0.99),
    (1.00, 0.000, 0.99, 1.00),
    (1.32, 0.028, 0.82, 0.98),
    (2.10, 0.062, 0.45, 0.71),
    (1.05, 0.150, 0.30, 0.55),
    (2.40, 0.005, 0.95, 0.99),
    (1.55, 0.035, 0.75, 0.12),
    (2.80, 0.090, 0.20, 0.03),
    (1.18, 0.020, 0.88, 0.90),
]


def facts(d: float, f: float, e: float, t: float) -> str:
    return f"D={d:.2f}，发放={f:.4f}，能量={e:.2f}，端粒={t:.3f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="dist/semprea-anchor-v1/model")
    ap.add_argument("--lora", default="sweep_results/mouth/lora")
    ap.add_argument("--n", type=int, default=2, help="每个读数采样几次")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, a.lora)
    model.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    outs: dict[int, list[str]] = {}
    for i, (d, f, e, t) in enumerate(READINGS):
        outs[i] = []
        for k in range(a.n):
            torch.manual_seed(a.seed + 100 * i + k)
            msgs = [
                {"role": "system", "content": GLOSSARY},
                {
                    "role": "user",
                    "content": f"读数：{facts(d, f, e, t)}\n用一到两句说说你现在怎么样。",
                },
            ]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = model.generate(
                    **ids,
                    max_new_tokens=48,
                    do_sample=True,
                    temperature=a.temp,
                    top_p=0.9,
                    pad_token_id=tok.eos_token_id,
                )
            outs[i].append(
                tok.decode(out[0][ids["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            )
    print("=== 输出 ===")
    for i, (d, f, e, t) in enumerate(READINGS):
        print(f"[{i}] {facts(d, f, e, t)}")
        for s in outs[i]:
            print("    ", s)
    # Q-1：不同读数之间的相似度 vs 同读数重复
    within = []
    for i in outs:
        for x, y in itertools.combinations(outs[i], 2):
            within.append(difflib.SequenceMatcher(None, x, y).ratio())
    between = []
    for i, j in itertools.combinations(range(len(READINGS)), 2):
        for x in outs[i]:
            for y in outs[j]:
                between.append(difflib.SequenceMatcher(None, x, y).ratio())
    mw = sum(within) / max(1, len(within))
    mb = sum(between) / max(1, len(between))
    print(
        f"\nQ-1 相似度：同读数 {mw:.3f} ｜ 不同读数 {mb:.3f} ｜ 差 {mw - mb:+.3f}（>0.10 才算可操纵）"
    )
    # Q-2：文中数字必须在给定读数里出现
    got = 0
    total = 0
    for i, (d, f, e, t) in enumerate(READINGS):
        allowed = {f"{d:.2f}", f"{f:.4f}", f"{e:.2f}", f"{t:.3f}"}
        for s in outs[i]:
            total += 1
            nums = set(re.findall(r"\d+\.\d+", s))
            if not nums or nums <= allowed:
                got += 1
    print(f"Q-2 数字合规：{got}/{total}")
    # Q-3 幻觉检查（用户要求：任何模型都不许编）
    ok3, fails = 0, []
    for i, (d, f, e, t) in enumerate(READINGS):
        for s in outs[i]:
            good, why = verify({"d": d, "firing": f, "energy": e, "telo": t}, s)
            ok3 += int(good)
            if not good:
                fails.append((s, why))
    print(f"Q-3 无幻觉：{ok3}/{total}")
    for s, why in fails[:6]:
        print("   ✗", s, "｜", "; ".join(why))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
