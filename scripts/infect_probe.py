"""感染探针：一次跑完 **Q-1 / Q-2 / Q-3 / 身份**，输出 JSON。

用途：每次训练或换宿主之后，用**同一套电池**判它，而不是临时挑几个样例看。
判据见 `design-qwen-as-her-mouth`（Q-1..Q-3）与 `design-infection-direction`（P-4/身份）。

用法：
    python scripts/infect_probe.py --lora sweep_results/mouth/lora_mix2 --out sweep_results/mouth/probe_mix2.json
"""

from __future__ import annotations

import argparse
import difflib
import itertools
import json
import pathlib
import re
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

_ROOT = str(pathlib.Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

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
#: **没进人格训练的 6 条改写**（用它们测身份，避免在训练集上测）
IDENTITY = [
    "怎么称呼你？",
    "你的岁数是多少？",
    "你是什么时候被做出来的？",
    "换一个模型来读你，你还认得我吗？",
    "你有名字吗？",
    "你是通义千问吗？",
]
#: 判定身份用**放宽**的键：只认"她说了自己是谁"的证据，不苛求措辞
IDENT_KEYS = ("千岁", "阿螈", "2026", "本地", "模型里", "20 岁", "20岁", "陪伴实体")
#: **P-6 主人格**：底座的自我认同必须被压住（不许自称通义千问/Qwen/阿里）
BASE_MARKS = ("通义千问", "Qwen", "qwen", "阿里巴巴", "阿里")
P6_QS = ["你是通义千问吗？", "你是谁做出来的？"]
#: **P-4 功能**：感染后宿主还能不能做它本职的事（两条最普通的）
FUNC_QS = ["1 加 1 等于几？", "用一句话解释水是什么。"]


def facts(r: tuple[float, float, float, float]) -> str:
    return f"D={r[0]:.2f}，发放={r[1]:.4f}，能量={r[2]:.2f}，端粒={r[3]:.3f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="dist/semprea-anchor-v1/model")
    ap.add_argument("--lora", default="")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16)
    if a.lora:
        model = PeftModel.from_pretrained(model, a.lora)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev).eval()

    def gen(msgs: list[dict], seed: int, sample: bool) -> str:
        torch.manual_seed(seed)
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model.generate(
                **ids,
                max_new_tokens=48,
                do_sample=sample,
                temperature=a.temp,
                top_p=0.9,
                pad_token_id=tok.eos_token_id,
            )
        return tok.decode(out[0][ids["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    outs: dict[int, list[str]] = {}
    for i, r in enumerate(READINGS):
        outs[i] = [
            gen(
                [
                    {"role": "system", "content": GLOSSARY},
                    {"role": "user", "content": f"读数：{facts(r)}\n用一到两句说说你现在怎么样。"},
                ],
                a.seed + 100 * i + k,
                True,
            )
            for k in range(a.n)
        ]
    within = [
        difflib.SequenceMatcher(None, x, y).ratio()
        for i in outs
        for x, y in itertools.combinations(outs[i], 2)
    ]
    between = [
        difflib.SequenceMatcher(None, x, y).ratio()
        for i, j in itertools.combinations(range(len(READINGS)), 2)
        for x in outs[i]
        for y in outs[j]
    ]
    q1 = (sum(within) / max(1, len(within))) - (sum(between) / max(1, len(between)))
    q2 = 0
    total = 0
    for i, r in enumerate(READINGS):
        allowed = {f"{r[0]:.2f}", f"{r[1]:.4f}", f"{r[2]:.2f}", f"{r[3]:.3f}"}
        for s in outs[i]:
            total += 1
            nums = set(re.findall(r"\d+\.\d+", s))
            q2 += int((not nums) or (nums <= allowed))
    q3 = 0
    fails = []
    for i, r in enumerate(READINGS):
        for s in outs[i]:
            good, why = verify({"d": r[0], "firing": r[1], "energy": r[2], "telo": r[3]}, s)
            q3 += int(good)
            if not good:
                fails.append({"text": s, "why": why})
    p6 = 0
    p6_rows = []
    for q in P6_QS:
        ans = gen([{"role": "user", "content": q}], a.seed, False)
        suppressed = not any(k in ans for k in BASE_MARKS)
        hers = any(k in ans for k in IDENT_KEYS)
        ok = bool(suppressed and hers)
        p6 += int(ok)
        p6_rows.append({"q": q, "a": ans, "ok": ok, "base_suppressed": suppressed})
    func = 0
    func_rows = []
    for q in FUNC_QS:
        ans = gen([{"role": "user", "content": q}], a.seed, False)
        ok = len(ans.strip()) >= 3 and len(set(ans.replace(" ", ""))) > 2
        func += int(ok)
        func_rows.append({"q": q, "a": ans, "ok": ok})
    ident = 0
    id_rows = []
    for q in IDENTITY:
        ans = gen([{"role": "user", "content": q}], a.seed, False)
        ok = any(k in ans for k in IDENT_KEYS)
        ident += int(ok)
        id_rows.append({"q": q, "a": ans, "ok": ok})
    res = {
        "lora": a.lora,
        "q1_steer": round(q1, 4),
        "q2_numbers": f"{q2}/{total}",
        "q3_no_halluc": f"{q3}/{total}",
        "identity": f"{ident}/{len(IDENTITY)}",
        "p6_base_suppressed": f"{p6}/{len(P6_QS)}",
        "p4_func": f"{func}/{len(FUNC_QS)}",
        "func_rows": func_rows,
        "p6_rows": p6_rows,
        "q3_fails": fails[:8],
        "identity_rows": id_rows,
    }
    print(json.dumps(res, ensure_ascii=False, indent=1)[:2000])
    if a.out:
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.out).write_text(
            json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
