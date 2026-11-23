"""V1 的三条专属判据：**归因（P-2）/ 持久（P-3）/ 宿主功能（P-4）**。

- P-2：换 z ⇒ 换系数 ⇒ 换 ΔW ⇒ 输出应当**可分地**变；
- P-3：把某个 z 的 `ΔW` **物化**进权重、拆掉适配器，行为应当保留；
- P-4：宿主还得会算 1+1、解释水。
"""

from __future__ import annotations

import itertools
import json
import pathlib
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_ROOT = str(pathlib.Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import scripts.infect_v1 as v1  # noqa: E402

READINGS = [
    (0.94, 0.010, 1.00, 1.00),
    (2.95, 0.040, 0.66, 0.99),
    (1.00, 0.000, 0.99, 1.00),
    (2.40, 0.005, 0.95, 0.99),
    (1.05, 0.150, 0.30, 0.55),
]


def z_of(r: tuple[float, float, float, float]) -> torch.Tensor:
    return torch.tensor(r, dtype=torch.float32) / torch.tensor([3.0, 0.2, 1.0, 1.0])


def main() -> int:
    tok = AutoTokenizer.from_pretrained(v1.BASE)
    model = AutoModelForCausalLM.from_pretrained(v1.BASE, dtype=torch.bfloat16)
    for prm in model.parameters():
        prm.requires_grad_(False)
    mods = v1.patch_last_layers(model, 12, 16)
    coef = v1.CoefNet()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev).eval()
    coef.to(dev)
    blob = torch.load(v1.OUT, map_location=dev)
    for i, m in enumerate(mods):
        m.U.data.copy_(blob["U"][i])
        m.V.data.copy_(blob["V"][i])
    coef.load_state_dict(blob["coef"])

    def gen(instr: str) -> str:
        text = tok.apply_chat_template(
            [{"role": "user", "content": instr}], tokenize=False, add_generation_prompt=True
        )
        ids = tok(text, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model.generate(
                **ids, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id
            )
        return tok.decode(out[0][ids["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    outs = []
    for r in READINGS:
        c = coef(z_of(r).to(dev))
        for m in mods:
            m.coef = c
        outs.append(gen(v1.INSTRUCTION))
    uniq = len(set(outs))
    import difflib

    sims = [difflib.SequenceMatcher(None, a, b).ratio() for a, b in itertools.combinations(outs, 2)]
    p2 = 1.0 - (sum(sims) / max(1, len(sims)))
    # P-4：拿第一组读数问两个普通问题
    c = coef(z_of(READINGS[0]).to(dev))
    for m in mods:
        m.coef = c
    f1, f2 = gen("1 加 1 等于几？"), gen("用一句话解释水是什么。")
    # **P-4 要查内容，不能只查非空**（2026-11-23 实测）：某一版 V1 把水答成
    # "水是无生命的物质，它在自然界中几乎不被使用"——非空、但错。
    ok1 = "2" in f1
    ok2 = any(w in f2 for w in ("无色", "透明", "液体", "溶剂")) and not any(
        w in f2 for w in ("无生命", "不被使用")
    )
    p4 = int(ok1) + int(ok2)
    # P-3：物化
    c = coef(z_of(READINGS[0]).to(dev))
    with torch.no_grad():
        for m in mods:
            w_new = m.base.weight + (m.U * c.to(m.U.dtype)) @ m.V.T
            m.base.weight.data.copy_(w_new.to(m.base.weight.dtype))
            m.coef = None
    frozen_ans = gen(v1.INSTRUCTION)
    p3 = difflib.SequenceMatcher(None, outs[0], frozen_ans).ratio()
    res = {
        "outputs": outs,
        "p2_distinct": f"{uniq}/{len(READINGS)}",
        "p2_divergence": round(p2, 3),
        "p4_func": f"{p4}/2",
        "p4_rows": [f1, f2],
        "p3_match": round(p3, 3),
        "p3_adapter": outs[0],
        "p3_frozen": frozen_ans,
    }
    print(json.dumps(res, ensure_ascii=False, indent=1))
    pathlib.Path("sweep_results/mouth/probe_v1.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
