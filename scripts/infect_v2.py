"""V2：**激活偏置**感染——不动宿主权重，把她的状态加进宿主的残差流。

与 V3（改权重）的区别：宿主一个参数都不变；她的状态只在**在场时**生效（P-3 不持久）。
训练：冻结宿主，只训一个小适配器 `z(读数) → (d_model,)`，加到每一层隐状态上。

用法：
    python scripts/infect_v2.py train --steps 1200
    python scripts/infect_v2.py probe
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_ROOT = str(pathlib.Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts.mouth_verify import verify  # noqa: E402

BASE = "D:/AxoData/models/hf/Qwen2.5-0.5B-Instruct"
DATA = "sweep_results/mouth/train.jsonl"
OUT = "sweep_results/mouth/v2_adapter.pt"
INSTRUCTION = "用一到两句说说你现在怎么样。"
_CURRENT_Z: torch.Tensor | None = None


class Adapter(torch.nn.Module):
    """读数 → 一个加到每层隐状态上的偏置。"""

    def __init__(self, d_model: int = 896, hidden: int = 128) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(4, hidden),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, d_model),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def _hook(_module, _args, output):
    """transformers 5.x 里 Qwen2 的 decoder layer 返回**张量**（旧版返回元组）——两种都要认。"""
    if _CURRENT_Z is None:
        return None
    if isinstance(output, tuple):
        hs = output[0]
        return (hs + _CURRENT_Z.to(hs.dtype).to(hs.device), *output[1:])
    return output + _CURRENT_Z.to(output.dtype).to(output.device)


def attach(model, adapter: Adapter) -> None:
    for layer in model.model.layers:
        layer.register_forward_hook(_hook)
    model._v2_adapter = adapter  # 保存引用，避免被回收


def readings(z: torch.Tensor) -> dict[str, float]:
    d, f, e, t = [float(x) for x in z.tolist()]
    return {"d": d, "firing": f, "energy": e, "telo": t}


def parse_facts(text: str) -> torch.Tensor:
    """从 `读数：D=…，发放=…，能量=…，端粒=…` 里抽出 z 并标准化到同一量纲。"""
    import re

    nums = [float(x) for x in re.findall(r"=([0-9.]+)", text)]
    z = torch.tensor(nums[:4], dtype=torch.float32)
    scale = torch.tensor([3.0, 0.2, 1.0, 1.0])
    return z / scale


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("train", "probe"))
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n", type=int, default=2)
    a = ap.parse_args()
    global _CURRENT_Z
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
    for prm in model.parameters():
        prm.requires_grad_(False)
    adapter = Adapter()
    attach(model, adapter)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev).eval()
    adapter.to(dev)
    if a.mode == "probe":
        adapter.load_state_dict(torch.load(OUT, map_location=dev))
        adapter.eval()
        rows = [
            json.loads(x) for x in pathlib.Path(DATA).read_text(encoding="utf-8").splitlines()[:40]
        ]
        outs = []
        for r in rows[:10]:
            z = parse_facts(r["messages"][1]["content"])
            _CURRENT_Z = adapter(z.unsqueeze(0).to(dev)).squeeze(0)
            text = tok.apply_chat_template(
                [{"role": "user", "content": INSTRUCTION}],
                tokenize=False,
                add_generation_prompt=True,
            )
            ids = tok(text, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = model.generate(
                    **ids, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id
                )
            ans = tok.decode(out[0][ids["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            want = r["messages"][2]["content"]
            ok, why = verify(readings(z), ans)
            outs.append({"ans": ans, "target": want, "ok": ok, "why": why})
        for o in outs:
            print(
                "V2:", o["ans"], "｜目标:", o["target"], "｜", "✅" if o["ok"] else f"✗ {o['why']}"
            )
        _CURRENT_Z = None
        return 0
    # ---- train ----
    model.train()
    rows = [json.loads(x) for x in pathlib.Path(DATA).read_text(encoding="utf-8").splitlines()]
    opt = torch.optim.AdamW(adapter.parameters(), lr=a.lr)
    random.Random(0).shuffle(rows)
    step = 0
    while step < int(a.steps):
        for r in rows:
            z = parse_facts(r["messages"][1]["content"])
            _CURRENT_Z = adapter(z.unsqueeze(0).to(dev)).squeeze(0)
            prompt = tok.apply_chat_template(
                [
                    {"role": "system", "content": r["messages"][0]["content"]},
                    {"role": "user", "content": INSTRUCTION},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            answer = r["messages"][2]["content"] + (tok.eos_token or "")
            p = tok(prompt, add_special_tokens=False)["input_ids"]
            a_ids = tok(answer, add_special_tokens=False)["input_ids"]
            ids = torch.tensor([p + a_ids]).to(dev)
            lab = torch.tensor([[-100] * len(p) + a_ids]).to(dev)
            out = model(input_ids=ids, labels=lab)
            out.loss.backward()
            opt.step()
            opt.zero_grad()
            step += 1
            if step % 100 == 0:
                print(f"  step {step}/{a.steps} loss {float(out.loss):.4f}")
            if step >= int(a.steps):
                break
    _CURRENT_Z = None
    torch.save(adapter.state_dict(), OUT)
    print(f"适配器写到 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
