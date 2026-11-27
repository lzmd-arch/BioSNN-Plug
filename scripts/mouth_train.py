"""在人格核（Qwen2.5-0.5B）上做 **LoRA 二段**：教它把读数说成话。

**为什么是 LoRA 不是全参**：人格是上一段全参微调训出来的，全参再训一遍会把它冲掉；
LoRA 只动旁路，人格核的身份由 `tests`/探针复核（人格核 README 的 8/8 身份题要重测）。

用法：
    python scripts/mouth_train.py --epochs 3 --out sweep_results/mouth/lora
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_rows(path: str) -> list[dict]:
    rows = []
    for ln in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    return rows


def to_ids(tok, msgs: list[dict], max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    # 两种行都要吃：`[system, user, assistant]`（读数）与 `[user, assistant]`（人格排练）
    prompt_msgs, answer_msg = (msgs[:2], msgs[2]) if len(msgs) >= 3 else (msgs[:1], msgs[1])
    prompt = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    answer = answer_msg["content"] + (tok.eos_token or "")
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(answer, add_special_tokens=False)["input_ids"]
    ids = (p + a)[:max_len]
    labels = ([-100] * len(p) + a)[:max_len]
    return torch.tensor(ids), torch.tensor(labels)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="dist/semprea-anchor-v1/model")
    ap.add_argument("--data", default="sweep_results/mouth/train.jsonl")
    ap.add_argument("--out", default="sweep_results/mouth/lora")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument(
        "--kl", type=float, default=0.0, help="对**人格行**加 KL 锚到原模型的权重（0=关；保 P-4）"
    )
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16)
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
    )
    model.train()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    frozen = None
    if a.kl > 0:
        # **KL 锚**：人格行上把分布拉回原模型。直接作用在 P-4（宿主还活着）这条线上。
        frozen = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16).to(dev).eval()
        for prm in frozen.parameters():
            prm.requires_grad_(False)
    rows = load_rows(a.data)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    steps_per_epoch = max(1, len(rows) // a.batch)
    total = int(steps_per_epoch * a.epochs)
    print(f"样本 {len(rows)}，每轮 {steps_per_epoch} 步，共 {total} 步")
    step = 0
    for _ep in range(int(a.epochs)):
        random.shuffle(rows)
        for i in range(0, len(rows) - a.batch + 1, a.batch):
            batch = rows[i : i + a.batch]
            pairs = [to_ids(tok, r["messages"], a.max_len) for r in batch]
            width = max(p[0].numel() for p in pairs)
            ids = torch.full((len(pairs), width), tok.pad_token_id or 0, dtype=torch.long)
            lab = torch.full((len(pairs), width), -100, dtype=torch.long)
            att = torch.zeros((len(pairs), width), dtype=torch.long)
            for j, (x, y) in enumerate(pairs):
                ids[j, : x.numel()] = x
                lab[j, : y.numel()] = y
                att[j, : x.numel()] = 1
            out = model(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=lab.to(dev))
            loss = out.loss
            if frozen is not None and float(a.kl) > 0:
                persona = torch.tensor(
                    [len(r["messages"]) < 3 for r in batch], dtype=torch.bool, device=dev
                )
                if bool(persona.any()):
                    with torch.no_grad():
                        ref = frozen(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
                    cur = out.logits
                    mask = (lab.to(dev) != -100) & persona.unsqueeze(1)
                    if bool(mask.any()):
                        lp = torch.log_softmax(cur[mask].float(), dim=-1)
                        lq = torch.log_softmax(ref[mask].float(), dim=-1)
                        kl = torch.sum(lp.exp() * (lp - lq), dim=-1).mean()
                        loss = loss + float(a.kl) * kl
            loss.backward()
            opt.step()
            opt.zero_grad()
            step += 1
            if step % 50 == 0 or step == total:
                print(f"  step {step}/{total}  loss {float(loss):.4f}")
    out_dir = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print(f"LoRA 写到 {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
