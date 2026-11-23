"""V1：**状态 → 低秩 ΔW**。最深的一种：宿主权重被她的状态改写。

与 V2 的区别：
- V2 只在**激活**上加偏置（她不在场就没了）；
- V1 改写的是**权重**——`W_eff = W + U·diag(c(z))·Vᵀ`，可以**物化保存**（P-3）。

共享基 `U, V` 是学出来的；`c(z)` 是一个小 MLP，把她的读数变成低秩系数。
所以"感染成什么样"由她的状态决定——这正是 P-2（归因）要测的东西。

用法：
    python scripts/infect_v1.py train --steps 1500
    python scripts/infect_v1.py probe
    python scripts/infect_v1.py freeze --out sweep_results/mouth/v1_infected.pt   # 物化一个 z 的感染
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import sys

import torch
import torch.nn.functional as F  # noqa: N812
from transformers import AutoModelForCausalLM, AutoTokenizer

_ROOT = str(pathlib.Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts.mouth_verify import verify  # noqa: E402

BASE = "D:/AxoData/models/hf/Qwen2.5-0.5B-Instruct"
DATA = "sweep_results/mouth/train.jsonl"
OUT = "sweep_results/mouth/v1_params.pt"
INSTRUCTION = "用一到两句说说你现在怎么样。"
RANK = 16


class LowRankLoRA(torch.nn.Module):
    """冻结原权重，学习 `U·diag(c)·Vᵀ` 的低秩增量；`c` 由她的状态给。"""

    def __init__(self, base: torch.nn.Linear, rank: int = RANK) -> None:
        super().__init__()
        self.base = base
        for prm in self.base.parameters():
            prm.requires_grad_(False)
        out_f, in_f = base.weight.shape
        # **初始化方向是标准 LoRA 的"B 置零、A 随机"**（2026-11-23 两次踩坑）：
        # - U=V=0：所有梯度都为零，永远学不动；
        # - U 随机、V=0：∂L/∂V ∝ (U·c) 太小（U~1/√d、c 初始也小），学得极慢，2000 步 loss 不动。
        # ⇒ **U（输出侧）置零、V（输入侧）随机**：ΔW 初始为 0，而 ∂L/∂U = c·G·Vᵀ ≠ 0，立刻开始学。
        self.U = torch.nn.Parameter(torch.zeros(out_f, rank))
        self.V = torch.nn.Parameter(torch.randn(in_f, rank) / (in_f**0.5))
        self.coef: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.coef is None:
            return self.base(x)
        w = self.base.weight + (self.U * self.coef.to(self.U.dtype)) @ self.V.T
        return F.linear(x, w.to(x.dtype), self.base.bias)


def parse_z(text: str) -> torch.Tensor:
    nums = [float(x) for x in re.findall(r"=([0-9.]+)", text)]
    z = torch.tensor(nums[:4], dtype=torch.float32)
    return z / torch.tensor([3.0, 0.2, 1.0, 1.0])


def readings(z: torch.Tensor) -> dict[str, float]:
    scale = torch.tensor([3.0, 0.2, 1.0, 1.0], device=z.device, dtype=z.dtype)
    d, f, e, t = [float(x) for x in (z * scale).tolist()]
    return {"d": d, "firing": f, "energy": e, "telo": t}


class CoefNet(torch.nn.Module):
    def __init__(self, rank: int = RANK, hidden: int = 32) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(4, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, rank)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(z))


def patch_last_layers(model, n_layers: int = 4, rank: int = RANK) -> list[LowRankLoRA]:
    mods = []
    layers = model.model.layers
    for layer in layers[-int(n_layers) :]:
        for name in ("q_proj", "o_proj"):
            base = getattr(layer.self_attn, name)
            lr = LowRankLoRA(base, rank)
            setattr(layer.self_attn, name, lr)
            mods.append(lr)
    return mods


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("train", "probe", "freeze"))
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--layers", type=int, default=12, help="改写到最后多少层的注意力投影")
    ap.add_argument("--rank", type=int, default=RANK)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
    for prm in model.parameters():
        prm.requires_grad_(False)
    mods = patch_last_layers(model, int(a.layers), int(a.rank))
    coef = CoefNet()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev).eval()
    coef.to(dev)
    params = [p for m in mods for p in (m.U, m.V)] + list(coef.parameters())
    if a.mode in ("probe", "freeze") and pathlib.Path(OUT).exists():
        blob = torch.load(OUT, map_location=dev)
        for i, m in enumerate(mods):
            m.U.data.copy_(blob["U"][i])
            m.V.data.copy_(blob["V"][i])
        coef.load_state_dict(blob["coef"])
    rows = [json.loads(x) for x in pathlib.Path(DATA).read_text(encoding="utf-8").splitlines()]
    if a.mode == "train":
        model.train()
        opt = torch.optim.AdamW(params, lr=a.lr)
        random.Random(0).shuffle(rows)
        step = 0
        while step < int(a.steps):
            for r in rows:
                z = parse_z(r["messages"][1]["content"]).to(dev)
                c = coef(z)
                for m in mods:
                    m.coef = c
                prompt = tok.apply_chat_template(
                    [
                        {"role": "system", "content": r["messages"][0]["content"]},
                        {"role": "user", "content": INSTRUCTION},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                ans = r["messages"][2]["content"] + (tok.eos_token or "")
                p = tok(prompt, add_special_tokens=False)["input_ids"]
                a_ids = tok(ans, add_special_tokens=False)["input_ids"]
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
        torch.save(
            {
                "U": [m.U.detach().cpu() for m in mods],
                "V": [m.V.detach().cpu() for m in mods],
                "coef": coef.state_dict(),
            },
            OUT,
        )
        print(f"参数写到 {OUT}")
        return 0
    model.eval()
    outs = []
    for r in rows[:10]:
        z = parse_z(r["messages"][1]["content"]).to(dev)
        c = coef(z)
        for m in mods:
            m.coef = c
        text = tok.apply_chat_template(
            [{"role": "user", "content": INSTRUCTION}], tokenize=False, add_generation_prompt=True
        )
        ids = tok(text, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model.generate(
                **ids, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id
            )
        ans = tok.decode(out[0][ids["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        ok, why = verify(readings(z), ans)
        outs.append({"ans": ans, "target": r["messages"][2]["content"], "ok": ok, "why": why})
    for o in outs:
        print("V1:", o["ans"], "｜目标:", o["target"], "｜", "✅" if o["ok"] else f"✗ {o['why']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
