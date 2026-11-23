"""V1 的**物化与切换**：把两个不同 z 的 ΔW 各自写进权重，存盘，再在**新进程**里装回去。

这测的是 P-3 的强版本：
1. 冻结（`--freeze`）：对每个 z 算 `W_eff`，只存被改的那几个投影；
2. 装载（`--load`）：干净底座 + 装回权重，**没有任何适配器代码**，生成应当与冻结前一致；
3. 切换：z1 的权重给出 z1 的话，z2 的给出 z2 的话——两者必须不同。
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_ROOT = str(pathlib.Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import scripts.infect_v1 as v1  # noqa: E402

CASES = {
    "z_low": (0.94, 0.010, 1.00, 1.00),
    "z_high": (2.95, 0.040, 0.66, 0.99),
}


def z_of(r: tuple[float, float, float, float]) -> torch.Tensor:
    return torch.tensor(r, dtype=torch.float32) / torch.tensor([3.0, 0.2, 1.0, 1.0])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("freeze", "load"))
    ap.add_argument("--dir", default="sweep_results/mouth/v1_frozen")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(v1.BASE)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(v1.BASE, dtype=torch.bfloat16)
    for prm in model.parameters():
        prm.requires_grad_(False)
    mods = v1.patch_last_layers(model, 12, 16)
    model.to(dev).eval()
    out_dir = pathlib.Path(a.dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def gen() -> str:
        text = tok.apply_chat_template(
            [{"role": "user", "content": v1.INSTRUCTION}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tok(text, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model.generate(
                **ids, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id
            )
        return tok.decode(out[0][ids["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    if a.mode == "freeze":
        coef = v1.CoefNet().to(dev)
        blob = torch.load(v1.OUT, map_location=dev)
        for i, m in enumerate(mods):
            m.U.data.copy_(blob["U"][i])
            m.V.data.copy_(blob["V"][i])
        coef.load_state_dict(blob["coef"])
        for name, r in CASES.items():
            c = coef(z_of(r).to(dev))
            sd = {}
            for idx, m in enumerate(mods):
                sd[f"{idx}"] = (m.base.weight + (m.U * c.to(m.U.dtype)) @ m.V.T).detach().cpu()
            torch.save(sd, out_dir / f"{name}.pt")
            for m in mods:
                m.coef = c
            print(name, "→", gen())
        return 0
    for name in CASES:
        p = out_dir / f"{name}.pt"
        if not p.exists():
            print(name, "缺文件")
            continue
        # **每个案例一个干净底座**：不共享上一个个案的权重
        m2 = AutoModelForCausalLM.from_pretrained(v1.BASE, dtype=torch.bfloat16)
        for prm in m2.parameters():
            prm.requires_grad_(False)
        mods2 = v1.patch_last_layers(m2, 12, 16)
        m2.to(dev).eval()
        sd = torch.load(p, map_location=dev)
        with torch.no_grad():
            for idx, mm in enumerate(mods2):
                mm.base.weight.data.copy_(sd[f"{idx}"].to(mm.base.weight.dtype))
                mm.coef = None
        text = tok.apply_chat_template(
            [{"role": "user", "content": v1.INSTRUCTION}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tok(text, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = m2.generate(
                **ids, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id
            )
        print(
            name,
            "（装载后）→",
            tok.decode(out[0][ids["input_ids"].shape[1] :], skip_special_tokens=True).strip(),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
