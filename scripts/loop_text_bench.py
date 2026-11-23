"""双向环·**文本通道**：宿主按她的状态说一句，这句话作为 token 进她下一纪元的输入。

与 `loop_bench.py`（隐状态→电流）的区别：**不碰膜电位的加性偏置**，只改她"看见的字"。
判据：U-3（D/发放在带内）+ 影响（环臂与固定句对照，同种子、轨迹是否可分）。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from scripts.m6_pools import build_pools, run_spont
from scripts.m7_history import T_HIST

BASE = "D:/AxoData/models/hf/Qwen2.5-0.5B-Instruct"
LORA = "sweep_results/mouth/lora_n_20261125"
GLOSSARY = (
    "下面是你身体的读数，只能使用它们说话：\n"
    "D=活动维度（1 表示几乎只有一个状态，越大越丰富）；发放=活动强度；能量=体力；端粒=寿命余量。"
)


def eff(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    g = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(g).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--k", type=int, default=16, help="宿主最多生成多少个 token")
    ap.add_argument(
        "--fill", type=int, default=0, help="把这句话铺满多少个输入 token（0=只覆盖原长）"
    )
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(BASE)
    host = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
    host = PeftModel.from_pretrained(host, LORA).to(dev).eval()
    net = build_pools(a.seed, dev, 4, 0.0)

    def host_say(readings: str) -> list[int]:
        msgs = [
            {"role": "system", "content": GLOSSARY},
            {"role": "user", "content": f"读数：{readings}\n用一句话说说你现在的状态。"},
        ]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = host.generate(
                **ids, max_new_tokens=a.k, do_sample=False, pad_token_id=tok.eos_token_id
            )
        toks = out[0][ids["input_ids"].shape[1] :].tolist()
        chars = tok.decode(toks, skip_special_tokens=True)
        return [ord(c) % 64 for c in chars][: a.k]

    rows = []
    for arm in ("loop", "fixed"):
        g_hist = torch.Generator().manual_seed(a.seed + 11)
        hist = torch.randint(0, 8, (8, T_HIST), generator=g_hist).to(dev)
        v = None
        for ep in range(int(a.epochs)):
            r, _s, _e, v = run_spont(
                a.seed,
                0.5,
                0,
                1.0,
                0.02,
                dev,
                4,
                t_hist=T_HIST,
                t_spont=64,
                record_len=64,
                hist_in=hist,
                net=net,
                theta=0.5,
                g_local=0.3083,
                g_field=0.2524,
                field_radius=7.68,
                inh_frac=0.0,
                hetero_tau=0.0,
                stdp=0.0,
                field_modes=1,
                field_mode_gain=1.0,
                slow_frac=0.0,
                eta_gain=-1.0,
                v0=v,
                return_state=True,
            )
            d_val, fire = eff(r), float(r.mean())
            readings = f"D={d_val:.2f}，发放={fire:.4f}，能量=1.00，端粒=1.00"
            said = host_say(
                readings if arm == "loop" else "D=1.50，发放=0.0200，能量=1.00，端粒=1.00"
            )
            if said:
                # **铺满一段**（而不是只覆盖尾巴那几个 token）：她能"读到"的量由这里决定
                span = max(len(said), int(getattr(a, "fill", 0)))
                ids = torch.tensor((said * (span // len(said) + 1))[:span], device=dev)
                hist = hist.clone()
                hist[:, -len(ids) :] = ids.unsqueeze(0).expand(hist.shape[0], -1)
            rows.append(
                {
                    "arm": arm,
                    "epoch": ep,
                    "D": round(d_val, 4),
                    "firing": round(fire, 5),
                    "said": len(said),
                }
            )
            if ep % 5 == 0 or ep == int(a.epochs) - 1:
                print(f"{arm:<6} ep={ep:>2}  D={d_val:.3f}  发放={fire:.4f}")
    out = pathlib.Path("sweep_results/mouth/loop_text_bench.json")
    out.write_text(
        json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    # 影响：两臂轨迹的差
    loop = [r for r in rows if r["arm"] == "loop"]
    fixed = [r for r in rows if r["arm"] == "fixed"]
    dd = [abs(x["D"] - y["D"]) for x, y in zip(loop, fixed, strict=True)]
    df = [abs(x["firing"] - y["firing"]) for x, y in zip(loop, fixed, strict=True)]
    print(
        f"轨迹差：ΔD 最大 {max(dd):.4f} 中位 {sorted(dd)[len(dd) // 2]:.4f}；Δ发放 最大 {max(df):.5f}"
    )
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
