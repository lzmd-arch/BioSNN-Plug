"""双向环的台架：**宿主的话回流成她的输入电流**（感染第 III 层）。

每个纪元：
1. 她的网络跑一遍（`run_spont`），得到 D 与发放 → 组成读数 z；
2. 宿主（V1 改写过权重的 0.5B）读这句指令，取**最后隐状态** h；
3. `h` 经固定随机投影变成 N 维电流，乘 g 加进她**下一纪元**的输入。

判据 **U-3**：D 在 [1.0, 3.0]、发放在 [0.005, 0.35]；g 从 0 加到"她开始塌"的临界值。

用法：python scripts/loop_bench.py --epochs 20
"""

from __future__ import annotations

import json
import pathlib
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import scripts.infect_v1 as v1
from scripts.m6_pools import N, build_pools, run_spont
from scripts.m7_history import T_HIST


def eff(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    g = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(g).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--gs", default="0,0.02,0.05,0.1")
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--redraw", type=int, default=0, help="1 = 每纪元重抽投影（打破环的不动点）")
    ap.add_argument("--duty", type=int, default=1, help="每 K 个纪元回流一次（1=每纪元；稀疏门控）")
    ap.add_argument(
        "--zero-mean",
        type=int,
        default=0,
        help="1 = 回流只保留**差分**（减去全神经元的均值）；塌缩若是共模驱动造成的，这一项应当救回来",
    )
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # ---- 她的网络 ----
    net = build_pools(a.seed, dev, 4, 0.0)
    g_hist = torch.Generator().manual_seed(a.seed + 11)
    hist = torch.randint(0, 8, (8, T_HIST), generator=g_hist).to(dev)
    # ---- 宿主 ----
    tok = AutoTokenizer.from_pretrained(v1.BASE)
    host = AutoModelForCausalLM.from_pretrained(v1.BASE, dtype=torch.bfloat16)
    for prm in host.parameters():
        prm.requires_grad_(False)
    mods = v1.patch_last_layers(host, 12, 16)
    host.to(dev).eval()
    blob = torch.load(v1.OUT, map_location=dev)
    for i, m in enumerate(mods):
        m.U.data.copy_(blob["U"][i])
        m.V.data.copy_(blob["V"][i])
    coef = v1.CoefNet().to(dev)
    coef.load_state_dict(blob["coef"])
    proj = torch.randn(host.config.hidden_size, N, generator=torch.Generator().manual_seed(7))
    proj = (proj / proj.norm(dim=0, keepdim=True).clamp(min=1e-9) * 2.0).to(dev)

    def host_hidden(z: torch.Tensor) -> torch.Tensor:
        c = coef(z.unsqueeze(0))
        for m in mods:
            m.coef = c
        text = tok.apply_chat_template(
            [{"role": "user", "content": v1.INSTRUCTION}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tok(text, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = host(**ids, output_hidden_states=True)
        return out.hidden_states[-1][0, -1].float()

    rows = []
    for g in [float(x) for x in a.gs.split(",")]:
        fb = torch.zeros(N, device=dev)
        v = None
        for ep in range(int(a.epochs)):
            r, _snaps, _e, v_new = run_spont(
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
                cur_add=fb,
            )
            v = v_new  # **跨纪元带膜态**：这就是"她是一条轨迹"
            d_val = eff(r)
            fire = float(r.mean())
            z = torch.tensor([max(d_val, 0.0) / 3.0, min(fire / 0.2, 1.0), 1.0, 1.0], device=dev)
            h = host_hidden(z)
            if int(a.redraw) > 0:
                proj = torch.randn(
                    host.config.hidden_size,
                    N,
                    generator=torch.Generator().manual_seed(a.seed * 1000 + ep),
                ).to(dev)
                proj = proj / proj.norm(dim=0, keepdim=True).clamp(min=1e-9) * 2.0
            # **稀疏门控**：只在 ep % duty == 0 的纪元回流，其余纪元回流为 0
            if int(a.duty) > 1 and (ep % int(a.duty)) != 0:
                fb = torch.zeros(N, device=dev)
            else:
                fb = g * (proj.T @ h)
            if int(a.zero_mean) > 0:
                fb = fb - fb.mean()
            fb = fb.clamp(-5.0, 5.0)
            rows.append({"g": g, "epoch": ep, "D": round(d_val, 4), "firing": round(fire, 5)})
            if ep % 5 == 0 or ep == int(a.epochs) - 1:
                print(f"g={g:>5} ep={ep:>2}  D={d_val:.3f}  发放={fire:.4f}")
    out = pathlib.Path("sweep_results/mouth/loop_bench.json")
    out.write_text(
        json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
