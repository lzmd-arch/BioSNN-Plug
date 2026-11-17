"""干脆不坍缩：**信息是在终点，还是在路上**

用户 2026-11-18：
> 「那么在状态空间里干脆不坍缩呢。」

## 为什么这一刀可能解释今晚的一切

我们一直用**终态**（窗口平均）读她 ⇒ 读到的是**吸引子** ⇒ 单吸引子 ⇒ 一个点。

但 `divergence` 已显示：`1e-3` 的扰动长到 **‖Δ‖ = 3.8**。
**轨迹是分得开的，只是终点相同。**

⇒ **她坍缩，是因为我们在终态上读她。** "不坍缩"= 按**轨迹**读。

## 判据

同一批 N 个不同输入，两种读法算 `D`：

- **终态**：窗口内的平均状态（我们一直用的）；
- **轨迹**：16 个时刻的状态拼起来（16 × 1024）。

| 结果 | 含义 |
| :--- | :--- |
| 轨迹 `D` ≫ 终态 `D` | **信息在路径里** ⇒ 不需要多盆地 |
| 两者相当 | 轨迹也没多给 ⇒ 单吸引子的判断成立 |
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts.hist_families import make_family_hist  # noqa: E402
from scripts.m6_pools import build_pools, run_spont  # noqa: E402

OUT = ROOT / "sweep_results" / "no_collapse"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_IN, T, N_SLICE = 40, 512, 16


def edim(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    g = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(g).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


@torch.no_grad()
def collect() -> tuple[torch.Tensor, torch.Tensor]:
    """返回 `(终态集合, 轨迹集合)`，各 N_IN 个样本。"""
    net = build_pools(0, DEV, 4, 0.0, p_long=0.0)
    finals, trajs = [], []
    for i in range(N_IN):
        fam = i % 8
        toks = make_family_hist(fam, 3000 + i, 1024, 8, DEV)
        g = torch.Generator().manual_seed(5000 + i)
        va = torch.randn((toks.shape[0], 1024), generator=g).to(DEV) * 0.2
        _r, snaps, _e = run_spont(
            0,
            0.5,
            0,
            0.7,
            0.02,
            DEV,
            4,
            0.0,
            0.0,
            -1.0,
            hist_in=toks,
            t_spont=T,
            record_len=T,
            net=net,
            v_add=va,
            field_radius=8,
            g_field=0.25,
            g_local=1.0,
            f_target=0.08,
        )
        s = snaps.cpu().mean(0)  # (N, T)
        finals.append(s.mean(1))
        idx = [int((k + 1) * T / N_SLICE) - 1 for k in range(N_SLICE)]
        trajs.append(torch.cat([s[:, j] for j in idx]))
    return torch.stack(finals), torch.stack(trajs)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    fin, tra = collect()
    d_fin, d_tra = edim(fin), edim(tra)
    lines = ["# 干脆不坍缩：信息在终点还是在路上", ""]
    lines.append(
        f"{N_IN} 个不同输入 × {T} 步；轨迹读法取 {N_SLICE} 个时刻拼成 {N_SLICE * fin.shape[1]} 维"
    )
    lines.append("")
    lines.append(f"- **终态 `D`** = **{d_fin:.2f}**")
    lines.append(f"- **轨迹 `D`** = **{d_tra:.2f}**")
    lines.append(f"- 比值 = **{d_tra / max(d_fin, 1e-9):.2f}×**")
    lines.append("")
    if d_tra > 1.5 * d_fin:
        verdict = "**信息在路径里** ⇒ 她不需要多个盆地，**按轨迹读就有字母表**。"
    else:
        verdict = (
            f"**两者相当** ⇒ 轨迹也没多给 ⇒ 单吸引子的判断成立（{d_fin:.2f} vs {d_tra:.2f}）。"
        )
    lines += [f"**判**：{verdict}", ""]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (OUT / "result.json").write_text(
        json.dumps({"d_final": d_fin, "d_traj": d_tra}, ensure_ascii=False, indent=1),
        encoding="utf-8",
        newline="\n",
    )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
