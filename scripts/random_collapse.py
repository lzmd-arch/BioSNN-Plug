"""随机凝聚与展开：**她有没有多个盆地**

用户 2026-11-18：
> 「吸引子的性质，既然稳定拓扑展开总是吸回稳态，那就随机凝聚态和展开。
>   还有，吸引子似乎本身就符合生物对稳定的追求，不是吗。」

## 更正一条我自己的判读

**收缩不是病** —— 静息电位、稳态、记忆、细胞命运都是吸引子，**生物学要的就是吸引子**。
真正的病是**只有一个盆地**：一切都合并成同一处。

## 这一刀

引擎里已有 `v_add`（"输入停止那一刻加的扰动"）。给**一串不同的随机扰动**，看终态：

- **落到不同处** ⇒ **多盆地存在**，随机坍缩可用，字母表有容量；
- **全被吸回同一处** ⇒ **只有一个盆地** ⇒ 必须改结构，参数救不了。

## 读数

- `b0`：把终态按 eps 聚簇，**簇数**；
- `max_share`：最大簇占比；
- 同一个扰动跑两次：**应当逐位相同**（可复现）。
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

OUT = ROOT / "sweep_results" / "random_collapse"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_KICK, T = 48, 512
KICKS = (0.0, 0.05, 0.2, 1.0)


@torch.no_grad()
def end_state(gf: float, gl: float, kick: float, sd: int, salt: int) -> torch.Tensor:
    net = build_pools(sd, DEV, 4, 0.0, p_long=0.0)
    toks = make_family_hist(sd % 8, sd * 809 + 41, 1024, 8, DEV)
    g = torch.Generator().manual_seed(salt)
    va = torch.randn((toks.shape[0], 1024), generator=g).to(DEV) * kick
    r, _s, _e = run_spont(
        sd,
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
        field_radius=12,
        g_field=0.25,
        g_local=2.0,
        f_target=0.08,
    )
    return r.cpu().mean(0)


def clusters(x: torch.Tensor) -> tuple[int, float]:
    """单链聚类：eps = 中位两两距离 × 0.7。**eps 取自数据，不用绝对值。**"""
    p = x / x.norm(dim=1, keepdim=True).clamp(min=1e-24)
    d = torch.cdist(p, p)
    iu = torch.triu_indices(d.shape[0], d.shape[0], offset=1)
    med = float(d[iu].median())
    eps = 0.7 * med
    n = d.shape[0]
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if d[i, j] <= eps:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    lab = [find(i) for i in range(n)]
    from collections import Counter

    c = Counter(lab)
    return len(c), max(c.values()) / n


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# 随机凝聚与展开：她有多个盆地吗", ""]
    lines.append(f"每个扰动强度 {N_KICK} 个随机初值，`t={T}` 步；`eps` = 0.7 × 中位两两距离")
    lines.append("")
    lines.append("| 扰动强度 | 簇数 b0 | 最大簇占比 | 判 |")
    lines.append("| ---: | ---: | ---: | :--- |")
    res = {}
    for kick in KICKS:
        xs = [end_state(0.25, 2.0, kick, 0, 1000 + i) for i in range(N_KICK)]
        stack = torch.stack(xs)
        b0, share = clusters(stack)
        res[str(kick)] = {"b0": b0, "max_share": share}
        tag = "**多盆地**" if b0 >= 4 and share < 0.6 else ("单盆地" if b0 == 1 else "少数盆地")
        lines.append(f"| {kick:.2f} | {b0} | {share:.2f} | {tag} |")
    # 可复现性：同一扰动两次
    a = end_state(0.25, 2.0, 0.2, 0, 777)
    b = end_state(0.25, 2.0, 0.2, 0, 777)
    lines.append("")
    lines.append(f"同一扰动两次是否逐位相同：**{bool(torch.equal(a, b))}**")
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (OUT / "result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
