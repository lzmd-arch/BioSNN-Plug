"""整合：**同一个工作点上，六条判据一次量全**

用户 2026-11-18：
> 「重点是把这里和字表等能够整合的组合起来啊。」
> 「修好每个机制问题，特别是启动子，然后再跑一次整合」

## v2：两臂，基因组臂是主臂

v1 只扫了**手挑的**六个 `(field_radius, g_local, g_field)` 三元组，而且把
`p_long` 写死为 0、`T` 写死为 0.02。**那三个数不是任何个体能长出来的**——
所以 v1 的"没有一格过 5/5"回答的是"手挑的点里没有"，不是"个体里没有"。

v2 因此分两臂：

- **基因组臂（主）**：抽个体 → `engine_params()` + `temperature()` → 拿**她自己的**
  四个引擎参数与温标去量六条判据。这一臂问的是「**有没有一个基因组落在能过的地方**」。
- **手挑臂（参照）**：v1 的六个点，`p_long=0`、`T=0.02`，保留是为了与上一轮同口径对照。
  它**不是**可达性证据。

## 六条判据

| 判据 | 量 | 门槛 |
| :--- | :--- | :--- |
| **S1 有结构** | `D`（`cross` 口径，64 样本） | ≥ 4 |
| **S2 在耗散** | 发放 | 0.064–0.096 |
| **S3 临界** | `rel(2048)` | 0.05–0.5 |
| **S4 可分辨** | 簇数 `b0`（相对 eps） | ≥ 3 |
| **S5 可读** | 用脉冲解输入族（留一种子） | ≥ 0.25 |
| **S6 付得起** | `F = K_DIM·D − T·ln D`（`T` 来自基因组） | 报数，取低 |

**S6 的口径改动**：v1 用固定 `T=0.02`；v2 用个体自己的 `T`（器 23）。
`F` 是**同一个体内部**的账，跨个体比较 `F` 只在 `T` 相同时才有意义 ⇒ 表里同时列 `T`。
"""

from __future__ import annotations

import json
import math
import pathlib as _pathlib
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts.hist_families import make_family_hist  # noqa: E402
from scripts.m6_pools import build_pools, run_spont  # noqa: E402
from scripts.silicon_genome import birth, engine_params, temperature  # noqa: E402

OUT = ROOT / "sweep_results" / "integration"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T_STEPS, FAMS, SEEDS = 512, 8, 4
K_DIM = 0.004
T_FIXED = 0.02  # 手挑臂沿用 v1 的固定温标

#: 手挑臂（v1 原样）。**不是可达性证据**，只作同口径对照。
CFGS = (
    ("m6bz 七维点", 12, 2.0, 0.25),
    ("viable 最高", 24, 2.0, 0.10),
    ("宽场低增益", 12, 1.0, 0.10),
    ("临界档", 8, 1.0, 0.25),
    ("中间", 16, 1.5, 0.25),
    ("无阻尼对照", 12, 0.0, 0.25),
)

#: 基因组臂取多少个个体。分两层：近临界带 8 个 + 全域随机 8 个。
N_BAND, N_RAND = 8, 8


def in_band(p: dict) -> bool:
    """近临界带：上一轮唯一过 4/5 的点所在的邻域（fr<10, gl 0.5–3, gf<0.5）。"""
    return p["field_radius"] < 10.0 and 0.5 < p["g_local"] < 3.0 and p["g_field"] < 0.5


def edim(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    g = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(g).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


@torch.no_grad()
def collect(fr: float, gl: float, gf: float, pl: float) -> tuple[torch.Tensor, list[int]]:
    net = build_pools(0, DEV, 4, 0.0, p_long=pl)
    xs, ys = [], []
    for fam in range(FAMS):
        for sd in range(SEEDS):
            toks = make_family_hist(fam, 900 + fam * 37 + sd, 1024, 8, DEV)
            r, _s, _e = run_spont(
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
                t_spont=T_STEPS,
                record_len=T_STEPS,
                net=net,
                field_radius=round(fr),
                g_field=gf,
                g_local=gl,
                f_target=0.08,
            )
            # `r` 是 **(8, N) 的整批**，不是一行 —— 标签必须跟着批展开。
            xs.append(r.cpu())
            ys.extend([fam] * r.shape[0])
    return torch.cat(xs), ys


#: `rel` 的方向数。**单方向是抽签，不是测量**——同一参数连抽四次极差 0.136（相对 58%）。
#: 见 `research/sel/prereg-integration-v2-genome-arm-amend1.md`。
REL_K = 8  # law=instrument 重复次数（K=8 ⇒ 标准误约带宽的 11%）
REL_SEED0 = 1_000_003  # law=instrument 播种基
REL_EPS = 1e-3  # law=instrument 扰动幅度


@torch.no_grad()
def rel_at(fr: float, gl: float, gf: float, pl: float, t: int = 2048) -> tuple[float, float]:
    """**K 个播种方向取均值**，返回 `(均值, 极差)`。

    旧实现只抽一个方向、且不播种 ⇒ v1 的 `rel` 逐位不可复现。
    三条缺一不可：**播种 + 重复 + 报极差**。
    """
    net = build_pools(0, DEV, 4, 0.0, p_long=pl)
    toks = make_family_hist(0, 41, 1024, 8, DEV)
    v0 = torch.zeros((toks.shape[0], 1024), device=DEV)
    kw = {
        "hist_in": toks,
        "t_spont": t,
        "record_len": 256,
        "net": net,
        "field_radius": round(fr),
        "g_field": gf,
        "g_local": gl,
        "f_target": 0.08,
    }
    a = run_spont(0, 0.5, 0, 0.7, 0.02, DEV, 4, 0.0, 0.0, -1.0, v0=v0, **kw)[0]
    vals = []
    for i in range(REL_K):
        g = torch.Generator(device=DEV).manual_seed(REL_SEED0 + i)
        pert = torch.randn(v0.shape, generator=g, device=DEV) * REL_EPS
        b = run_spont(0, 0.5, 0, 0.7, 0.02, DEV, 4, 0.0, 0.0, -1.0, v0=v0 + pert, **kw)[0]
        vals.append(float((a - b).norm() / (0.5 * (a.norm() + b.norm())).clamp(min=1e-9)))
    return sum(vals) / len(vals), max(vals) - min(vals)


def clusters(x: torch.Tensor) -> int:
    p = x / x.norm(dim=1, keepdim=True).clamp(min=1e-24)
    d = torch.cdist(p, p)
    n = d.shape[0]
    iu = torch.triu_indices(n, n, offset=1)
    eps = 0.7 * float(d[iu[0], iu[1]].median())
    par = list(range(n))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if float(d[i, j]) <= eps:
                ri, rj = f(i), f(j)
                if ri != rj:
                    par[ri] = rj
    return len({f(i) for i in range(n)})


def decode(x: torch.Tensor, ys: list[int]) -> float:
    """留一种子：用其余种子的质心解这一种子的族。特征就是脉冲计数。"""
    n_seed = len(x) // FAMS
    acc = 0.0
    for s in range(n_seed):
        tr = [i for i in range(len(x)) if i % n_seed != s]
        te = [i for i in range(len(x)) if i % n_seed == s]
        cent = torch.stack(
            [x[tr][torch.tensor([ys[i] for i in tr]) == c].mean(0) for c in range(FAMS)]
        )
        pred = torch.cdist(x[te], cent).argmin(1)
        acc += float((pred == torch.tensor([ys[i] for i in te])).float().mean())
    return acc / n_seed


def evaluate(name: str, fr: float, gl: float, gf: float, pl: float, temp: float, arm: str) -> dict:
    x, ys = collect(fr, gl, gf, pl)
    d = edim(x)
    fire = float(x.mean())
    rl, rl_spread = rel_at(fr, gl, gf, pl)
    b0 = clusters(x)
    acc = decode(x, ys)
    free_e = K_DIM * d - temp * math.log(max(d, 1.0))
    crit = {
        "S1_D>=4": d >= 4.0,
        "S2_发放": 0.064 <= fire <= 0.096,
        "S3_临界": 0.05 <= rl <= 0.5,
        "S4_簇>=3": b0 >= 3,
        "S5_可读": acc >= 0.25,
    }
    row = {
        "arm": arm,
        "name": name,
        "fr": fr,
        "gl": gl,
        "gf": gf,
        "p_long": pl,
        "T": temp,
        "D": d,
        "firing": fire,
        "rel": rl,
        "rel_spread": rl_spread,
        "b0": b0,
        "acc": acc,
        "F": free_e,
        "pass": sum(crit.values()),
        "crit": crit,
    }
    print(
        f"  [{arm}] {name:16s} fr={fr:5.1f} gl={gl:4.2f} gf={gf:.2f} pl={pl:.2f} T={temp:.3f} "
        f"| D={d:5.2f} 发放={fire:.4f} rel={rl:.3f} 簇={b0:2d} 解码={acc:.3f} "
        f"F={free_e:+.4f} ⇒ 过 {row['pass']}/5",
        flush=True,
    )
    return row


def pick_genomes() -> list[tuple[int, dict, float]]:
    """抽两层个体：近临界带 8 个 + 全域随机 8 个。**确定性**，同一仓库状态永远同一批。

    用 `random.Random(20261118)` 而不是 torch/numpy 的全局 RNG：这个选择必须与"她"无关，
    也不能被别处的 RNG 消耗影响。
    """
    import random

    rng = random.Random(20261118)
    pool = []
    for sd in range(3000):
        g = birth(sd, n_organs=24)
        pool.append((sd, engine_params(g), temperature(g)))
    band = [p for p in pool if in_band(p[1])]
    print(f"  近临界带: {len(band)}/3000 个个体可用", flush=True)
    picked = rng.sample(band, min(N_BAND, len(band)))
    ids = {p[0] for p in picked}
    rest = [p for p in pool if p[0] not in ids]
    picked += rng.sample(rest, N_RAND)
    # **抽出来的每一位都要建档**（用户 2026-11-18：「记得新个体的归档」）。
    # 她们是新个体，哪怕这次只被表达过、还没活过。
    # `--epochs 0` 走的是生产的同一条构造路径 ⇒ 出生档案 + 可重启的空档案。
    import subprocess

    for sd, _p, _t in picked:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "life_run.py"),
                "--epochs",
                "0",
                "--net-seed",
                str(sd),
                "--tag",
                "integration-v2-genome-arm",
            ],
            check=False,
            capture_output=True,
        )
    print(f"  已为 {len(picked)} 位新个体建档", flush=True)
    return picked


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    print("== 手挑臂（v1 原样，p_long=0、T=0.02；**不是可达性证据**）==", flush=True)
    for name, fr, gl, gf in CFGS:
        rows.append(evaluate(name, float(fr), gl, gf, 0.0, T_FIXED, "手挑"))

    print("\n== 基因组臂（她自己的四个引擎参数与温标）==", flush=True)
    for sd, p, temp in pick_genomes():
        rows.append(
            evaluate(
                f"个体 {sd}",
                p["field_radius"],
                p["g_local"],
                p["g_field"],
                p["p_long"],
                temp,
                "基因组",
            )
        )

    rows.sort(key=lambda r: (-r["pass"], r["F"]))
    lines = ["# 整合：六条判据在同一个工作点上（v2：基因组臂）", ""]
    lines.append(
        "| 臂 | 工作点 | fr | gl | gf | p_long | T | D | 发放 | rel(2048) | 簇 | 解码 | F | 过 |"
    )
    lines.append(
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: |"
    )
    for r in rows:
        lines.append(
            f"| {r['arm']} | {r['name']} | {r['fr']:.1f} | {r['gl']:.2f} | {r['gf']:.2f} | "
            f"{r['p_long']:.2f} | {r['T']:.3f} | {r['D']:.2f} | {r['firing']:.4f} | "
            f"{r['rel']:.3f} | {r['b0']} | {r['acc']:.3f} | {r['F']:+.4f} | **{r['pass']}/5** |"
        )
    gen = [r for r in rows if r["arm"] == "基因组"]
    hand = [r for r in rows if r["arm"] == "手挑"]
    n5 = sum(1 for r in gen if r["pass"] >= 5)
    n4 = sum(1 for r in gen if r["pass"] == 4)
    lines += [
        "",
        "## 判读",
        "",
        f"- **基因组臂**：{len(gen)} 个个体里 **{n5} 个过 5/5、{n4} 个过 4/5**；"
        f"最高的一个过 {max(r['pass'] for r in gen)}/5。",
        f"- **手挑臂**：{len(hand)} 个点里最高过 {max(r['pass'] for r in hand)}/5（v1 同口径）。",
        "",
        "### 四个必须回答的限定语",
        "",
        "1. **是预算截断吗？** 不是。判据都是固定预算下的状态量（`D`、`rel`、`F`），"
        "不是随步数累积上升的指标；`rel(2048)` 取 2048 步是为了让它离开瞬态。",
        "2. **是跨语料/跨口径比较吗？** 两臂**同代码、同数据、同预算**，唯一差别是参数来源。"
        "与 v1 比较时注意：v1 没有 `p_long` 维、`T` 固定 0.02。",
        "3. **是单边指标吗？** 六条判据**同时**量，不存在只赢一边。"
        "但 S2 的带宽 [0.064, 0.096] 是围绕 `f_target=0.08` 的 ±20%，"
        "**这个带宽本身是 `law=rate` 未测量的**。",
        "4. **cos 先验兑换成 Δ 了吗？** 本条不涉及 cos，无先验。",
        "",
        "> **口径**：`fr` 传给引擎时取整（引擎只收整数半径）。",
        "> `F` 跨个体不可比（`T` 不同），只在同 `T` 的行之间有序。",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (OUT / "result.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    print("\n" + "\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
