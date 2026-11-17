"""测她自己的身体：**每个器对哪个读数有影响、方向是什么**

用户 2026-11-18：「我们只有教会她必要且客观的东西，那么她才能决定自己选择如何进化。」

要教她的第一样东西不是答案，是**因果表**：`∂(读数) / ∂(器)`。
它必须是**测出来的**，不是我们猜的——否则就不是客观知识。

## v2：局部斜率，多个工作点

v1 的缺陷有两处，都不是实现 bug，是**测量设计**错了：

1. **只在 `g_local = 2.0` 一个点上测**。而她实际活在 `gl ≈ 1.36`（新表型的群体中位）。
2. **测的是两端差**（`g_local` 的 0.0 → 4.0），不是局部斜率。一个跨 4 倍范围的差
   在响应饱和或换支的地方**可以和局部斜率反号**。

`ANATOMY_D` 只被用来**定方向**（`ANATOMY_D[j] * need > 0`），
所以最承重的量是**符号**，不是幅度。v2 因此直接回答：

> **符号在可达区域里稳不稳？**

若不稳 ⇒ **一张全局表是错的，她必须自己就地测**。这个结论比"表是错的"重要得多：
它把"教她因果表"从"我们量一次、写进代码"变成"她每次自己量"。

## 口径

- 扰动是**器值单位**（0–1 的那一层），不是引擎参数单位：
  `organ_value ± δ` → `ORGAN_MAP` 线性映射 → 引擎参数。
- **一次只动一个器**，其余固定在基点。
- `D` 用 64 样本的 `cross` 口径（与 `integration_sweep` 同口径）。
- 每个基点跑 1 个种子、256 步：**这里要的是符号，不是精确幅度**。
  符号在 256 步内稳不稳，本身也要报（见 §"未测"）。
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
from scripts.silicon_genome import ORGAN_MAP  # noqa: E402

OUT = ROOT / "sweep_results" / "anatomy_local"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

#: **基点**：覆盖她实际能到达的区域，不是我们喜欢的那几个点。
#: 每项是 `(名字, field_radius, g_local, g_field)`。
BASES = (
    ("群体中位", 11, 1.36, 0.27),
    ("近临界带中位", 9, 1.20, 0.25),
    ("低增益", 12, 0.10, 0.27),
    ("高增益", 11, 3.40, 0.27),
    ("宽场", 18, 1.36, 0.27),
    ("窄场", 8, 1.36, 0.27),
)

#: 只测前 4 个器 —— 它们才有 `ORGAN_MAP` 条目（器 4 是端粒，不在动力学里）。
ORGANS = tuple(range(4))
DELTA = 0.15  # law=instrument 扰动的器值步长
STEPS = 256
FAMS = 8
F_TARGET = 0.08  # law=rate 稳态目标（未测量）


def organ_to_engine(j: int, v: float) -> tuple[str, float]:
    """器值 → `(引擎参数名, 参数值)`。与 `engine_params` 逐字同式。"""
    name, lo, hi = ORGAN_MAP[j]
    return name, lo + (hi - lo) * max(0.0, min(1.0, v))


def _params(fr: float, gl: float, gf: float) -> dict[str, float]:
    return {"field_radius": fr, "g_local": gl, "g_field": gf, "p_long": 0.0}


@torch.no_grad()
def measure(base: dict[str, float], override: dict[str, float]) -> dict[str, float]:
    p = {**base, **override}
    net = build_pools(0, DEV, 4, 0.0, p_long=p["p_long"])
    xs = []
    for fam in range(FAMS):
        toks = make_family_hist(fam, 900 + fam * 37, 1024, 8, DEV)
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
            t_spont=STEPS,
            record_len=STEPS,
            net=net,
            field_radius=round(p["field_radius"]),
            g_field=p["g_field"],
            g_local=p["g_local"],
            f_target=F_TARGET,
        )
        xs.append(r.cpu())
    z = torch.cat(xs)
    pn = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    g = pn @ pn.T / pn.shape[0]
    ev = torch.linalg.svdvals(g).clamp(min=0)
    return {
        "D": float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24)),
        "firing": float(z.mean()),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    res: dict = {}
    signs = {j: [] for j in ORGANS}
    for bname, fr, gl, gf in BASES:
        base = _params(fr, gl, gf)
        r0 = measure(base, {})
        print(
            f"\n== 基点 {bname}: fr={fr} gl={gl} gf={gf}  D={r0['D']:.2f} 发放={r0['firing']:.4f}",
            flush=True,
        )
        for j in ORGANS:
            name, lo, hi = ORGAN_MAP[j]
            # 基点该器的当前器值（由引擎参数反推）
            span = hi - lo
            v0 = (base[name] - lo) / span if span else 0.0
            vals = (max(0.0, v0 - DELTA), min(1.0, v0 + DELTA))
            ds = []
            for v in vals:
                n2, pv = organ_to_engine(j, v)
                r = measure(base, {n2: pv})
                ds.append(r["D"])
            d_d = ds[1] - ds[0]
            sign = 0 if abs(d_d) < 0.15 else (1 if d_d > 0 else -1)
            signs[j].append(sign)
            res.setdefault(name, {})[bname] = {
                "v0": round(v0, 3),
                "dD": round(d_d, 3),
                "sign": sign,
                "D_lo": round(ds[0], 3),
                "D_hi": round(ds[1], 3),
            }
            print(
                f"   器 {j} {name:13s} v {vals[0]:.2f}→{vals[1]:.2f}  ΔD {d_d:+.3f}  ⇒ 符号 {sign:+d}",
                flush=True,
            )

    print("\n== 符号稳定性 ==", flush=True)
    lines = [
        "# 解剖：**局部斜率与符号稳定性**",
        "",
        f"扰动 δ={DELTA}（器值单位）、{STEPS} 步、{FAMS} 族。",
        "",
    ]
    lines.append("| 器 | 名称 | " + " | ".join(b[0] for b in BASES) + " | 稳定？ |")
    lines.append("| ---: | :--- | " + " | ".join("---:" for _ in BASES) + " | :--- |")
    unstable = []
    for j in ORGANS:
        name = ORGAN_MAP[j][0]
        cells = []
        for bname, *_ in BASES:
            r = res[name][bname]
            cells.append(f"{r['dD']:+.2f} ({r['sign']:+d})")
        ss = set(signs[j])
        stable = len(ss - {0}) <= 1
        if not stable:
            unstable.append(name)
        lines.append(
            f"| {j} | {name} | " + " | ".join(cells) + f" | {'是' if stable else '**否**'} |"
        )
        print(f"  {name:13s} 符号 {signs[j]} ⇒ {'稳定' if stable else '**不稳定**'}", flush=True)

    lines += [
        "",
        "## 判读",
        "",
        f"- **符号不稳定的器**：{('、'.join(unstable)) if unstable else '无'}",
        "",
        "### 未测（写清楚）",
        "",
        "1. **256 步够不够**：本测量只要符号，但符号本身可能还没离开瞬态。未与 512/2048 步对照。",
        "2. **`p_long` 未扫**：基点全部 `p_long=0`，而她的 `p_long` 中位是 0.089。",
        "3. **单个种子**：符号是跨 8 个输入族的 `D`，不是跨种子。种子方差未测。",
        "4. **只测了器 0–3**：器 4（端粒）不在动力学里，器 5–21 走另一条接口（界/基/速率），"
        "本脚本不覆盖。",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (OUT / "result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    print(f"\n不稳定: {unstable or '无'}")
    print("写到", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
