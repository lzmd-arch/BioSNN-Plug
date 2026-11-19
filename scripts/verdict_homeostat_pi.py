"""PI 扫描的判读：**判据在预注册里，这里只算数**

判据（`research/sel/prereg-homeostat-pi.md` §3，写于跑之前）：

- **PI-1** 存在 `K_i` 使带内纪元占比 ≥ 0.5（P-only 的上限是 0.36）
- **PI-2** 该 `K_i` 下末态 `D` 不低于 P-only 的对照
- **PI-3** 三个种子上**都**成立

`sweep_grid.py` 只记末态值，判据要的是**带内纪元占比** ⇒ 从每一格的
`result.json` 的逐纪元 `log` 里算。**带沿用 S2 的 [0.064, 0.096]，不动。**
"""

from __future__ import annotations

import json
import pathlib as _pathlib

ROOT = _pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "sweep_results" / "homeostat_pi"
BAND = (0.064, 0.096)  # law=instrument 可行带（S2）


def cells() -> dict[str, dict[int, dict]]:
    out: dict[str, dict[int, dict]] = {}
    for p in sorted(OUT.glob("homeostat-integral*_s*")):
        rp = p / "result.json"
        if not rp.exists():
            continue
        d = json.loads(rp.read_text(encoding="utf-8"))
        fr = [float(r.get("firing") or 0.0) for r in (d.get("log") or [])]
        if not fr:
            continue
        k = p.name.split("_s")[0].replace("homeostat-integral", "")
        sd = int(p.name.rsplit("_s", 1)[1])
        out.setdefault(k, {})[sd] = {
            "inband": sum(1 for x in fr if BAND[0] <= x <= BAND[1]) / len(fr),
            "D": float(d.get("final_D") or 0.0),
            "firing": float(d.get("final_firing") or 0.0),
            "n": len(fr),
        }
    return out


def main() -> int:
    c = cells()
    ks = sorted(c, key=float)
    lines = [
        "# PI 扫描判读",
        "",
        "判据见 `research/sel/prereg-homeostat-pi.md`（写于跑之前）。带 "
        f"[{BAND[0]}, {BAND[1]}] 沿用 S2，**没有动**。",
        "",
        "| K_i | 种子 | 带内占比 | 末态 D | 末态发放 | 纪元 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    stats: dict[str, tuple[float, float, bool]] = {}
    for k in ks:
        vals = c[k]
        for sd in sorted(vals):
            v = vals[sd]
            lines.append(
                f"| {k} | {sd} | {v['inband']:.2f} | {v['D']:.2f} | {v['firing']:.4f} | {v['n']} |"
            )
        m = sum(v["inband"] for v in vals.values()) / len(vals)
        dd = sum(v["D"] for v in vals.values()) / len(vals)
        allok = all(v["inband"] >= 0.5 for v in vals.values())
        stats[k] = (m, dd, allok)

    base = stats.get("0")
    cand = [k for k in ks if k != "0" and stats[k][0] >= 0.5]
    pi1 = bool(cand)
    best = max(cand, key=lambda k: stats[k][0]) if cand else None
    pi2 = bool(best and base and stats[best][1] >= base[1])
    pi3 = bool(best and stats[best][2])

    lines += [
        "",
        "## 判定",
        "",
        f"- **PI-1（存在 K_i，带内均值 ≥ 0.5）**：{'过，K_i=' + best if pi1 else '**不过**'}",
    ]
    if pi1:
        lines += [
            f"- **PI-2（该 K_i 末态 D 不低于 P-only）**：{'过' if pi2 else '**不过**'}"
            + (f"（{stats[best][1]:.2f} vs {base[1]:.2f}）" if best and base else ""),
            f"- **PI-3（三个种子都成立）**：{'过' if pi3 else '**不过**'}",
        ]
    else:
        # **PI-2/PI-3 是"该 K_i"的条件判据**：没有满足 PI-1 的 K_i 时，
        # 它们没有可判的对象。写成"不过"会把"没得判"说成"判红了"。
        lines += [
            "- **PI-2 / PI-3**：**无对象**——没有满足 PI-1 的 K_i，条件判据无从谈起。",
        ]
    lines += [""]
    if not pi1:
        lines += [
            "> 按预注册 §5：一个标量控制器压不住 32% 宽的带。下一步不是继续加控制项，",
            "> 而是问**带是不是定得太窄**，或者她的动力学是否需要**两个**独立的自稳量。",
            "",
        ]
    (OUT / "VERDICT.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines[-8:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
