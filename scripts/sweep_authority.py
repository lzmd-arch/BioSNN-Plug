"""控制权在哪里：**执行器权限扫描**（AU-1/2/3）

判据写在 `research/sel/prereg-authority-v1.md`，**跑之前**。

开环：关掉恒温器、关掉自我改写，只改一个器值，看她 30 纪元里发放与 `D` 怎么响应。
若任何一个档位都推不动发放进带，**问题就不在控制律**。
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import subprocess
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.silicon_genome import engine_params, nudge_organ  # noqa: E402

LIFE = ROOT / "scripts" / "life_run.py"
OUT = ROOT / "sweep_results" / "authority_v1"
BAND = (0.064, 0.096)  # law=instrument 可行带（S2）
SEEDS = (119, 2072, 1423)
EPOCHS = 30
NAMES = {1: "g_field", 2: "g_local"}
TARGETS = {1: [0.03, 0.07, 0.113, 0.16, 0.20], 2: [0.99, 1.98, 2.97, 3.97]}


def build_level(seg: str, organ: int, target: float) -> tuple[str, float]:
    """用 `nudge_organ` 走到最接近目标值的档位。返回 `(段, 实际值)`。"""
    name = NAMES[organ]
    cur = float(engine_params(seg)[name])
    best = (seg, cur)
    up = target >= cur
    s = seg
    for i in range(1, 200):
        s2, ok = nudge_organ(s, organ, up, seed=9000 + i)
        if not ok:
            break
        s = s2
        v = float(engine_params(s)[name])
        if abs(v - target) < abs(best[1] - target):
            best = (s, v)
        if (up and v >= target) or ((not up) and v <= target):
            break
    return best


def one(seg: str, organ: int, lvl: float, sd: int) -> dict | None:
    work = OUT / f"{NAMES[organ]}{lvl:g}_s{sd}"
    work.mkdir(parents=True, exist_ok=True)
    gp = work / "genome.json"
    gp.write_text(
        json.dumps({"sig": seg, "kind": "authority-probe"}, ensure_ascii=False),
        encoding="utf-8",
        newline="\n",
    )
    cmd = [
        sys.executable,
        "-u",
        str(LIFE),
        "--epochs",
        str(EPOCHS),
        "--net-seed",
        str(sd),
        "--inherit",
        str(gp),
        "--self-edit",
        "0",
        "--selfmodel",
        "1",
        "--gain-form",
        "tanh",
        "--homeostat",
        "0",
        "--no-archive",
        "--out",
        str(work),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    rp = work / "result.json"
    if not rp.exists():
        print(f"  {NAMES[organ]}={lvl:g} seed {sd} **失败** {p.stderr[-160:]}", flush=True)
        return None
    d = json.loads(rp.read_text(encoding="utf-8"))
    lg = d.get("log") or []
    fr = [float(r.get("firing") or 0.0) for r in lg]
    dd = [float(r.get("D") or 0.0) for r in lg]
    if not fr:
        return None
    return {
        "organ": NAMES[organ],
        "level": round(lvl, 4),
        "seed": sd,
        "inband": sum(1 for x in fr if BAND[0] <= x <= BAND[1]) / len(fr),
        "firing": sum(fr) / len(fr),
        "D": sum(dd) / len(dd),
    }


def spearman(xs: list[float], ys: list[float]) -> float:
    """秩相关（不引 scipy）。"""

    def ranks(v: list[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(order):
            r[i] = float(pos)
        return r

    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    return num / (dx * dy) if dx and dy else 0.0


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--genome", required=True, help="起点基因组（出生档案 json，含 sig）")
    ap.add_argument("--organ", type=int, default=1, choices=(1, 2))
    a = ap.parse_args()
    base = json.loads(_pathlib.Path(a.genome).read_text(encoding="utf-8"))
    seg0 = base["sig"]
    OUT.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    levels: list[tuple[float, str]] = []
    for tgt in TARGETS[a.organ]:
        seg, got = build_level(seg0, a.organ, tgt)
        levels.append((got, seg))
        print(f"档位 {NAMES[a.organ]} 目标 {tgt:g} → 实际 {got:g}", flush=True)
        for sd in SEEDS:
            r = one(seg, a.organ, got, sd)
            if r is None:
                continue
            rows.append(r)
            print(
                f"  {r['firing']:.4f} 放  D {r['D']:.2f}  带内 {r['inband']:.2f}  (seed {sd})",
                flush=True,
            )

    by_lvl: dict[float, list[dict]] = {}
    for r in rows:
        by_lvl.setdefault(r["level"], []).append(r)
    lv = sorted(by_lvl)
    allok = [k for k in lv if all(x["inband"] >= 0.5 for x in by_lvl[k])]
    base_level = (
        min(lv, key=lambda k: abs(k - 0.113))
        if a.organ == 1
        else min(lv, key=lambda k: abs(k - 1.98))
    )
    base_D = sum(x["D"] for x in by_lvl.get(base_level, [])) / max(
        1, len(by_lvl.get(base_level, []))
    )
    best = max(allok, key=lambda k: sum(x["D"] for x in by_lvl[k])) if allok else None
    au1 = bool(allok)
    au2 = bool(
        best is not None
        and base_D > 0
        and sum(x["D"] for x in by_lvl[best]) / len(by_lvl[best]) >= base_D
    )
    rhos = []
    for sd in SEEDS:
        xs = [k for k in lv if any(x["seed"] == sd for x in by_lvl[k])]
        ys = [next(x["firing"] for x in by_lvl[k] if x["seed"] == sd) for k in xs]
        if len(xs) >= 3:
            rhos.append(spearman(xs, ys))
    au3 = bool(rhos and all(abs(r) >= 0.9 for r in rhos))

    lines = [
        f"# 执行器权限：`{NAMES[a.organ]}`",
        "",
        "判据见 `research/sel/prereg-authority-v1.md`（写于跑之前）。",
        "",
        f"| {NAMES[a.organ]} | 种子 | 带内 | 平均发放 | 平均 D |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['level']:g} | {r['seed']} | {r['inband']:.2f} | {r['firing']:.4f} | {r['D']:.2f} |"
        )
    lines += [
        "",
        "## 判定",
        "",
        f"- **AU-1（存在一档，三种子带内都 ≥ 0.5）**："
        f"{'过，档位 ' + format(best, 'g') if au1 else '**不过**'}",
        f"- **AU-2（该档 D 不低于起点档）**：{'过' if au2 else '**不过或无可判对象**'}",
        f"- **AU-3（发放对档位单调，ρ ≥ 0.9）**："
        f"{'过' if au3 else '**不过**'}（ρ = {[round(x, 2) for x in rhos]}）",
        "",
        (
            "> **执行器没有权限**：换控制律不会有用。下一步是把工作点从响应峰上挪开（基因组区间），"
            "或者承认发放不可控。"
            if not (au1 and au2 and au3)
            else "> 执行器有权限：值得为它设计控制器（但要先解决纪元级噪声的判据问题）。"
        ),
    ]
    (OUT / f"README-{NAMES[a.organ]}.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )
    print("\n".join(lines[-7:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
