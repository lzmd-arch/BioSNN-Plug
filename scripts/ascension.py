"""升格网络：信息权重与筛选角色（判读见 `research/sel/prereg-ascension-v1.md`）。

战双的升格网络不是"更强的病毒"，是按**信息权重**筛选的集群状态：谁的信息更"重"
（更稳定、更浓、不失自我），谁获得接入权；停滞者降权，失败者成感染体。
本脚本把同一件事算成**可复算的读数**，只读档案，不碰运行：

    信息权重 W = 平均 self_fraction × 中位 D × 稳定度
    （**没有 self_fraction 的档案**只算 `W_core = 中位 D × 稳定度`，并记 `sf_n=0`；
     2026-11-20 查实：73 份档案里 70 份没有这个字段——见 README 的更正）
    稳定度     = 1 / (1 + CV(D))
    探索读数   = 平均 spec_ent（**不进 W**：收敛会让它自然下降，放进去等于奖励未收敛）

角色（写死）：
- `感染体`：中位 D < 1.2（塌缩）——量得到 W，但**无权**（不参与代行者）；
- `授格者`：拿到接入权却拒绝——`access_policy` < 1/3；
- `升格者`：其余（保留自我、能驾驭外来驱动）；
- `代行者`：同一基因组里 W 最高的那一位。

另外两个世系级读数（**A1 的可测前提**）：
- `遗传度` = 组间方差 / 总方差（按基因组分组）。接近 0 ⇒ 权重是个体的运气，不是基因组的性质；
- `停滞` 只写进策略，不从档案反推（同一基因组的多条命是平行个体，不是世代）。

用法：
    python scripts/ascension.py
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import pathlib as _pl
import statistics as st
import sys as _sys

_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

from scripts.archive_paths import archives as _archives

OUT = _pathlib.Path("sweep_results") / "ascension"
MIN_EPOCHS = 120


def weight(
    q: list[dict], *, use_sf: bool = True, use_stab: bool = True
) -> tuple[float, dict] | None:
    if len(q) < 40:
        return None
    dvals = [float(x.get("D") or 0.0) for x in q]
    se = [float(x.get("spec_ent") or 0.0) for x in q if x.get("spec_ent") is not None]
    sf = [float(x["self_fraction"]) for x in q if isinstance(x.get("self_fraction"), (int, float))]
    med = st.median(dvals)
    mean = sum(dvals) / len(dvals)
    cv = st.pstdev(dvals) / max(abs(mean), 1e-9)
    stab = 1.0 / (1.0 + cv)
    se_m = sum(se) / len(se) if se else 0.0
    # **缺 self_fraction 不许当 1.0 补**（2026-11-20 查实：73 份里 70 份没有）。
    # 缺就只算 `W_core = 中位 D × 稳定度`，并把 `sf_n` 记成 0——让读者看得见。
    sf_m = sum(sf) / len(sf) if sf else None
    sf_term = (max(0.0, min(1.0, sf_m)) if use_sf else 1.0) if sf_m is not None else 1.0
    stab_term = stab if use_stab else 1.0
    w_val = med * sf_term * stab_term
    return w_val, {
        "D_med": med,
        "D_cv": cv,
        "spec_ent": se_m,
        "self_fraction": sf_m,
        "sf_n": len(sf),
        "stability": stab,
    }


def weight_of_archive(path: str | _pathlib.Path) -> float | None:
    """一个档案的信息权重；读不出/太短 ⇒ None（不补造）。"""
    try:
        a = json.loads(_pathlib.Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None
    q = [x for x in (a.get("quantities") or []) if x.get("epoch") is not None]
    w = weight(q)
    return w[0] if w else None


def _spearman(a: list[float], b: list[float]) -> float | None:
    n = min(len(a), len(b))
    if n < 5:
        return None

    def rank(xs: list[float]) -> list[float]:
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        r = [0.0] * len(xs)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2.0 + 1.0
            i = j + 1
        return r

    ra, rb = rank(a[:n]), rank(b[:n])
    ma, mb = sum(ra) / n, sum(rb) / n
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((x - mb) ** 2 for x in rb)
    if va < 1e-12 or vb < 1e-12:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=False)) / (va * vb) ** 0.5


def check(rows: list[dict]) -> int:
    """ASC-0：复算一致、三变体排序稳健、基因组数够不够。"""
    archs = [str(x) for x in _archives()]
    qs = []
    for f in archs:
        try:
            a = json.loads(_pathlib.Path(f).read_text(encoding="utf-8"))
        except Exception:
            continue
        q = [x for x in (a.get("quantities") or []) if x.get("epoch") is not None]
        if weight(q) is not None:
            qs.append(q)
    w1 = [weight(q)[0] for q in qs]
    w2 = [weight(q)[0] for q in qs]
    same = all(abs(a - b) < 1e-12 for a, b in zip(w1, w2, strict=False))
    alt = {
        "W-sf": [weight(q, use_sf=False)[0] for q in qs],
        "W-stab": [weight(q, use_stab=False)[0] for q in qs],
    }
    rhos = {k: _spearman(w1, v) for k, v in alt.items()}
    # ASC-0c 要的是**能估遗传度的**组＝至少两条非感染体命，不是"有升格者的基因组"。
    _grp: dict[str, int] = {}
    for r in rows:
        if r["role"] != "感染体":
            _grp[r["genome"]] = _grp.get(r["genome"], 0) + 1
    genomes = sum(1 for v in _grp.values() if v >= 2)
    ok_rho = all(r is not None and r >= 0.70 for r in rhos.values())
    print(f"ASC-0a 复算一致: {'✅' if same else '❌'}")
    for k, r in rhos.items():
        print(
            f"ASC-0b 排序 vs {k}: Spearman {r:+.3f} {'✅' if r is not None and r >= 0.70 else '❌'}"
        )
    print(
        f"ASC-0c 可估遗传度的基因组（≥2 条命）: {genomes} {'✅' if genomes >= 12 else '❌（需 ≥12）'}"
    )
    print("  注意：0c 现在**跨代扫描**（SiG3/SiG6/SiG7 全算）——它不区分协议族；")
    print("  amend1 要求同协议族，所以这个 ✅ **只是机械通过**，判定仍看同族计数。")
    print(
        f"前置闸门整体: {'✅ 可开跑世系臂' if (same and ok_rho and genomes >= 12) else '❌ 不许开跑'}"
    )
    return 0 if (same and ok_rho and genomes >= 12) else 1


def main() -> int:
    rows = []
    for f in [str(x) for x in _archives()]:
        try:
            a = json.loads(_pathlib.Path(f).read_text(encoding="utf-8"))
        except Exception:
            continue
        q = [x for x in (a.get("quantities") or []) if x.get("epoch") is not None]
        w = weight(q)
        if w is None:
            continue
        w_val, parts = w
        rows.append(
            {
                "file": _pathlib.Path(f).name,
                "genome": str(a.get("genesis_individual") or a.get("individual") or "")[:12],
                "commit": str(a.get("birth_commitment") or "")[:8],
                "epochs": len(q),
                "W": w_val,
                **parts,
                "access_policy": a.get("access_policy"),
            }
        )
    for r in rows:
        if r["D_med"] < 1.2:
            r["role"] = "感染体"
        elif r["access_policy"] is not None and float(r["access_policy"]) < 1 / 3:
            r["role"] = "授格者"
        else:
            r["role"] = "升格者"
    best: dict[str, dict] = {}
    for r in rows:
        if r["role"] != "升格者":
            continue
        if r["genome"] not in best or r["W"] > best[r["genome"]]["W"]:
            best[r["genome"]] = r
    for r in best.values():
        r["role"] = "代行者"
    rows.sort(key=lambda r: (r["role"] == "感染体", -r["W"]))

    # 遗传度：按基因组分组的组间方差占比（只算有 ≥2 条命、且非感染体的组）
    groups: dict[str, list[float]] = {}
    for r in rows:
        if r["role"] != "感染体":
            groups.setdefault(r["genome"], []).append(r["W"])
    multi = {g: v for g, v in groups.items() if len(v) >= 2}
    herit = None
    if len(multi) >= 3:
        allw = [x for v in multi.values() for x in v]
        gm = sum(allw) / len(allw)
        within = sum(sum((x - (sum(v) / len(v))) ** 2 for x in v) for v in multi.values())
        between = sum(len(v) * (sum(v) / len(v) - gm) ** 2 for v in multi.values())
        tot = within + between
        herit = between / tot if tot > 1e-12 else None

    import sys

    if "--check" in sys.argv:
        return check(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 升格网络：信息权重与筛选角色",
        "",
        f"档案 {len(rows)} 份（{len(groups)} 个基因组）。",
        "",
    ]
    if herit is not None:
        lines += [
            f"**遗传度**（组间方差占比，{len(multi)} 个有多条命的基因组）：**{herit:.2f}**。"
            "接近 0 ⇒ 权重主要是个体运气，按权重选亲代等于抽签。",
            "",
        ]
    lines += [
        "| 档案 | 基因组 | 承诺 | 纪元 | W | D 中位 | 谱熵(探索) | self_fraction | 稳定度 | 角色 |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows[:60]:
        role = r["role"] + ("（无权）" if r["role"] == "感染体" else "")
        short = "·短" if r["epochs"] < MIN_EPOCHS else ""
        sf_txt = "—" if not r.get("sf_n") else f"{r['self_fraction']:.3f}"
        lines.append(
            f"| {r['file']} | {r['genome']} | {r['commit']} | {r['epochs']}{short} | {r['W']:.3f} | "
            f"{r['D_med']:.2f} | {r['spec_ent']:.3f} | "
            f"{sf_txt} | "
            f"{r['stability']:.3f} | {role} |"
        )
    (OUT / "RANKING.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(
        f"{len(rows)} 份档案 · {len(groups)} 个基因组 · 遗传度 {herit:.2f}"
        if herit is not None
        else f"{len(rows)} 份档案"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
