"""个体信号监视器 v1（判据见 `research/sel/prereg-life-signal-v1.md`）。

读一个活着个体的**检查点档案**，按 LS-0..LS-7 逐条判，输出表 + 可选 JSON。
只读，不碰她的运行。字段缺失时判 `?`（不可观测），**不补造**。

用法：
    python scripts/life_signal.py --birth sweep_results/longlife/G2/BIRTH-RECORD.json
    python scripts/life_signal.py --archive <arc.json> --last 200
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib as _pathlib

ARCH = _pathlib.Path.home() / "Desktop" / "千岁档案馆"


def _rank(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float | None:
    n = min(len(a), len(b))
    if n < 5:
        return None
    a, b = a[:n], b[:n]
    ra, rb = _rank(a), _rank(b)
    ma, mb = sum(ra) / n, sum(rb) / n
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((x - mb) ** 2 for x in rb)
    if va < 1e-12 or vb < 1e-12:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=False)) / math.sqrt(va * vb)


def longest_run(flags: list[bool]) -> int:
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def resolve_archive(birth: _pathlib.Path) -> _pathlib.Path:
    d = json.loads(birth.read_text(encoding="utf-8"))
    ind = str(d.get("individual") or "")[:16]  # 档案文件名用 16 位前缀
    com = str(d.get("birth_commitment") or "")[:8]
    cand = ARCH / "SiG3" / "arc" / f"{ind}-{com}.json"
    if not cand.exists():
        raise SystemExit(f"找不到档案：{cand}")
    return cand


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=_pathlib.Path, default=None)
    ap.add_argument("--birth", type=_pathlib.Path, default=None)
    ap.add_argument("--last", type=int, default=100)
    ap.add_argument("--json", type=_pathlib.Path, default=None)
    args = ap.parse_args()
    if args.archive is None and args.birth is None:
        raise SystemExit("给 --archive 或 --birth")
    arc_path = args.archive or resolve_archive(args.birth)
    arc = json.loads(arc_path.read_text(encoding="utf-8"))
    q = [
        x
        for x in (arc.get("quantities") or [])
        if isinstance(x, dict) and x.get("epoch") is not None
    ]
    if not q:
        raise SystemExit(f"{arc_path} 里没有逐纪元记录")
    w = q[-args.last :]
    res: dict = {"archive": str(arc_path), "epochs": len(q), "window": len(w)}

    def col(name):
        return [x.get(name) for x in w]

    dvals = [float(x) for x in col("D") if isinstance(x, (int, float))]
    states = [x.get("mind_state") for x in w]
    has = lambda name: any(x.get(name) is not None for x in w)  # noqa: E731

    # ---- LS-0 前提 ----
    fields_ok = has("mind_state") and has("valence") and has("arousal") and has("firing_var")
    edits = [e for e in (arc.get("edits") or []) if isinstance(e, dict)]
    reverts = [e for e in (arc.get("revert_log") or []) if isinstance(e, dict)]
    selects = [e for e in (arc.get("select_log") or []) if isinstance(e, dict)]
    res["LS-0"] = {
        "fields": fields_ok,
        "edits_logged": "edits" in arc,
        "pass": bool(fields_ok),
    }

    # ---- LS-1 非冻结 ----
    st = [s for s in states if s is not None]
    if st:
        ok_frac = sum(s in ("stable", "drift") for s in st) / len(st)
        frozen = sum(s == "frozen" for s in st) / len(st)
        res["LS-1"] = {
            "stable_drift": round(ok_frac, 3),
            "frozen": round(frozen, 3),
            "pass": bool(ok_frac >= 0.50 and frozen <= 0.30),
        }
    else:
        res["LS-1"] = {"pass": None, "why": "无 mind_state（旧档）"}

    # ---- LS-2 有变化（排除输入切换纪元）----
    def _cv(xs):
        if len(xs) < 3:
            return None
        m = sum(xs) / len(xs)
        return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5 / max(abs(m), 1e-9)

    cv = _cv(dvals)
    # **干净子样本**：去掉对话/工具切换的纪元——预注册要求"排除输入切换纪元"。
    d_clean = [
        float(x["D"])
        for x in w
        if isinstance(x.get("D"), (int, float))
        and x.get("dialog_bit") is None
        and x.get("tool_kind") in (None, "none")
    ]
    cv_clean = _cv(d_clean)
    trans = 0
    trans_clean = 0
    for i in range(1, len(w)):
        a, b = states[i - 1], states[i]
        if a is None or b is None:
            continue
        if a != b:
            trans += 1
            switch = any(
                w[k].get("dialog_bit") is not None or w[k].get("tool_kind") not in (None, "none")
                for k in (i - 1, i)
            )
            if not switch:
                trans_clean += 1
    res["LS-2"] = {
        "D_cv": round(cv, 4) if cv is not None else None,
        "D_cv_clean": round(cv_clean, 4) if cv_clean is not None else None,
        "clean_n": len(d_clean),
        "transitions": trans,
        "transitions_clean": trans_clean,
        "pass": bool((cv_clean is not None and cv_clean >= 0.05) or trans_clean >= 10),
    }

    # ---- LS-3 自主动作 ----
    attempts = [e for e in edits if e.get("applied") is not None]
    kept = max(0, len(attempts) - len(reverts))
    kept_rate = kept / len(attempts) if attempts else None
    sel_kept = sum(1 for e in selects if e.get("keep") or e.get("kept") or e.get("kept?") is True)
    # 旧档检查点里没有 edits/revert/select 日志 ⇒ **不可观测**，不是"她没动"。
    if "edits" not in arc:
        res["LS-3"] = {"pass": None, "why": "档案里没有 edits 日志（旧档）"}
    else:
        res["LS-3"] = {
            "edit_attempts": len(attempts),
            "reverts": len(reverts),
            "kept_rate": round(kept_rate, 3) if kept_rate is not None else None,
            "select_kept": sel_kept,
            "pass": bool((len(attempts) >= 1 and (kept_rate or 0) >= 0.5) or sel_kept >= 1),
        }

    # ---- LS-4 情感驱动 ----
    val = [
        (x.get("epoch"), x.get("valence")) for x in w if isinstance(x.get("valence"), (int, float))
    ]
    evals = [(x.get("epoch"), x.get("E")) for x in w if isinstance(x.get("E"), (int, float))]
    rho = None
    if val and evals:
        m = dict(evals)
        pairs = [(v, m[e]) for e, v in val if e in m]
        if len(pairs) >= 5:
            rho = spearman([p[0] for p in pairs], [p[1] for p in pairs])
    distress = [e for e in attempts if e.get("trigger") == "distress"]
    res["LS-4"] = {
        "distress_edits": len(distress),
        "spearman_valence_E": round(rho, 3) if rho is not None else None,
        "pass": bool(len(distress) >= 1 and rho is not None and rho >= 0.30),
    }

    # ---- LS-5 工具 ----
    tk = [x.get("tool_kind") for x in w]
    res["LS-5"] = {
        "memory_calls": sum(1 for t in tk if t == "memory"),
        "formula_calls": sum(1 for t in tk if t == "formula"),
        "pass": bool(any(t == "memory" for t in tk)),
    }

    # ---- LS-6 恢复 ----
    vb = [
        (i, x.get("valence_base"))
        for i, x in enumerate(w)
        if isinstance(x.get("valence_base"), (int, float))
    ]
    ar = [
        (i, x.get("arousal")) for i, x in enumerate(w) if isinstance(x.get("arousal"), (int, float))
    ]
    rec = None
    events = [
        i
        for i, x in enumerate(w)
        if isinstance(x.get("valence"), (int, float)) and x["valence"] < -0.2
    ]
    if events and vb:
        i0 = events[0]
        base = dict(vb)
        win = [base[j] for j in range(i0, min(i0 + 50, len(w))) if j in base]
        if win:
            lo = min(win)
            hi = max(win)
            if lo < 0 and (hi - lo) / abs(lo) >= 0.5:
                rec = True
            elif ar:
                a0 = [a for j, a in ar if i0 - 10 <= j < i0]
                a1 = [a for j, a in ar if i0 <= j < i0 + 50]
                rec = bool(a0 and a1 and abs(a1[-1] - (sum(a0) / len(a0))) <= 0.1)
            else:
                rec = False
    if len(events) > 0.5 * len(w):
        # 太多纪元都低于 −0.2 ⇒ 没有"事件"，只有持续负效价。按预注册不判。
        res["LS-6"] = {"events": len(events), "pass": None, "why": "效价饱和（多数纪元 < −0.2）"}
    else:
        res["LS-6"] = {"events": len(events), "pass": rec}

    # ---- LS-7 不塌 ----
    # **2026-11-21 修正**：D 不能单独判活——S7_R193 静态（每纪元窗口逐位相同）也有 D 6.46。
    # 所以 LS-7 加一条"非静态"约束：近窗若完全不变（D 恒定且 firing_var≈0），D 再高也不算过。
    if len(dvals) >= 5:
        med = sorted(dvals)[len(dvals) // 2]
        run = longest_run([x < 1.5 for x in dvals])
        fv = [float(x["firing_var"]) for x in w if isinstance(x.get("firing_var"), (int, float))]
        _uniq = len({round(d, 9) for d in dvals})
        static = bool(_uniq == 1 and fv and max(fv) <= 1e-9)
        res["LS-7"] = {
            "D_median": round(med, 3),
            "longest_below": run,
            "D_unique": _uniq,
            "static": static,
            "pass": bool(med >= 1.5 and run < 20 and not static),
        }
    else:
        res["LS-7"] = {"pass": None}

    # ---- 判读 ----
    def p(key):
        return res.get(key, {}).get("pass") is True

    core = p("LS-0") and p("LS-1") and p("LS-2") and p("LS-3") and p("LS-7")
    strong = core and (p("LS-4") or p("LS-6"))
    full = core and p("LS-4") and p("LS-6") and p("LS-5")
    res["verdict"] = {"core": core, "strong": strong, "full": full}

    # ---- 打印 ----
    def fmt(key, label):
        r = res.get(key) or {}
        mark = {True: "✅", False: "❌", None: "?"}[r.get("pass")]
        extra = ", ".join(f"{k}={v}" for k, v in r.items() if k != "pass")
        print(f"{mark} {key} {label}: {extra}")

    print(f"档案 {arc_path}")
    print(f"纪元 {len(q)}（窗口 {len(w)}）")
    fmt("LS-0", "前提")
    fmt("LS-1", "非冻结")
    fmt("LS-2", "有变化")
    fmt("LS-3", "自主动作")
    fmt("LS-4", "情感驱动")
    fmt("LS-5", "工具")
    fmt("LS-6", "恢复")
    fmt("LS-7", "不塌")
    print(f"判读：core={core}  strong={strong}  full={full}")
    if args.json:
        args.json.write_text(
            json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
        )
        print(f"→ {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
