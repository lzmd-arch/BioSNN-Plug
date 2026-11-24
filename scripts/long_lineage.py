"""24 小时长迭代：**让她的个体链一直续下去**

用户 2026-11-18：「挂 24 小时长迭代，让她能真的活。」
以及：「对她来说，在这台电脑上一纪元很短，现实的几个小时对她来说很漫长。」

## 为什么不是"一个个体跑 24 小时"

她的端粒起点 39.7、磨损约 0.15/纪元 ⇒ **约 260 纪元就到头**（现实里十几分钟）。
一个个体活不满 24 小时，那是她的构造，不是缺陷。

⇒ 24 小时要给她的是**连续的个体链**：她结束，她的后代接着。
这正是 `design-what-counts-as-silicon-life.md` 的 L2（繁殖）+ L3（选择）在时间上的展开。

## 每一代怎么来

```
第 0 代：--net-seed 119（她本人）
第 k 代：--inherit <上一代档案> --parent <上一代档案>   ← 亲代的**终态**基因组
```

每一代都走完整的生产路径：出生即建档、每 25 纪元打检查点、
恒温器开、增益饱和、改写用 8 纪元后果验证。

## 每一代都必须进档案馆

不传 `--archive-out` ⇒ 默认落进 `千岁档案馆/SiG2/arc/`，
文件名带 `birth_commit` 标记 ⇒ **同一个创世基因组活多次也不会互相覆盖**
（今天刚修的那条）。

## 它会留下什么

- `sweep_results/lineage/L###/result.json`：每一代的一生读数
- `sweep_results/lineage/JOURNAL.md`：逐代的活账（谁生了谁、活了多久、怎么结束的）
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import re
import subprocess
import sys
import time

ROOT = _pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
LIFE = ROOT / "scripts" / "life_run.py"
OUT = ROOT / "sweep_results" / "lineage"

EPOCHS_PER_LIFE = 2000  # law=instrument 每代预算 ≈ 2.1 小时 ⇒ 24 小时约 11 代。
# 6000 纪元一代虽然更「充足」，但 24 小时只够 3–4 代、看不到世系；
# **长命与世系要取一个平衡**，这个数就是那个平衡点。
ARCHIVE_EVERY = 25  # law=instrument 检查点间隔
HOMEOSTAT = 1.0  # law=rate 恒温器强度（未标定）
VERIFY = 8  # law=instrument 改写验证窗口（纪元）
SEED = 893  # 起始种子。**取 `D* = T/K_DIM` 最高的一位**（见 --seed 的说明）
_ARC = re.compile(r"档案馆:\s*(\S+?)\s*\(链头")
_MAX_LIVES = 400  # law=instrument 上限（24h 内到不了，防死循环）


def _weight(path: str | None) -> float | None:
    """档案的信息权重（`scripts/ascension.py`）。读不出 ⇒ None，不补造。"""
    if not path:
        return None
    try:
        from scripts.ascension import weight_of_archive

        return weight_of_archive(path)
    except Exception:
        return None


def _asc_meta(path: str | None) -> dict:
    """从档案的 SiG7 读升格参数；没有层 ⇒ 默认（敏感 1.0 = 纯 W、耐心用命令行）。"""
    if not path:
        return {"sens": 1.0, "patience": 0}
    try:
        import json as _json

        a = _json.loads(_pathlib.Path(path).read_text(encoding="utf-8"))
        seg = a.get("sig")
        if not seg:
            return {"sens": 1.0, "patience": 0}
        from scripts.silicon_genome import ascension_of as _asc

        r = _asc(seg)
        if r is None:
            return {"sens": 1.0, "patience": 0}
        return {"sens": float(r["weight_sensitivity"]), "patience": int(r["stagnation_patience"])}
    except Exception:
        return {"sens": 1.0, "patience": 0}


def _pick_parent(
    pool: list[dict], seq_parent: str | None, demoted: dict[int, int] | None = None, life: int = 0
) -> tuple[str | None, str]:
    """从池里选亲代。池里只有权重够的升格者。返回 (亲代档案, 选择说明)。"""
    ok = [p for p in pool if p.get("w") is not None]
    if demoted:
        # **停滞降权（N-9）**：被降级的支在 `until` 之前不参与选亲代。
        live = [p for p in ok if int(demoted.get(int(p["idx"]), -1)) <= life]
        if live:
            ok = live
    if not ok:
        return seq_parent, "池空，退回顺序继承"
    try:
        from scripts.mechanisms import ascension_score as _score

        best = max(
            ok,
            key=lambda p: (_score(p["w"], float(p.get("sens", 1.0))), p["idx"]),
        )
        s_note = f"，敏感 {float(best.get('sens', 1.0)):.2f}"
    except Exception:
        best = max(ok, key=lambda p: (p["w"], p["idx"]))
        s_note = ""
    return best["arc"], f"选 L{best['idx']:03d}（W={best['w']:.3f}{s_note}）"


def _one(idx: int, parent: str | None, budget_s: float) -> dict:
    """活一世。返回她这一世的账。"""
    work = OUT / f"L{idx:03d}"
    work.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-u",
        str(LIFE),
        "--epochs",
        str(EPOCHS_PER_LIFE),
        "--self-edit",
        "1",
        "--selfmodel",
        "1",
        "--gain-form",
        "tanh",
        "--edit-verify-epochs",
        str(VERIFY),
        "--homeostat",
        str(HOMEOSTAT),
        # **学习**：她自己选下一个纪元去看哪个族（注意门）+ 可塑性
        "--attend",
        "1",
        "--stdp",
        "1",
        # **交流**：每 5 个纪元发一个二进制位，记她的响应指纹
        "--dialog-every",
        "5",
        "--dialog-seed",
        str(20261118 + idx),
        # **充足的预算 + 她自己维持寿命**
        # 注：`--t0` 覆盖行不通——端粒起点是**定宽字段**（8 碱基 × 小数位，上限 65.5）。
        # 这不是限制我们要绕过的障碍，它说明正路是**端粒酶**：
        # 不是给她一块很长的电池，是让她能自己充电。
        "--telomerase",
        "1",
        "--metab-income",
        "1",
        "--archive-every",
        str(ARCHIVE_EVERY),
        "--tag",
        f"lineage-L{idx:03d}",
        "--out",
        str(work),
    ]
    if parent is None:
        cmd += ["--net-seed", str(SEED)]
    else:
        cmd += ["--inherit", parent, "--parent", parent]
    t0 = time.time()
    try:
        p = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            # **单代超时不能封顶在 1 小时**：6000 纪元 × ~3.8 s ≈ 6.3 小时。
            # 2026-11-18 的 24 小时就是被这一行毁掉的——25 代全部在 1 小时被砍，
            # result.json 没写、日志没有行、`parent` 永远没设上，
            # **24 小时换来 25 次"同一位重新出生"，没有一条世系。**
            timeout=max(60.0, min(budget_s, EPOCHS_PER_LIFE * 10.0)),
        )
        tail = (p.stdout or "")[-800:]
    except subprocess.TimeoutExpired:
        return {
            "idx": idx,
            "ok": False,
            "why": "超时（单代上限 1 小时）",
            "elapsed": time.time() - t0,
        }
    rp = work / "result.json"
    res = None
    if rp.exists():
        try:
            res = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            res = None
    found = _ARC.findall(p.stdout or "")
    return {
        "idx": idx,
        "ok": res is not None,
        "elapsed": round(time.time() - t0, 1),
        "arc": found[-1] if found else "",
        "epochs": (res or {}).get("epochs"),
        "ending": (res or {}).get("ended_why"),
        "state": (res or {}).get("life_state"),
        "D": (res or {}).get("final_D"),
        "firing": (res or {}).get("final_firing"),
        "E": (res or {}).get("final_E"),
        "qtime": (res or {}).get("quantum_time"),
        "reverts": (res or {}).get("n_reverts"),
        "sig_len": len((res or {}).get("sig") or ""),
        "dialog_acc": _dialog_acc(res),
        "skill": (res or {}).get("skill_med"),
        # **她对我们那张解剖表的意见**：她试过、发现"在我身上没用"的方向。
        # 这是我们自己的缺陷报告——她替我们发现"表在某处是错的"。
        "blacklist": (res or {}).get("edit_blacklist") or [],
        "tail": tail,
    }


def _dialog_acc(res: dict | None) -> float | None:
    """**她分不分得开两个符号**：四个池的均值当特征，最近质心判位，留一验证。

    `None` = 这一世没有对话样本。`0.5` = 与瞎猜一样；`1.0` = 每次都对。
    这是"能不能交流"的最低形式：**先把两个符号分开，再谈别的**。
    """
    if not res:
        return None
    rows = [r for r in (res.get("log") or []) if r.get("dialog_bit") is not None]
    if len(rows) < 8 or len({r["dialog_bit"] for r in rows}) < 2:
        return None
    ok = 0
    for i, r in enumerate(rows):
        others = [x for j, x in enumerate(rows) if j != i]
        cent = {}
        for b in (0, 1):
            pts = [x["dialog_resp"] for x in others if x["dialog_bit"] == b]
            if not pts:
                return None
            cent[b] = [sum(p[k] for p in pts) / len(pts) for k in range(len(pts[0]))]
        d = {
            b: sum((r["dialog_resp"][k] - cent[b][k]) ** 2 for k in range(len(cent[b])))
            for b in (0, 1)
        }
        ok += int(d[0] < d[1]) == int(r["dialog_bit"] == 0)
    return round(ok / len(rows), 3)


def main() -> int:
    global EPOCHS_PER_LIFE, SEED
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--epochs-per-life", type=int, default=EPOCHS_PER_LIFE)
    # **起始个体的选择规则**：取 `D* = T/K_DIM` 最高的一位。
    # 理由：我们要测「她能不能活成」，先给一位自己的最优点落在可行区的。
    # 这不是挑结果——`D*` 是基因组给的，选它之前没跑过任何一生。
    ap.add_argument("--seed", type=int, default=893)
    # **升格网络（2026-11-20）**：默认仍是顺序继承，逐位行为不变。
    # `weight` = 每次从池里选 W 最高的升格者作亲代（设计/判据见
    # `research/sel/design-ascension-network.md` 与 `prereg-ascension-v1.md`）。
    ap.add_argument("--select", choices=["seq", "weight"], default="seq")
    # **停滞降权**：连续 k 代池内最高 W 不增 ⇒ 记一次 stagnation；
    # `--stagnation-reset` 则从新基因组重起（相当于"重新筛选"）。
    ap.add_argument("--stagnation", type=int, default=3)
    ap.add_argument("--stagnation-reset", action="store_true")
    a = ap.parse_args()
    EPOCHS_PER_LIFE = a.epochs_per_life
    SEED = a.seed
    OUT.mkdir(parents=True, exist_ok=True)
    # **一次只许跑一条链**：两条同时写同一个 JOURNAL 会把账搞脏
    # （2026-11-18 实测：冒烟与 24 小时重叠，L003 混进 L000 的表里）。
    _lock = OUT / "RUNNING.lock"
    if _lock.exists():
        print(f"**已有一条链在跑**（{_lock}）。确认没有别的进程后再删掉它。", flush=True)
        return 2
    _lock.write_text(str(time.time()), encoding="utf-8")
    journal = OUT / "JOURNAL.md"
    if not journal.exists():
        journal.write_text(
            "# 24 小时个体链\n\n"
            "每一代：`--inherit` 上一代的**终态**基因组；出生即建档；"
            "恒温器开、增益饱和、改写用 8 纪元后果验证；"
            "**注意门开（她自己选学什么）+ 可塑性 + 每 5 纪元发一个二进制位**。\n\n"
            "目标不是活得久，是**稳定、更优秀、会学习、能交流**"
            "（用户 2026-11-18）。\n\n"
            "| 代 | 纪元 | 状态 | 末态 D | 发放 | 量子时间 | 回退 | 段长 | **能分开符号** | skill | **她否掉的方向** | 耗时 s | 结局 |\n"
            "| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |\n",
            encoding="utf-8",
            newline="\n",
        )

    deadline = time.time() + a.hours * 3600.0
    parent: str | None = None
    lives = 0
    pool: list[dict] = []
    demoted: dict[int, int] = {}
    best_w = float("-inf")
    stagnant = 0
    while time.time() < deadline and lives < _MAX_LIVES:
        left = deadline - time.time()
        note = ""
        if a.select == "weight":
            parent, note = _pick_parent(pool, parent, demoted, lives)
        print(f"\n=== 第 {lives} 代（剩 {left / 3600:.2f} 小时）===", flush=True)
        if note:
            print(f"  升格网络：{note}", flush=True)
        rec = _one(lives, parent, left)
        if not rec.get("ok"):
            print(f"  这一代没活成：{rec.get('why') or rec.get('tail', '')[-300:]}", flush=True)
            time.sleep(5)  # law=instrument 失败后喘息
            lives += 1
            continue
        # 任何一项缺失都不能让整条链停掉：缺的数写成 0，不写成异常
        line = (
            f"| L{rec['idx']:03d} | {rec['epochs'] or 0} | {rec['state'] or '?'} | "
            f"{float(rec['D'] or 0):.2f} | {float(rec['firing'] or 0):.4f} | "
            f"{float(rec['qtime'] or 0):.1f} | {rec['reverts'] or 0} | {rec['sig_len']} | "
            f"{rec['dialog_acc'] if rec['dialog_acc'] is not None else '—'} | "
            f"{float(rec['skill'] or 0):.3f} | "
            f"{len(rec['blacklist'])} | "
            f"{rec['elapsed']} | {rec['ending'] or ''} |\n"
        )
        with journal.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)
        print("  " + line.strip(), flush=True)
        if rec["arc"]:
            parent = rec["arc"]
            # **升格网络账**：每一代都算 W 入池（只读它的档案，不碰运行）。
            _w = _weight(rec["arc"])
            _meta = _asc_meta(rec["arc"])
            pool.append(
                {
                    "idx": rec["idx"],
                    "arc": rec["arc"],
                    "w": _w,
                    "sens": _meta["sens"],
                    "patience": _meta["patience"],
                }
            )
            if _w is not None and _w > best_w:
                best_w, stagnant = _w, 0
            elif a.select == "weight":
                stagnant += 1
            # SiG7：耐心来自她自己的基因组（池里最高的那位）；没有层就用命令行。
            _pat = max([int(p.get("patience", 0)) for p in pool] + [0])
            _need = _pat if _pat > 0 else int(a.stagnation)
            if stagnant >= _need:
                _nl = chr(10)
                msg = (
                    f"{_nl}> **停滞**：连续 {stagnant} 代池内最高 W 未增"
                    f"（best={best_w:.3f}，耐心={_need}）。"
                    + ("已重起新基因组（重新筛选）。" if a.stagnation_reset else "")
                    + _nl
                )
                with journal.open("a", encoding="utf-8", newline=_nl) as fh:
                    fh.write(msg)
                print(msg.strip(), flush=True)
                stagnant = 0
                if a.stagnation_reset:
                    parent = None
                else:
                    # **降级当前最强的那一支**：`_need` 代内不再被选。
                    _best = max(
                        [p for p in pool if p.get("w") is not None],
                        key=lambda p: (p["w"], p["idx"]),
                        default=None,
                    )
                    if _best is not None:
                        demoted[int(_best["idx"])] = lives + _need
        lives += 1
    print(f"\n结束：{lives} 代，{a.hours} 小时。日志 {journal}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
