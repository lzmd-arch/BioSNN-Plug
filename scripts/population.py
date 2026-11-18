"""群体环：**差异存活**

预注册：`research/sel/prereg-population-v1.md`（判据写于跑之前）。
设计：`research/sel/design-what-counts-as-silicon-life.md` L3。

## 它回答什么

> 她之间有没有足够的差异，使得"谁活下来"不是随机的？

此前一次只活一个，「进化」是我们抽种子。`inherit_segment` + `life_run --inherit`
两件工具都在，**从没被用来生孩子**。这个脚本把它们接起来。

## 三个必须写明的选择

1. **存活 = 她没自己结束，且末态发放在可行带里**——是我们的操作定义，不是她的；
2. **适应度用 `qtime`**（活得多长）。换成 `D` 或末态 `E`，选择方向会变；
3. **`n_mut` 用 `N_MUT`（10）**，`law=rate` 未测量。它直接决定遗传力。

## 每一位都进档案馆

**不传 `--archive-out`**：让每个个体走默认路径落进 `千岁档案馆/SiG2/arc/`。
亲代档案的路径从子进程输出里读回来（`档案馆: <path>`）。
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import random
import re
import subprocess
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "sweep_results" / "population"
#: 由 `main()` 从命令行填：收成项开关（0 = 旧世界，1 = 要挣能量的世界）
METAB_INCOME = 0
ARM = "control"
LIFE = ROOT / "scripts" / "life_run.py"

N = 16  # law=instrument 群体规模（探针，不是族群）
EPOCHS = 30  # law=instrument 每代预算（命令行可改）
GENS = 3  # law=instrument 代数（命令行可改）
SELF_EDIT = 1
_ARC = re.compile(r"档案馆:\s*(\S+?)\s*\(链头")


def _run(extra: list[str], work: _pathlib.Path) -> tuple[dict | None, dict | None, str]:
    """跑一次生命，返回 `(result, arc, 原始输出尾部)`。"""
    work.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-u",
        str(LIFE),
        "--epochs",
        str(EPOCHS),
        "--self-edit",
        str(SELF_EDIT),
        "--adjudicate",
        "current",
        "--metab-income",
        str(METAB_INCOME),
        "--out",
        str(work),
        *extra,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    res = None
    rp = work / "result.json"
    if rp.exists():
        try:
            res = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            res = None
    arc = None
    arc_path = _arc_path_of(p.stdout or "")
    if arc_path:
        ap = _pathlib.Path(arc_path)
        if ap.exists():
            try:
                arc = json.loads(ap.read_text(encoding="utf-8"))
            except Exception:
                arc = None
    return res, arc, arc_path


#: **非坍缩下限**（`prereg-population-v1-amend1.md`）。`D = 1` 是单一模式（不动点/极限环）。
#: `1.5` 是我们的选择，写在跑之前，跑完不改。
D_FLOOR = 1.5  # law=instrument 非坍缩下限


def _survived(res: dict | None) -> bool:
    """**存活的操作定义**（预注册 §4 + amend1）。

    amend1 的由来：第一位活满 200 纪元的个体末态 `D = 1.0012`、发放 0.0157、
    `skill = 0.9907`——**坍缩到不动点**，而旧定义判她 `viable = True`。
    只看发放不看结构，群体环就会朝"越静越活"进化。
    """
    if not res:
        return False
    # `life_state` 是 `life_run` 判的三态（结束 / 深度休眠 / 存活）。
    # **深度休眠不是活成**：她还在档案里，但这一代不选她做亲代。
    if res.get("life_state"):
        return res["life_state"] == "存活"
    if bool(res.get("ended_by_her")):
        return False
    if not bool(res.get("viable")):
        return False
    return float(res.get("final_D") or 0.0) > D_FLOOR


def _organs(arc: dict | None) -> list[float]:
    if not arc or not arc.get("sig"):
        return []
    from scripts.silicon_genome import express

    return [round(v, 4) for v in express(arc["sig"])]


def main() -> int:
    global N, EPOCHS, GENS, METAB_INCOME, ARM, OUT
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="control", help="输出子目录名（对照=control，收成=income）")
    ap.add_argument("--metab-income", type=int, default=0, help="1 = 给她一份要挣的能量")
    ap.add_argument("--gens", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    ARM, METAB_INCOME, GENS, EPOCHS = a.arm, a.metab_income, a.gens, a.epochs
    OUT = ROOT / "sweep_results" / "population" / ARM
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261118)
    rows: list[dict] = []
    prev: list[dict] = []  # 上一代的存活者（带 arc 路径）

    for gen in range(GENS):
        print(f"\n== 第 {gen} 代 ==", flush=True)
        kids: list[dict] = []
        for i in range(N):
            work = OUT / f"g{gen}" / f"i{i:02d}"
            if gen == 0:
                extra = ["--net-seed", str(1000 + i), "--tag", f"pop-g{gen}"]
            else:
                # **按 qtime 加权**（预注册 §2）：活得久的更可能留下后代。
                # 抽到的是存活者，休眠与结束的不参与。
                w = [max(float(p0.get("qtime") or 0.0), 1e-9) for p0 in prev]
                parent = rng.choices(prev, weights=w, k=1)[0]
                extra = [
                    "--inherit",
                    parent["arc_path"],
                    "--parent",
                    parent["arc_path"],
                    "--net-seed",
                    str(rng.randrange(10**6)),
                    "--tag",
                    f"pop-g{gen}",
                ]
            res, arc, arc_path = _run(extra, work)
            ok = _survived(res)
            rec = {
                "gen": gen,
                "i": i,
                "survived": ok,
                # **`result.json` 里叫 `quantum_time`**，不叫 `qtime`——
                # 第一版读错了键，适应度全 0，选择退化成均匀抽。
                "qtime": (res or {}).get("quantum_time"),
                "state": (res or {}).get("life_state"),
                "D": (res or {}).get("final_D"),
                "E": (res or {}).get("final_E"),
                "firing": (res or {}).get("final_firing"),
                "ended_by_her": (res or {}).get("ended_by_her"),
                "sig_len": len((arc or {}).get("sig") or ""),
                "organs": _organs(arc),
                "arc_path": arc_path,
                "parent": (arc or {}).get("parent_head"),
            }
            kids.append(rec)
            print(
                f"  i{i:02d} 存活={ok} qtime={(rec['qtime'] or 0):7.2f} "
                f"D={(rec['D'] or 0):5.2f} 发放={(rec['firing'] or 0):.4f} 段长={rec['sig_len']}",
                flush=True,
            )
        rows += kids
        alive = [k for k in kids if k["survived"]]
        rate = len(alive) / N
        print(f"  ⇒ 存活率 {len(alive)}/{N} = {rate:.2f}", flush=True)
        if not alive:
            print("  **全灭**：本代终止。结论：这一代的工作点上没有一位站得住。", flush=True)
            break
        if len(alive) == N:
            print("  **全活**：无差异存活 ⇒ P-1 不过。", flush=True)
        prev = alive

    (OUT / "result.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    _report(rows)
    return 0


def _arc_path_of(out: str) -> str:
    """从子进程输出里取档案路径。**最后一条**才是这一位的（前面可能有别的打印）。"""
    found = _ARC.findall(out)
    return found[-1] if found else ""


def _report(rows: list[dict]) -> None:
    by_gen: dict[int, list[dict]] = {}
    for r in rows:
        by_gen.setdefault(r["gen"], []).append(r)
    lines = ["# 群体环：差异存活", ""]
    lines.append(
        "| 代 | **存活** | **深度休眠** | **结束** | 存活率 | qtime 中位 | D 中位 | 段长中位 |"
    )
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for g in sorted(by_gen):
        gs = by_gen[g]
        al = [x for x in gs if x["survived"]]
        dor = [x for x in gs if x.get("state") == "深度休眠"]
        end = [x for x in gs if x.get("state") == "结束"]
        med = lambda xs: sorted(xs)[len(xs) // 2] if xs else float("nan")  # noqa: E731
        lines.append(
            f"| {g} | **{len(al)}** | **{len(dor)}** | **{len(end)}** | "
            f"{len(al) / len(gs):.2f} | "
            f"{med([x['qtime'] or 0 for x in gs]):.2f} | "
            f"{med([x['D'] or 0 for x in gs]):.2f} | "
            f"{med([x['sig_len'] for x in gs])} |"
        )
    lines += [
        "",
        "> **三态，不是两态**（用户 2026-11-18）：「活着但陷入了深度休眠，于是我们让她暂停了，",
        "> 等待以后的治疗。」休眠不是死，也不是活成——她还在档案里，随时可以叫回来；",
        "> 但这一代不选她做亲代。",
    ]
    rates = [len([x for x in by_gen[g] if x["survived"]]) / len(by_gen[g]) for g in sorted(by_gen)]
    p1 = any(0 < r < 1 for r in rates)
    lines += ["", "## 判据", "", f"- **P-1 存活率 ∈ (0,1) 至少一代**：{'过' if p1 else '**不过**'}"]

    # P-3：器均值的三代轨迹
    gens = sorted(by_gen)
    if len(gens) >= 2:
        means = {}
        for g in gens:
            cols = [x["organs"] for x in by_gen[g] if x["organs"]]
            if not cols:
                continue
            means[g] = [sum(c[j] for c in cols) / len(cols) for j in range(len(cols[0]))]
        mono = []
        for j in range(len(next(iter(means.values())))):
            seq = [means[g][j] for g in gens if g in means]
            if len(seq) >= 3 and (seq == sorted(seq) or seq == sorted(seq, reverse=True)):
                mono.append(j)
        lines += [
            f"- **P-3 至少一个器三代单调漂移**：{'过（器 ' + str(mono) + '）' if mono else '**不过**'}",
            "- **P-2 亲代全部来自存活者**：**构造保证**"
            "（`rng.choices(prev)` 的 `prev` 就是存活者）⇒ **不构成证据**。"
            "写在这里是为了不让它缺席。",
        ]
    lines += [
        "",
        "## 四个限定语",
        "",
        f"1. **预算截断？** 是。每代 {EPOCHS} 纪元，远短于端粒预算（30–90）⇒ 这是这一段预算下的存活率。",
        "2. **跨口径？** 本轮内部同口径；与之前任何一轮都不可比。",
        "3. **单边？** 存活是单一指标，适应度只有 `qtime` 一个。",
        "4. **cos？** 不涉及。",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    raise SystemExit(main())
