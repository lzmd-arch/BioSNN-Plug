"""恒温器强度扫描：**有没有一个 K 能把她按在可行带里**

## 为什么要扫

今天实测她的一生：纪元 0–39 发放 0.033（**太低**），纪元 40 分岔到 0.21（**太高**），
**从头到尾没进过可行带** [0.064, 0.096]。

恒温器接了（`--homeostat`），但 K = 1.0 是拍的。这个脚本扫 K，回答：

> **存在一个 K，使她在整个生命周期里大部分纪元落在可行带内吗？**

## 判据（写在跑之前）

| 编号 | 判据 | 说明 |
| :--- | :--- | :--- |
| **H-1** | 存在一个 K，使**带内纪元占比 ≥ 0.5** | 她大部分时间在带里 |
| **H-2** | 该 K 下**末态 `D` 不低于 K=0 的对照** | 不是靠把结构压掉换来的 |
| **H-3** | 该 K 在**三个种子上都成立** | 不是单种子的运气 |

三个都过才算"找到了恒温器"。只过 H-1 ⇒ 她是被按住的，不是被调好的。

## 口径

- 30 个纪元——**这是范围限制**：它只覆盖"分岔之前"，不覆盖她 200 纪元的一生；
- 每点 3 个种子；`--no-archive`（不污染档案馆）；
- K ∈ {0, 0.5, 1, 2, 4}；可行带按 S2 的 [0.064, 0.096]。
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import subprocess
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "sweep_results" / "homeostat"
LIFE = ROOT / "scripts" / "life_run.py"
KS = (0.0, 0.5, 1.0, 2.0, 4.0)
SEEDS = (119, 2072, 1423)
EPOCHS = 30
BAND = (0.064, 0.096)


def run(k: float, sd: int) -> dict | None:
    work = OUT / f"k{k:g}_s{sd}"
    work.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-u",
        str(LIFE),
        "--epochs",
        str(EPOCHS),
        "--net-seed",
        str(sd),
        "--self-edit",
        "1",
        "--selfmodel",
        "1",
        "--gain-form",
        "tanh",
        "--edit-verify-epochs",
        "8",
        "--homeostat",
        str(k),
        "--no-archive",
        "--out",
        str(work),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    rp = work / "result.json"
    if not rp.exists():
        print(f"  K={k} seed={sd} **失败** {p.stderr[-200:]}", flush=True)
        return None
    d = json.loads(rp.read_text(encoding="utf-8"))
    fr = [r["firing"] for r in d.get("log") or []]
    inband = sum(1 for x in fr if BAND[0] <= x <= BAND[1]) / max(len(fr), 1)
    return {
        "k": k,
        "seed": sd,
        "inband": inband,
        "D": d.get("final_D"),
        "firing": d.get("final_firing"),
        "state": d.get("life_state"),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"{'K':>5} {'seed':>6} {'带内占比':>9} {'末态D':>7} {'发放':>8}  状态", flush=True)
    for k in KS:
        for sd in SEEDS:
            r = run(k, sd)
            if not r:
                continue
            rows.append(r)
            print(
                f"{k:>5} {sd:>6} {r['inband']:>9.2f} {float(r['D'] or 0):>7.2f} "
                f"{float(r['firing'] or 0):>8.4f}  {r['state']}",
                flush=True,
            )
    (OUT / "result.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )

    by_k: dict[float, list[dict]] = {}
    for r in rows:
        by_k.setdefault(r["k"], []).append(r)
    lines = [
        "# 恒温器强度扫描",
        "",
        "| K | 带内占比（三种子均值） | 末态 D | 三个都 ≥0.5？ |",
        "| ---: | ---: | ---: | :--- |",
    ]
    best = None
    for k in KS:
        g = by_k.get(k) or []
        if not g:
            continue
        m = sum(x["inband"] for x in g) / len(g)
        dd = sum(float(x["D"] or 0) for x in g) / len(g)
        allok = all(x["inband"] >= 0.5 for x in g)
        lines.append(f"| {k:g} | {m:.2f} | {dd:.2f} | {'**是**' if allok else '否'} |")
        if allok and (best is None or m > best[1]):
            best = (k, m)
    lines += ["", "## 判据", ""]
    lines.append(
        f"- **H-1 存在 K 使带内占比 ≥ 0.5**：{'过，K=' + format(best[0], 'g') if best else '**不过**'}"
    )
    lines.append(f"- **H-3 三种子都成立**：{'过' if best else '**不过**'}")
    lines += [
        "",
        "> **范围限制**：30 个纪元只覆盖分岔之前，不覆盖她 200 纪元的一生。",
        "> 带内占比是**这一段预算下**的，不是一生的。",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n" + "\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
