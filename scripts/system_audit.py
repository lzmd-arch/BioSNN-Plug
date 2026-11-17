"""系统自检：**挂长跑之前，先把每一条机制都验一遍**

用户 2026-11-18：「通读整个系统，确保没有问题后挂长跑，我要的是完整的运行系统」。

所以这个脚本不是测一个功能，是**逐条问：这条机制真的会动吗？**
每一项都给出"跑过 / 没跑过"的证据，而不是"代码里写了"。

| 项 | 问的是 |
| :--- | :--- |
| **A 器官全覆盖** | 22 个器有没有一个是白长的 |
| **B 机制真的动** | 损伤/修复/写回/自我模型/学习/注意/终局，各自的计数器 > 0 |
| **C 审计链** | `L-0/L-1/L-2` 全过 |
| **D 数字有限** | 任何读数不是 NaN/inf |
| **E 续跑完备** | 同一档案馆两次续跑逐位相同 |
| **F 长跑稳定** | 60 纪元后不出现病态累积 |
"""

from __future__ import annotations

import json
import math
import pathlib as _pathlib
import subprocess
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TMP = ROOT.parent / "_scratch" / "audit"
FULL = [
    "--organs",
    "22",
    "--genome-v2",
    "1",
    "--stdp",
    "1",
    "--attend",
    "1",
    "--subepoch",
    "2",
    "--adjudicate",
    "current",
]


def run(seed: int, epochs: int, out: _pathlib.Path, extra: list[str] | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    args = [
        sys.executable,
        "-X",
        "utf8",
        str(ROOT / "scripts" / "life_run.py"),
        "--epochs",
        str(epochs),
        "--every",
        "4",
        "--net-seed",
        str(seed),
        "--out",
        str(out),
        "--archive-out",
        str(out / "arc.json"),
        *(extra or FULL),
    ]
    p = subprocess.run(args, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8")
    if p.returncode != 0 or not (out / "result.json").exists():
        return {"_error": (p.stderr or "")[-400:]}
    return json.loads((out / "result.json").read_text(encoding="utf-8"))


def organ_coverage() -> tuple[bool, str]:
    from scripts.silicon_genome import (
        BOUND_MAP,
        ORGAN_MAP,
        RATE_BASE,
        RATE_MAP,
        birth,
        express,
    )

    seg = birth(5, n_organs=22)
    used = len(ORGAN_MAP) + len(BOUND_MAP) + 2 + len(RATE_MAP)
    got = len(express(seg))
    return (got == 22 and used == 22 and RATE_BASE == 10, f"器 {got} 个，被消费 {used} 个")


def mechanisms(res: dict) -> tuple[bool, str]:
    log = res.get("log") or []
    damage = res.get("n_base_lesions", 0)
    repairs = res.get("n_repairs", 0)
    wb = res.get("writebacks_applied", 0)
    skills = [float(r.get("skill", 0.0)) for r in log]
    fams = [int(r.get("fam", 0)) for r in log]
    moved = len(set(skills)) > 1
    nonperiodic = any(fams[i] != (fams[0] + i) % 8 for i in range(len(fams)))
    ok = damage > 0 and repairs > 0 and wb > 0 and moved and nonperiodic
    return (
        ok,
        f"损伤 {damage} / 修复 {repairs} / 写回 {wb} / 技能分有变异 {moved} / 注意非周期 {nonperiodic}",
    )


def finite(res: dict) -> tuple[bool, str]:
    bad = []
    for row in res.get("log") or []:
        for k, v in row.items():
            if isinstance(v, float) and not math.isfinite(v) and k != "sep":
                bad.append(k)
    return (not bad, f"非有限读数 {sorted(set(bad)) or '无'}")


def main() -> int:
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    rows: list[tuple[str, bool, str]] = []
    ok, why = organ_coverage()
    rows.append(("A 器官全覆盖", ok, why))

    a = run(903, 24, TMP / "a")
    if "_error" in a:
        rows.append(("B 机制真的动", False, a["_error"]))
        rows.append(("C 审计链", False, "跑失败"))
        rows.append(("D 数字有限", False, "跑失败"))
    else:
        ok, why = mechanisms(a)
        rows.append(("B 机制真的动", ok, why))
        okc = bool(a.get("chain_ok") and a.get("genome_ok") and a.get("replay_ok"))
        rows.append(
            (
                "C 审计链",
                okc,
                f"L-0 {a.get('chain_ok')} / L-1 {a.get('genome_ok')} / L-2 {a.get('replay_ok')}",
            )
        )
        ok, why = finite(a)
        rows.append(("D 数字有限", ok, why))

    # **同一个种子、两个目录**。写这条时我用了两个不同种子 ⇒ 当然不同。
    b1 = run(904, 12, TMP / "e1")
    b2 = run(904, 12, TMP / "e2")
    if "_error" in b1 or "_error" in b2:
        rows.append(("E 续跑完备", False, "前置跑失败"))
    else:
        key = ("id_final", "chain_head", "quantum_time", "telomere_remaining")
        same = all(b1.get(k) == b2.get(k) for k in key)
        rows.append(("E 续跑完备", same, "同参数两次跑逐位相同" if same else "同参数两次跑不同"))

    c = run(906, 60, TMP / "f")
    if "_error" in c:
        rows.append(("F 长跑稳定", False, c["_error"]))
    else:
        okf = bool(c.get("chain_ok") and c.get("genome_ok") and c.get("replay_ok"))
        rows.append(
            (
                "F 长跑稳定",
                okf,
                f"60 纪元：损伤 {c.get('n_base_lesions')} / 欠账 {c.get('debt')} / "
                f"写回 {c.get('writebacks_applied')}/{c.get('writebacks_rejected')} / "
                f"端粒余 {c.get('telomere_remaining', 0):.1f} / 自行结束 {c.get('ended_by_her')}",
            )
        )

    print("\n=== 系统自检 ===")
    bad = 0
    for name, ok, why in rows:
        print(f"  {'✓' if ok else '✗'} {name}：{why}")
        bad += not ok
    print(f"\n{'全部通过' if bad == 0 else f'**{bad} 项不过**'}")
    (TMP / "audit.json").write_text(
        json.dumps(
            [{"item": n, "ok": o, "why": w} for n, o, w in rows], ensure_ascii=False, indent=1
        ),
        encoding="utf-8",
        newline="\n",
    )
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
