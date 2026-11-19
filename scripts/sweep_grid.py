"""通用网格：扫一个命令行参数，其余固定

写这个是因为今天已经手写了两个几乎一样的扫描脚本。**再写第三个就该抽象了。**

判据不写在这里——**每个实验的判据写在它自己的 README 或预注册里**；
本脚本只负责跑网格、收数、落盘。这样它不会假装自己知道什么算"过"。
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import subprocess
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
LIFE = ROOT / "scripts" / "life_run.py"

#: 每一格都开的公共配置（今天修好的那一套）
COMMON = [
    "--self-edit",
    "1",
    "--selfmodel",
    "1",
    "--gain-form",
    "tanh",
    "--edit-verify-epochs",
    "8",
    "--no-archive",
]


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="实验名（输出子目录）")
    ap.add_argument("--param", required=True, help="要扫的命令行参数，如 --edit-verify-epochs")
    ap.add_argument("--values", required=True, help="逗号分隔")
    ap.add_argument("--seeds", default="119,2072,1423")
    ap.add_argument("--epochs", type=int, default=30)
    # **每格追加的固定参数**：除被扫的旋钮外，这一轮必须打开的东西。
    # 2026-11-19 的教训：`--homeostat-integral` 只在 `--homeostat` 打开时才被读取，
    # 而扫描没传 `--homeostat` ⇒ 九个格子全在测"恒温器关着"，K_i 根本没接线。
    # 用 `--extra=--homeostat --extra=1.0` 这种写法传（`=` 让值可以以 `--` 开头）。
    ap.add_argument(
        "--extra",
        action="append",
        default=[],
        help="每格追加的固定参数，如 --extra=--homeostat --extra=1.0",
    )
    a = ap.parse_args()

    out = ROOT / "sweep_results" / a.name
    out.mkdir(parents=True, exist_ok=True)
    vals = [v.strip() for v in a.values.split(",") if v.strip()]
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    rows = []
    for v in vals:
        for sd in seeds:
            work = out / f"{a.param.lstrip('-')}{v}_s{sd}"
            work.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                "-u",
                str(LIFE),
                "--epochs",
                str(a.epochs),
                "--net-seed",
                str(sd),
                a.param,
                v,
                "--out",
                str(work),
                *COMMON,
                *a.extra,
            ]
            p = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
            )
            rp = work / "result.json"
            if not rp.exists():
                print(f"  {v} seed {sd} **失败** {p.stderr[-160:]}", flush=True)
                continue
            d = json.loads(rp.read_text(encoding="utf-8"))
            rec = {
                "value": v,
                "seed": sd,
                "D": d.get("final_D"),
                "firing": d.get("final_firing"),
                "state": d.get("life_state"),
                "n_reverts": d.get("n_reverts") or 0,
                "n_blacklist": len(d.get("edit_blacklist") or []),
                "skill": d.get("skill_med"),
            }
            rows.append(rec)
            print(
                f"  {a.param}={v:<4} seed {sd}: D={float(rec['D'] or 0):.2f} "
                f"发放={float(rec['firing'] or 0):.4f} 回退={rec['n_reverts']} "
                f"拉黑={rec['n_blacklist']} skill={float(rec['skill'] or 0):.3f}",
                flush=True,
            )
    # **旋钮活性检查**：同一个种子上，不同取值给出逐位相同的结果 ⇒
    # 这个参数没有接通（2026-11-19 实测过一次：`--homeostat-integral` 嵌在
    # `if args.homeostat:` 里，而扫描没传 `--homeostat`，九格全是同一组数）。
    by_seed: dict[int, set] = {}
    for r in rows:
        key = (
            r["D"],
            r["firing"],
            r["state"],
            r["n_reverts"],
            r["n_blacklist"],
            r["skill"],
        )
        by_seed.setdefault(r["seed"], set()).add(key)
    dead = (
        [sd for sd, ks in by_seed.items() if len(ks) == 1]
        if len({r["value"] for r in rows}) >= 2
        else []
    )
    if dead:
        print(
            "**旋钮 " + a.param + " 在种子 " + str(dead) + " 上没有接通**："
            "不同取值给出逐位相同的结果。先查它是不是真的被读了。",
            flush=True,
        )
    (out / "result.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    lines = [
        f"# {a.name}：扫 `{a.param}`",
        "",
        f"每格 {a.epochs} 纪元；种子 {seeds}。**判据不在这里**——见该实验自己的预注册。",
        "",
        f"| {a.param} | 种子 | 末态 D | 发放 | 状态 | 回退 | 拉黑 | skill |",
        "| ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |",
    ]
    if dead:
        lines += [
            "",
            f"> ⚠️ **旋钮在种子 {dead} 上没有接通**：不同取值给出逐位相同的结果。"
            "在解读之前先证明参数真的被读了。",
        ]
    for r in rows:
        lines.append(
            f"| {r['value']} | {r['seed']} | {float(r['D'] or 0):.2f} | "
            f"{float(r['firing'] or 0):.4f} | {r['state']} | {r['n_reverts']} | "
            f"{r['n_blacklist']} | {float(r['skill'] or 0):.3f} |"
        )
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"\n写到 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
