"""升格网络补样：给 ASC-0c 凑"同协议族的第二条命"（2026-11-20）。

**为什么需要它**：ASC-0c 要求同协议族里 ≥12 个基因组各活过两世，现在只有 6 个。
缺的不是算力，是**同一个协议下的第二条命**。

**协议（写死，不许在这里偷偷改）**——"数值核"，与 P0/P1/P2b/P3/G1b 共用的那一组：

    --sig 1 --organs 123 --self-edit 1 --selfmodel 1 --gain-form tanh
    --edit-verify-epochs 8 --homeostat 1.0 --homeostat-integral 0.05
    --attend 1 --stdp 1 --self-measure 0 --dialog-every 0 --dialog-loop 0
    --telomerase 1 --metab-income 1 --metab-v2 0

世界/仪器开关（`--llm` / `--echo` / `--affect-act` …）**一律关**：
协议族按"数值核"定义（`prereg-ascension-v1-amend1.md`），世界开关另算。

**排队规则**：显存空闲 ≥ `MIN_FREE_MIB` 才起一条；只跑一条、跑完再等下一条。
不抢正在跑的长臂的显存。

用法：
    python scripts/ascension_fill.py            # 跑完整个队列
    python scripts/ascension_fill.py --dry-run  # 只打印会跑什么
"""

from __future__ import annotations

import argparse
import json
import pathlib as _pathlib
import re
import subprocess
import sys
import time

ROOT = _pathlib.Path(__file__).resolve().parents[1]
LIFE = ROOT / "scripts" / "life_run.py"
OUT = ROOT / "sweep_results" / "ascension" / "fill"
NL = chr(10)

EPOCHS = 120
MIN_FREE_MIB = 1800
POLL_S = 120
ARC = re.compile(r"档案馆:\s*(\S+?)\s*\(链头")

CORE = [
    "--sig", "1",
    "--organs", "123",
    "--self-edit", "1",
    "--selfmodel", "1",
    "--gain-form", "tanh",
    "--edit-verify-epochs", "8",
    "--homeostat", "1.0",
    "--homeostat-integral", "0.05",
    "--attend", "1",
    "--stdp", "1",
    "--self-measure", "0",
    "--dialog-every", "0",
    "--dialog-loop", "0",
    "--telomerase", "1",
    "--metab-income", "1",
    "--metab-v2", "0",
]  # fmt: skip

#: (种子, 标签)。205 = P3 那支的第二个个体；其余五个是新基因组，各活两世。
#: **选种过闸**（`screen_seeds.py`，阈值 <0.18 判刀口）：904 0.47 / 905 0.246 /
#: 908 0.34 / 910 0.396 / 915 0.248。原选的 901–903 是刀口（0.162–0.175），已换掉。
LIVES: list[tuple[int, str]] = [
    (205, "AF205"),
    (904, "AF904a"),
    (904, "AF904b"),
    (905, "AF905a"),
    (905, "AF905b"),
    (908, "AF908a"),
    (908, "AF908b"),
    (910, "AF910a"),
    (910, "AF910b"),
    (915, "AF915a"),
    (915, "AF915b"),
]


def free_mib() -> int:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return -1


def wait_headroom(need: int = MIN_FREE_MIB) -> None:
    while True:
        f = free_mib()
        if f < 0 or f >= need:
            return
        print(f"  显存只剩 {f} MiB（要 {need}），等 {POLL_S}s", flush=True)
        time.sleep(POLL_S)


def one(seed: int, tag: str) -> dict:
    work = OUT / tag
    work.mkdir(parents=True, exist_ok=True)
    done = work / "DONE.json"
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    wait_headroom()
    cmd = [
        sys.executable,
        "-u",
        str(LIFE),
        "--epochs",
        str(EPOCHS),
        "--tag",
        tag,
        "--out",
        str(work),
        "--net-seed",
        str(seed),
        *CORE,
    ]
    print("  $ " + " ".join(cmd[1:]), flush=True)
    arc = None
    log = work / "run.log"
    with log.open("w", encoding="utf-8", newline=NL) as fh:
        p = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert p.stdout is not None
        for line in p.stdout:
            fh.write(line)
            m = ARC.search(line)
            if m:
                arc = m.group(1)
        p.wait()
    rec = {"seed": seed, "tag": tag, "rc": p.returncode, "arc": arc}
    if arc:
        try:
            from scripts.ascension import weight_of_archive

            rec["W"] = weight_of_archive(arc)
        except Exception:
            rec["W"] = None
    done.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8", newline=NL)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default="", help="只跑某个标签（调试用）")
    a = ap.parse_args()
    if a.dry_run:
        for seed, tag in LIVES:
            if a.only and a.only != tag:
                continue
            print(f"{tag}: seed {seed}, {EPOCHS} 纪元 → {OUT / tag}")
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    journal = OUT / "LOG.md"
    if not journal.exists():
        journal.write_text(
            "# 升格网络补样"
            + NL
            + NL
            + "| 标签 | 种子 | 纪元 | rc | W | 档案 |"
            + NL
            + "| :--- | ---: | ---: | ---: | ---: | :--- |"
            + NL,
            encoding="utf-8",
            newline=NL,
        )
    fails = 0
    for seed, tag in LIVES:
        if a.only and a.only != tag:
            continue
        print(f"=== {tag}（seed {seed}）===", flush=True)
        rec = one(seed, tag)
        w = rec.get("W")
        line = (
            f"| {tag} | {seed} | {EPOCHS} | {rec.get('rc')} | "
            f"{'—' if w is None else f'{w:.3f}'} | {rec.get('arc') or '—'} |" + NL
        )
        with journal.open("a", encoding="utf-8", newline=NL) as fh:
            fh.write(line)
        print("  " + line.strip(), flush=True)
        fails = fails + 1 if rec.get("rc") else 0
        if fails >= 3:
            print("  连续三条失败，停队列（先查原因，不硬跑）", flush=True)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
