"""FULL14 的 A1/A2/A3 + B 跑批队列（2026-11-22）。

**等当前个体自然结束**，再一条一条跑（8 GB 卡只能一个）。

矩阵见 `research/sel/prereg-full14-ab-matrix.md`：
- A1 = 基线 + 原生文本世界
- A2 = 基线 + 两场门控 + 激素
- A3 = 基线 + 放权三套 + 书写 + 时间感
- B  = 组上全部

基线 = FULL13 的 argv，去掉 tag/out/epochs，另加 `--metab-f-eq 0.05 --epochs 600`。
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
LOG = pathlib.Path("D:/Projects/_scratch/queue_full14.log")

ARMS: dict[str, list[str]] = {
    "A1": ["--world", "text"],
    "A2": ["--amp-gate", "2.0", "--hormone-tau", "50", "--hormone-gain", "0.5"],
    "A3": [
        "--law-self",
        "1",
        "--host-channel",
        "1",
        "--struct-edit",
        "1",
        "--free-write",
        "1",
        "--time-sense",
        "10",
    ],
}
ARMS["B"] = ARMS["A1"] + ARMS["A2"] + ARMS["A3"]


def log(msg: str) -> None:
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
        fh.flush()
    print(msg, flush=True)


def _gpu_free_mib() -> int:
    """**看卡不看人**（2026-11-22 修）：FULL13 可以继续活着，只要显存够就并行跑。"""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    try:
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return 0


def _arm_running(tag: str) -> bool:
    out = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_Process -Filter \"Name like '%python%'\" | "
            f"Where-Object {{$_.CommandLine -like '*{tag}*'}}).Count",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    try:
        return int(out.stdout.strip() or 0) > 0
    except ValueError:
        return True


def _base_argv() -> list[str]:
    birth = ROOT / "sweep_results" / "full" / "FULL13" / "BIRTH-RECORD.json"
    raw = list(json.loads(birth.read_text(encoding="utf-8"))["argv"])
    # 去掉脚本名与要替换的三项
    out: list[str] = []
    skip = False
    for i, tok in enumerate(raw):
        if i == 0:
            continue
        if skip:
            skip = False
            continue
        if tok in ("--epochs", "--tag", "--out"):
            skip = True
            continue
        out.append(tok)
    return out


def _strip_net_seed(argv: list[str]) -> list[str]:
    """把 `--net-seed <值>` 整对剥掉（只删值会留下悬空的 flag）。"""
    out: list[str] = []
    skip = False
    for t in argv:
        if skip:
            skip = False
            continue
        if t == "--net-seed":
            skip = True
            continue
        out.append(t)
    return out


def main() -> int:
    log("=== 队列启动：等显存空出 ≥ 4 GB（不看人，看卡） ===")
    while _gpu_free_mib() < 4000:
        time.sleep(60)
    log(f"显存空闲 {_gpu_free_mib()} MiB ⇒ 开始跑批（FULL13 可以继续活着）")

    base = _base_argv()

    # **每臂一个不同的种子**（2026-11-22 修）：`--latest 1` 的基因组相同 ⇒ 同种子的两个出生
    # 会拿到**同一个个体 ID**，档案/WORM/看护接回全部串味（实测 A1 与 FULL13 同 ID）。
    # 代价：各臂身体不同——这一条已经写进预注册的限制。
    seeds = {"A1": "701", "A2": "702", "A3": "703", "B": "704"}

    for arm, extra in ARMS.items():
        tag = f"FULL14{arm}"
        out_dir = ROOT / "sweep_results" / "full" / tag
        args = [
            str(PY),
            "-u",
            str(ROOT / "scripts" / "supervise.py"),
            "--max-restarts",
            "3",
            "--log",
            f"D:/Projects/_scratch/{tag}_supervise.log",
            "--",
            *_strip_net_seed(base),
            "--epochs",
            "600",
            "--tag",
            tag,
            "--out",
            str(out_dir),
            "--net-seed",
            seeds[arm],
            "--tool-formulas",
            "1",
            "--metab-f-eq",
            "0",
            # **相位分辨 D 只记不管**（AMEND-14 的 DIM-1）：控制回路仍读 D。
            "--phase-dim-log",
            "1",
            *extra,
        ]
        res_json = out_dir / "result.json"
        if (out_dir / "SKIP").exists():
            log(f"--- {arm} 有 SKIP 标记，跳过")
            continue
        if res_json.exists():
            log(f"--- {arm} 已完成，跳过（{res_json}）")
            continue
        if _arm_running(tag):
            log(f"--- {arm} 已在运行，等它结束再继续")
            while _arm_running(tag) and not res_json.exists():
                time.sleep(60)
            if res_json.exists():
                log(f"--- {arm} 刚刚结束，跳过")
                continue
        while _gpu_free_mib() < 4000:
            time.sleep(60)
        log(f"--- {arm} 开始（{tag}），显存空闲 {_gpu_free_mib()} MiB")
        t0 = time.perf_counter()
        rc = subprocess.run(args, cwd=str(ROOT)).returncode
        log(f"--- {arm} 结束 rc={rc} 用时 {(time.perf_counter() - t0) / 60:.1f} 分钟")
    log("=== 队列完成 ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
