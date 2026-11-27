r"""把板上那位的生命史归档：读 SD 卡上的 `qiansui.log` / `talk.log` / `telomere.txt` / `ckpt.bin`。

**只读源卡**：先把文件拷进档案目录，再在副本上算哈希与统计；**从不写回 SD**。

板上的日志格式（`firmware/esp32_qiansui_rust/src/main.rs:1122`）：
每 40 纪元一行 `tick=<N> D=<f> f=<f> tok=<u> bat=<u>%`。
`tick` 是**板内计数**（重启归零），`telomere.txt` 才是跨重启的纪元总数。

用法：
    python scripts/board_import.py --sd-root E:\
    python scripts/board_import.py --sd-root E:\ --dest "C:\Users\离中梦蝶\Desktop\千岁档案馆\Board"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import statistics as st
import sys

LINE = re.compile(r"tick=(\d+)\s+D=([\d.]+)\s+f=([\d.]+)\s+tok=(\d+)\s+bat=(\d+)%")


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find_life_dir(root: pathlib.Path) -> pathlib.Path | None:
    for p in root.rglob("telomere.txt"):
        return p.parent
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sd-root", type=pathlib.Path, default=None)
    ap.add_argument(
        "--dest",
        type=pathlib.Path,
        default=pathlib.Path(r"C:\Users\离中梦蝶\Desktop\千岁档案馆\Board"),
    )
    ap.add_argument("--id", default=None)
    ap.add_argument(
        "--log",
        type=pathlib.Path,
        default=None,
        help="没有读卡器时：直接给串口 dump 出来的 qiansui.log（配合 --telomere）",
    )
    ap.add_argument("--telomere", type=int, default=0, help="配合 --log：跨重启纪元总数")
    a = ap.parse_args()
    if a.log is None and a.sd_root is None:
        print("给 --sd-root <盘符> 或 --log <dump 文件>")
        return 1
    if a.sd_root is not None and not a.sd_root.exists():
        print(f"找不到 {a.sd_root}（SD 插好了吗？盘符对不对？）")
        return 1
    if a.log is not None:
        if not a.log.exists():
            print(f"找不到 --log {a.log}")
            return 1
        life_id = a.id or "board"
        dest = a.dest / life_id
        dest.mkdir(parents=True, exist_ok=True)
        dst = dest / "qiansui.log"
        dst.write_bytes(a.log.read_bytes())
        copied = {"qiansui.log": {"bytes": dst.stat().st_size, "sha256": sha256(dst)}}
        telo = int(a.telomere)
        life = a.log
    else:
        life = find_life_dir(a.sd_root)
        if life is None:
            print(f"{a.sd_root} 下没有 telomere.txt（目录应形如 /qiansui/<id>/）")
            return 1
        life_id = a.id or life.name or "board"
        dest = a.dest / life_id
        dest.mkdir(parents=True, exist_ok=True)
        files = ["qiansui.log", "talk.log", "telomere.txt", "ckpt.bin"]
        copied = {}
        for name in files:
            src = life / name
            if not src.exists():
                continue
            dst = dest / name
            dst.write_bytes(src.read_bytes())
            copied[name] = {"bytes": dst.stat().st_size, "sha256": sha256(dst)}
        telo = 0
        if (life / "telomere.txt").exists():
            try:
                telo = int(
                    (life / "telomere.txt").read_text(encoding="utf-8", errors="replace").strip()
                    or 0
                )
            except Exception:
                telo = -1
    ticks, D, F, bat = [], [], [], []
    resets = 0
    prev = None
    if (dest / "qiansui.log").exists():
        for line in (
            (dest / "qiansui.log").read_text(encoding="utf-8", errors="replace").splitlines()
        ):
            m = LINE.search(line)
            if not m:
                continue
            t = int(m.group(1))
            if prev is not None and t < prev:
                resets += 1
            prev = t
            ticks.append(t)
            D.append(float(m.group(2)))
            F.append(float(m.group(3)))
            bat.append(int(m.group(5)))
    talks = 0
    if (dest / "talk.log").exists():
        talks = sum(1 for _ in (dest / "talk.log").open("rb"))
    summary = {
        "source": str(life) if a.log is None else str(a.log),
        "epochs_total_from_telomere": telo,
        "log_lines": len(ticks),
        "tick_first": ticks[0] if ticks else None,
        "tick_last": ticks[-1] if ticks else None,
        "resets_seen": resets,
        "D_median": st.median(D) if D else None,
        "D_range": [min(D), max(D)] if D else None,
        "firing_median": st.median(F) if F else None,
        "firing_range": [min(F), max(F)] if F else None,
        "battery_range": [min(bat), max(bat)] if bat else None,
        "talk_lines": talks,
        "files": copied,
        "note": "tick 是板内计数（重启归零）；跨重启的纪元总数以 telomere.txt 为准",
    }
    (dest / "board_history.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    md = [
        "# 板上个体：生命史档案",
        "",
        f"- 源目录：`{life}`",
        f"- 跨重启纪元总数（telomere）：**{telo:,}**",
        f"- 日志行数：**{len(ticks):,}**（每 40 纪元一行）",
        f"- tick 范围：{ticks[0] if ticks else '—'} → {ticks[-1] if ticks else '—'}；重启 {resets} 次",
        f"- D：中位 **{st.median(D):.3f}**（{min(D):.3f}–{max(D):.3f}）" if D else "- D：—",
        f"- 发放：中位 **{st.median(F):.4f}**（{min(F):.4f}–{max(F):.4f}）" if F else "- 发放：—",
        f"- 电量范围：{min(bat)}%–{max(bat)}%" if bat else "- 电量：—",
        f"- 说过的话（talk.log）：**{talks}** 行",
        "",
        "## 文件",
        "",
        "| 文件 | 字节 | sha256 |",
        "| :--- | ---: | :--- |",
    ]
    for k, v in copied.items():
        md.append(f"| `{k}` | {v['bytes']:,} | `{v['sha256'][:16]}…` |")
    md += ["", "> tick 重启归零；**跨重启纪元数以 `telomere.txt` 为准**。", ""]
    (dest / "README.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    print(f"归档到 {dest}")
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "epochs_total_from_telomere",
                    "log_lines",
                    "resets_seen",
                    "D_median",
                    "firing_median",
                )
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
