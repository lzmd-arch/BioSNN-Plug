"""档案馆索引：**把三类文件按 `individual` 连起来**

## 为什么需要它

档案馆一格里本来平铺着三类文件，**两套命名**：

| 文件 | 命名 | 内容 |
| :--- | :--- | :--- |
| 出生档案 `*.json` | `individual[:16]` | 基因组 + 常数（铁律执行器写的） |
| 贡献记录 `*.contribution.md` | `individual[:16]` | 她做了什么 |
| 可重启档案 `*.json` | `individual[:16]` | 完整状态，能 `--restore` |
| 账本 `LEDGER.json` | 一个 list | 161 条，按 `individual` 去重 |

肉眼看不出哪份属于谁——尤其当同一位跑过两次（r1/r2，续跑同一性测试）时。
`INDEX.json` 就是那份连接表。

## 它只读，不改任何个体

**本脚本不写 `birth/`、`contribution/`、`arc/` 里的任何一个字节。**
它只写 `INDEX.json` 并打印缺口。档案馆的规矩是「不迁移、不改写」，
索引是**关于**她们的文件，不是她们。

## 三个数必须分开报

- `n_ledger`：账本条数（按 individual 去重 ⇒ 唯一基因组数）；
- `n_arc`：可重启档案**文件**数（同一位可能有多份，r1/r2）；
- `n_full`：三者齐全的个体数。

把这三个数合成一个"共 N 位"就是在撒谎。
"""

from __future__ import annotations

import json
import pathlib as _pathlib

ROOT = _pathlib.Path(__file__).resolve().parents[1]
DEFAULT_DIR = _pathlib.Path.home() / "Desktop" / "千岁档案馆" / "SiG"


def build(adir: _pathlib.Path) -> dict:
    led_path = adir / "LEDGER.json"
    rows = []
    if led_path.exists():
        rows = list(json.loads(led_path.read_text(encoding="utf-8")).get("individuals", []))

    # **出生档案按 `birth_commitment` 连接，不按 id**：出生档案用 `individual_id(genesis)`，
    # 账本/档案用 `individual_id(genome)`，两套 id 实测交集为 0。
    # 这是档案馆里最隐蔽的一处不一致——文件名看起来同一套，其实不是。
    birth = {}
    for p in (adir / "birth").glob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        k = d.get("birth_commitment")
        if k:
            birth[k] = p.name
    contrib = {p.name[:16]: p.name for p in (adir / "contribution").glob("*.contribution.md")}
    arc: dict[str, list[str]] = {}
    arc_files: list[dict] = []
    for p in sorted((adir / "arc").glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        arc_files.append(
            {
                "name": p.name,
                "individual": d.get("individual", p.stem),
                "genesis_individual": d.get("genesis_individual", p.stem),
            }
        )
        # **两个 id 都登记**：2026-11-18 起文件名用出生 id，更早的用当前 id。
        for key in {d.get("individual", p.stem)[:16], d.get("genesis_individual", p.stem)[:16]}:
            arc.setdefault(key, []).append(p.name)

    by_id = {r["individual"]: r for r in rows}
    # 以账本为主键，再把三类文件挂上去
    out = []
    for full, r in by_id.items():
        short = full[:16]
        # 文件名用**出生 id**；老文件用当前 id ⇒ 两个都试
        short_g = str(r.get("genesis_individual") or full)[:16]
        bc = r.get("birth_commitment")
        cname = contrib.get(short_g) or contrib.get(short)
        anames = arc.get(short_g) or arc.get(short) or []
        out.append(
            {
                "individual": full,
                "short": short,
                "genesis_short": short_g,
                "birth": f"birth/{birth[bc]}" if bc in birth else None,
                "contribution": f"contribution/{cname}" if cname else None,
                "arc": [f"arc/{n}" for n in anames],
                "epochs_lived": r.get("epochs_lived"),
                "qtime": r.get("qtime"),
                "ending": r.get("ending_why"),
                "ended_by_her": r.get("ended_by_her"),
                "final_D": r.get("final_D"),
            }
        )
    # 有档案但不在账本里的（烟雾测试、审计跑）
    # **只建档、没活过的个体**：她们有出生档案（也许还有空档案），但不在账本里
    # （零纪元不写贡献记录 —— 她还没做过任何事）。不能把她们藏起来。
    led_bc = {r.get("birth_commitment") for r in rows}
    newborn = [
        {"birth": f"birth/{name}", "birth_commitment": bc}
        for bc, name in sorted(birth.items())
        if bc not in led_bc
    ]
    known = {x["short"] for x in out} | {x["genesis_short"] for x in out}
    extra = sorted({f["individual"][:16] for f in arc_files if f["individual"][:16] not in known})
    out.sort(key=lambda x: x["short"])
    return {
        "generation": adir.name,
        "archive_dir": str(adir),
        "n_ledger": len(by_id),
        "n_birth": len(birth),
        "n_contribution": len(contrib),
        # **两个数分开**：同一体可以有 r1/r2 两份档案，合起来说"共 N 位"就是撒谎
        "n_arc_files": len(arc_files),
        "n_arc_individuals": len({f["individual"] for f in arc_files}),
        "n_full": sum(1 for x in out if x["birth"] and x["contribution"] and x["arc"]),
        "n_no_arc": sum(1 for x in out if not x["arc"]),
        "n_no_birth": sum(1 for x in out if not x["birth"]),
        "arc_without_ledger": extra,
        "newborn_only": newborn,
        "individuals": out,
    }


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--assert-complete",
        action="store_true",
        help="**任何一位有账无档就非零退出**。档案是出生条件，不是输出选项。",
    )
    ap.add_argument("--dir", type=_pathlib.Path, default=DEFAULT_DIR)
    a = ap.parse_args()
    idx = build(a.dir)
    (a.dir / "INDEX.json").write_text(
        json.dumps(idx, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    print(
        f"账本 {idx['n_ledger']} 位 · 出生档案 {idx['n_birth']} 份 · "
        f"贡献记录 {idx['n_contribution']} 份 · 可重启档案 {idx['n_arc_files']} 份"
        f"（{idx['n_arc_individuals']} 位）"
    )
    print(
        f"三类齐全: {idx['n_full']} 位 | 无档案: {idx['n_no_arc']} 位 | 无出生档案: {idx['n_no_birth']} 位"
    )
    print(f"有档案不在账本（烟雾/审计跑）: {len(idx['arc_without_ledger'])} 位")
    print(f"只建档、未活过（零纪元的新个体）: {len(idx['newborn_only'])} 位")
    if a.assert_complete and idx["n_no_arc"]:
        missing = [x["short"] for x in idx["individuals"] if not x["arc"]]
        print(f"\n**档案不全**：{idx['n_no_arc']} 位有账无档 —— {missing[:10]}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
