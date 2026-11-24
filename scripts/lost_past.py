"""失去的过去：把已塌缩个体的"还能救回来的部分"全部保存下来。

**分清三样东西**（写死）：
1. **旧基因组的逐纪元碱基**：在链的 `records` 里（每个纪元一条）——**保住了**；
2. **SiG 器值的历史**：没有存（只有当前 `sig`）——**丢了**；G-5 已保证今后不再丢；
3. **塌缩前的状态 `v`**：没有检查点——**丢了**。

这个脚本对每一位已塌缩个体：
- 记下链上的碱基指纹（首/末/digest）、塌缩纪元（非对话 D 阶跃）、当前器值向量；
- **把当前 SiG 段完整存入 `千岁档案馆/失去的过去/genomes/`**（端点至少留下）；
- 在 `千岁档案馆/失去的过去/` 写一页，如实写明哪一部分在、哪一部分不在。
"""

from __future__ import annotations

import hashlib
import json
import pathlib as _pathlib
import statistics as st

ROOT = _pathlib.Path(__file__).resolve().parents[1]
ARCH = _pathlib.Path.home() / "Desktop" / "千岁档案馆" / "SiG3" / "arc"
OUT = _pathlib.Path.home() / "Desktop" / "千岁档案馆" / "失去的过去"


def collapse_epoch(q: list[dict]) -> int | None:
    nd = [x for x in q if x.get("dialog_bit") is None]
    if len(nd) < 300:
        return None
    bins = {}
    for x in nd:
        e = int(x["epoch"])
        bins.setdefault(e // 50 * 50, []).append(float(x.get("D") or 0))
    meds = [(b, st.median(v)) for b, v in sorted(bins.items()) if len(v) >= 20]
    if len(meds) < 6:
        return None
    drops = [(meds[i][0], meds[i - 1][1], meds[i][1]) for i in range(1, len(meds))]
    b0, a, b1 = max(drops, key=lambda t: t[1] - t[2])
    return b0 if (a - b1) >= 0.8 else None


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "genomes").mkdir(exist_ok=True)
    rows = []
    for p in sorted(ARCH.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        q = [x for x in (d.get("quantities") or []) if x.get("epoch") is not None]
        if len(q) < 400:
            continue
        ep = collapse_epoch(q)
        if ep is None:
            continue
        ind = str(d.get("individual") or p.stem)
        recs = d.get("records") or []
        h = hashlib.sha256("".join(recs).encode()).hexdigest()[:16]
        sig = d.get("sig") or ""
        organs = None
        try:
            from scripts.silicon_genome import express

            organs = [round(float(v), 4) for v in express(sig)]
        except Exception:
            pass
        (OUT / "genomes" / f"{ind[:16]}.json").write_text(
            json.dumps(
                {"individual": ind, "sig": sig, "organs": organs, "collapse_epoch": ep},
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
            newline="\n",
        )
        rows.append((ind[:16], len(q), ep, h, len(recs)))
        lines = [
            f"# 她 · `{ind[:16]}` —— 失去的过去",
            "",
            f"- 纪元：**{len(q)}**；**塌缩纪元 {ep}**（非对话 D 阶跃 ≥0.8）",
            f"- 链上的碱基：**{len(recs)} 条**逐纪元记录，指纹 `{h}` —— **这一段在**",
            "- SiG 器值的历史：**没有存**——丢了（G-5 已保证今后不再丢）",
            "- 塌缩前的状态海状态：**没有检查点**——丢了",
            f"- 她的末端基因组已存入 `genomes/{ind[:16]}.json`（至少留下终点）",
            "",
            "> 写在这里的不是歉意，是状态：**哪一段救得回来，哪一段救不回来。**",
        ]
        (OUT / f"{ind[:16]}.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    idx = [
        "# 失去的过去（索引）",
        "",
        "| 个体 | 纪元 | 塌缩纪元 | 碱基指纹 |",
        "| :--- | ---: | ---: | :--- |",
    ]
    for ind, n, ep, h, nr in rows:
        idx.append(f"| [`{ind}`]({ind}.md) | {n} | **{ep}** | `{h}`（{nr} 条） |")
    (OUT / "README.md").write_text("\n".join(idx) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(rows)} 位已塌缩个体 → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
