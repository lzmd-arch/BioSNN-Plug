"""调律（TUNE）：改一个器，频谱怎么动（2026-11-20）。

鸣潮的"调律"是**调节频率即探究本质**。我们的版本只做一半、但可审计：
从档案里的每一次自改写出发，比较**改写前后各 8 纪元**的 `f_peak` 均值，
按器聚合。它回答的是"这个器对她的频率有多少话语权"。

用法：
    python scripts/tune_sensitivity.py
"""

from __future__ import annotations

import glob
import json
import pathlib as _pathlib
import statistics as st

ARCH = _pathlib.Path.home() / "Desktop" / "千岁档案馆" / "SiG3" / "arc"
W = 8


def main() -> int:
    by_organ: dict[int, list[float]] = {}
    n_edits = 0
    for f in glob.glob(str(ARCH / "*.json")):
        try:
            a = json.loads(_pathlib.Path(f).read_text(encoding="utf-8"))
        except Exception:
            continue
        q = {int(x["epoch"]): x for x in (a.get("quantities") or []) if x.get("epoch") is not None}
        for e in a.get("edits") or []:
            if not e or not e.get("applied"):
                continue
            ep = int(e.get("epoch", -1))
            organ = int(e.get("organ", -1))
            pre = [float(q[k].get("f_peak") or 0.0) for k in range(ep - W, ep) if k in q]
            post = [float(q[k].get("f_peak") or 0.0) for k in range(ep + 1, ep + 1 + W) if k in q]
            if len(pre) < 3 or len(post) < 3:
                continue
            by_organ.setdefault(organ, []).append(st.mean(post) - st.mean(pre))
            n_edits += 1
    print(f"改写 {n_edits} 次；按器聚合 Δf_peak（后 {W} − 前 {W} 纪元）：")
    print(f"{'器':>4} {'n':>4} {'Δf_peak 中位':>12}")
    for organ, ds in sorted(by_organ.items()):
        if len(ds) >= 2:
            print(f"{organ:>4} {len(ds):>4} {st.median(ds):>+12.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
