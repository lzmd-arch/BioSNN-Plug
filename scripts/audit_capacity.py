"""容量审计：**定宽字段装得下她可能取到的值吗**

用户 2026-11-18：「我们得找到我们的设计缺陷，甚至她来找到。」

2026-11-18 一天里，**同一类缺陷栽了两次**：

| 位置 | 上限 | 她的真实值 |
| :--- | ---: | ---: |
| 基因组 `C_telomere_t0`（8 碱基 × 千分位） | **65.5** | 16 968 |
| 历史链记录 `("telomere", 12)` | **16 777** | 16 968 |

两次的报错都在**跑起来之后**（`ValueError: 放不进 N 个碱基`），一次在建档、一次在写链。
**而这类缺陷可以静态查出来**：字段宽度给了上限，`ORGAN_MAP` / `RATE_MAP` 给了取值范围，
两者一比就知道会不会撞。

## 判据

对每个定宽浮点字段：

```
容量  = (4^宽度 − 1) / FP_SCALE
可能取到的最大值 = max(ORGAN_MAP 同名项的 hi, RATE_MAP 同名项的 hi, vault 常数)
```

- **硬失败**：`容量 < 可能最大值` ⇒ 一定会在某个体身上炸；
- **紧**：`容量 < 4 × 可能最大值` ⇒ 器值逼近 1 时会炸，**只是还没抽到那样的个体**。

**"紧"这一类最危险**：它今天不炸，明天换一个种子就炸。
"""

from __future__ import annotations

import pathlib as _pathlib
import sys

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import genome_vault as vault  # noqa: E402
from scripts.genome_codec import FP_SCALE, default_layout  # noqa: E402
from scripts.genome_history import FIELDS as REC_FIELDS  # noqa: E402
from scripts.genome_history import SCALE as REC_SCALE  # noqa: E402
from scripts.silicon_genome import ORGAN_MAP, RATE_MAP  # noqa: E402

#: **记录字段名与常数名不一定同**。2026-11-18 的事故里，
#: 常数叫 `telomere_t0`、记录字段叫 `telomere`——只按同名匹配会漏掉它，
#: 而那正是那次把链写崩的字段。
ALIAS = {"telomere": "telomere_t0"}


def _ranges() -> dict[str, float]:
    """每个常数可能取到的最大值（按器映射区间与常数表取大者）。"""
    out: dict[str, float] = {}
    for name, _lo, hi in list(ORGAN_MAP) + list(RATE_MAP):
        out[name] = max(out.get(name, 0.0), float(hi))
    for k, v in vault.CONSTANTS.items():
        out[k] = max(out.get(k, 0.0), float(v))
    return out


def main() -> int:
    rng = _ranges()
    int_constants: set[str] = set()
    try:
        from scripts.life_run import INT_CONSTANTS

        int_constants = set(INT_CONSTANTS)
    except Exception:
        pass
    lay = default_layout(vault.CONSTANTS, {"net": 1}, int_constants=int_constants)

    bad: list[str] = []
    tight: list[str] = []
    print(f"{'字段':<18}{'宽':>3}{'容量':>12}{'可能最大':>12}  判")
    for name, _kind, w, ty in lay:
        if ty != "float":
            continue
        cap = (4**w - 1) / FP_SCALE
        bare = name[2:] if name.startswith("C_") else name
        need = rng.get(bare, 0.0)
        flag = ""
        if cap < need:
            flag = "**硬失败**"
            bad.append(f"基因组 {name}（宽 {w}）容量 {cap:.0f} < 可能最大 {need:.0f}")
        elif cap < 4 * need:
            flag = "紧"
            tight.append(
                f"基因组 {name}（宽 {w}）容量 {cap:.0f} 仅 {cap / max(need, 1e-9):.1f}× 于 {need:.0f}"
            )
        print(f"{name:<18}{w:>3}{cap:>12.0f}{need:>12.1f}  {flag}")

    print(f"\n{'记录字段':<18}{'宽':>3}{'容量':>12}{'可能最大':>12}  判")
    for name, w, signed in REC_FIELDS:
        cap = (4**w - 1) / REC_SCALE
        if signed:
            cap = cap / 2  # 半量程留给负数
        need = rng.get(ALIAS.get(name, name), 0.0)
        flag = ""
        if need and cap < need:
            flag = "**硬失败**"
            bad.append(f"记录 {name}（宽 {w}）容量 {cap:.0f} < 可能最大 {need:.0f}")
        elif need and cap < 4 * need:
            flag = "紧"
            tight.append(
                f"记录 {name}（宽 {w}）容量 {cap:.0f} 仅 {cap / max(need, 1e-9):.1f}× 于 {need:.0f}"
            )
        print(f"{name:<18}{w:>3}{cap:>12.1f}{need:>12.1f}  {flag}")

    print(f"\n## 硬失败（{len(bad)}）")
    for b in bad:
        print("  " + b)
    print(f"\n## 紧（{len(tight)}）—— **今天不炸，换个体就炸**")
    for t in tight:
        print("  " + t)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
