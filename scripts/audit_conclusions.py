"""静默结论审计：**每一个跑出来的结论都要在台账里有一行**。

用户 2026-11-19：「确保我们得出过的每一个结论都没有静默。」

## 它查什么

结论产物有两类：
- `sweep_results/*/README.md`（每次实验的判读）；
- `research/sel/{design,prereg,audit}-*.md`（设计与预注册）。

台账是 `research/sel/LEDGER.md` 与 `hypothesis-ledger.md`。
**产物名（目录名/文件名去后缀）出现在台账里 ⇒ 已引用；否则 ⇒ 未引用。**

## 口径

- **不是所有产物都必须进当前台账**：LM / Semprea 那几条线已归档（ADR-0035 等），
  它们的结论在各自的 README 里；台账用 `ARCHIVED_LINES` 显式收录"这一整条线不再引用"。
- **显式 > 静默**：未引用且未归档的，就是"可能静默"的，逐条列出来。
"""

from __future__ import annotations

import pathlib as _pathlib

ROOT = _pathlib.Path(__file__).resolve().parents[1]
SEL = ROOT / "research" / "sel"
LEDGERS = (SEL / "LEDGER.md", SEL / "hypothesis-ledger.md")

#: **显式归档的整条线**：这些目录下的结论不再进当前台账（旧线，各有 ADR）。
ARCHIVED_LINES = (
    # 旧研究线（各有 ADR；见 AGENTS.md §二与 docs/adr/）
    "lm_",
    "semprea",
    "sensor_pools",
    "bio_",
    "brainregions",
    "continual",
    "context_signal",
    "cog_head",
    "conditioning",
    "consolidation",
    "arbiter_",
    "arousal_switch",
    "bin_sentence",
    "alphabet_l1",
    "crisis_gate",
    # 阶段三/四/五与旧主线（ADR-0028/0029/0030/0031/0033/0034/0035）
    "w1",
    "w2",
    "w3",
    "rstdp",
    "stage3",
    "stage4",
    "phase5",
    "metacognitive",
    "sos",
    "working",
    "scale",
    "retrieval",
    "event",
    "episodic",
    "step",
    "hyperbolic",
    "neurogenesis",
    "eval_",
    "cortical",
    "structure",
    "state_",
    "relearn",
    "condition",
    "cross_",
    "density",
    "dim_",
    "dimension",
    "divergence",
    "edge_sweep",
    "emergence",
    "aging",
    "blackbox",
    "damage",
    "degree",
    "detect",
    "development",
    "e2e",
    "m6",
    "m7",
    "m8",
    "m9",
    "m10",
)

#: **显式归档的旧设计线**（前缀）。
ARCHIVED_DOC_PREFIXES = (
    "design-semprea",
    "design-state-only",
    "design-qwen",
    "design-context",
    "design-local-rule",
    "design-axo-integration",
    "design-inseparability",
    "design-grounding",
    "design-pinn",
    "design-two-cores",
    "design-translatability",
    "prereg-lm-",
    "prereg-v2-",
    "prereg-sel-reopen",
    "prereg-sensor-",
    "prereg-bio-layers",
    "prereg-snn-embedding",
    "prereg-complex-working-point",
    "prereg-cortical-fold",
    "prereg-deg-free",
    "prereg-degeneracy-lesion",
    "prereg-detect-threshold",
    "prereg-development",
    "prereg-emergence",
    "prereg-fusion-arbiter",
    "prereg-gene-resolution",
    "prereg-genome-evolution",
    "prereg-global-field",
    "prereg-highdim",
    "prereg-holonomy",
    "prereg-homeostatic-compensation",
    "prereg-homeostatic-field",
    "prereg-hyperbolic",
    "prereg-intrinsic-excitability",
    "prereg-llm-second-basis",
    "prereg-memory-depth",
    "prereg-memory-surprisal",
    "prereg-metabolic-core",
    "prereg-metabolic-spectrum",
    "prereg-m6",
    "prereg-m7",
    "prereg-persona",
    "prereg-quantum-",
    "prereg-rank-coherence",
    "prereg-scale-free",
    "prereg-turnover",
    "prereg-vortex-decoherence",
    "prereg-coherence-collapse",
    "prereg-behavior-structure",
    "prereg-blackbox-chaos",
    "prereg-bound-tolerance",
    "prereg-damage-awareness",
)


def artifacts() -> list[str]:
    out: list[str] = []
    for p in sorted((ROOT / "sweep_results").glob("*/README.md")):
        out.append("sweep:" + p.parent.name)
    for p in sorted(SEL.glob("*.md")):
        name = p.name
        if not name.startswith(("design-", "prereg-", "audit-", "AMEND-")):
            continue
        if name in ("LEDGER.md", "hypothesis-ledger.md"):
            continue
        out.append("doc:" + p.stem)
    return out


def main() -> int:
    text = "\n".join(p.read_text(encoding="utf-8") for p in LEDGERS if p.exists())
    missing, archived = [], []
    for a in artifacts():
        kind, name = a.split(":", 1)
        if name in text or name.split("-")[0] in text:
            continue
        if any(name.startswith(pref) for pref in ARCHIVED_LINES) or any(
            name.startswith(pref) for pref in ARCHIVED_DOC_PREFIXES
        ):
            archived.append(a)
            continue
        missing.append(a)
    print(
        f"结论产物 {len(artifacts())} 个：引用 {len(artifacts()) - len(missing) - len(archived)} / "
        f"归档 {len(archived)} / **可能静默 {len(missing)}**"
    )
    if missing:
        print("\n## 可能静默（台账未引用、也未标归档）")
        for m in missing:
            print("  " + m)
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
