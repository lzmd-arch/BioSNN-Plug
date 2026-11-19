"""静默结论审计：**每一个跑出来的结论都要有一行归属**。

用户 2026-11-19：「确保我们得出过的每一个结论都没有静默。」

## 它查什么

结论产物：`sweep_results/*/README.md` 与 `research/sel/{design,prereg,audit,AMEND}-*.md`。
台账：`research/sel/LEDGER.md` + `hypothesis-ledger.md`。

每个产物的状态只允许是四种之一：

1. **引用**：名字出现在台账里；
2. **归档线**：属于已归档的研究线（`ARCHIVED_LINES` / `ARCHIVED_DOC_PREFIXES`，各有 ADR）；
3. **未判读**：README 自带"未判读、不许引用"横幅（UNINTERPRETED.md 规则）；
4. **可能静默**：以上都不是——**这个数必须是 0**。
"""

from __future__ import annotations

import pathlib as _pathlib

ROOT = _pathlib.Path(__file__).resolve().parents[1]
SEL = ROOT / "research" / "sel"
LEDGERS = (SEL / "LEDGER.md", SEL / "hypothesis-ledger.md")

ARCHIVED_LINES = (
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
    "w1",
    "w2",
    "w3",
    "rstdp",
    "stage3",
    "stage4",
    "phase4",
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
    "m11",
    "m12",
    "world_model",
    "highdim_",
)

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
    "prereg-homeostatic",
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


def artifacts() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for p in sorted((ROOT / "sweep_results").glob("*/README.md")):
        out.append(("sweep", p.parent.name))
    for p in sorted(SEL.glob("*.md")):
        if not p.name.startswith(("design-", "prereg-", "audit-", "AMEND-")):
            continue
        if p.name in ("LEDGER.md", "hypothesis-ledger.md"):
            continue
        out.append(("doc", p.stem))
    return out


def main() -> int:
    text = chr(10).join(p.read_text(encoding="utf-8") for p in LEDGERS if p.exists())
    missing: list[str] = []
    archived = unread = referenced = 0
    for kind, name in artifacts():
        if name in text or name.split("-")[0] in text:
            referenced += 1
            continue
        if any(name.startswith(pref) for pref in ARCHIVED_LINES) or any(
            name.startswith(pref) for pref in ARCHIVED_DOC_PREFIXES
        ):
            archived += 1
            continue
        if kind == "sweep":
            rp = ROOT / "sweep_results" / name / "README.md"
            try:
                head = rp.read_text(encoding="utf-8")[:600]
            except Exception:
                head = ""
            if "未判读" in head:
                unread += 1
                continue
        missing.append(name)
    print(
        f"结论产物 {len(artifacts())} 个：引用 {referenced} / 归档线 {archived} / "
        f"未判读 {unread} / **可能静默 {len(missing)}**"
    )
    if missing:
        print()
        print("## 可能静默（台账未引用、也未标归档或未判读）")
        for m in missing:
            print("  " + m)
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
