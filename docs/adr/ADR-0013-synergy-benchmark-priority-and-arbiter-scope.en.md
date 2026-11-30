# ADR-0013: the synergy benchmark becomes P0, the shared-interface plan is rejected, three-way mixing stays in phase five

[中文](ADR-0013-synergy-benchmark-priority-and-arbiter-scope.md) · [日本語](ADR-0013-synergy-benchmark-priority-and-arbiter-scope.ja.md)

- **Status**: Accepted · **experiments closed 2026-10-24** (see "Implementation outcome")
- **Date**: 2026-10-18 (ruling) · 2026-10-24 (recorded)
- **Related**: plan §12.7 (external references); [`sweep_results/arbiter_synergy_task_spec.md`](../../sweep_results/arbiter_synergy_task_spec.md) (task spec and criterion evolution); [research/arbiter](../../research/arbiter/README.en.md) (implementation and results); [ADR-0010](ADR-0010-eprop-quadratic-storage-and-trace-propagation.en.md)

## Context

The P4 paper-skeleton discussion put two proposals on the table that would change the roadmap:

1. **A shared interface**: let Hebbian and e-prop cooperate through an explicit shared interface rather than sharing one weight tensor;
2. **Move priority forward**: pull phase five's three-way mixing and scheduling dimension into the current phase.

Both touch the semantic boundary of the word "synergy". Without pinning it down, every later
"synergy" number mixes two different mechanisms with different falsifiability.

## Decision

**① The shared-interface plan is rejected.** It is a semantic distortion: it measures a bridge
between two representations, not two rules cooperating on the same set of synapses. It survives
**only as a clearly labelled counterfactual arm**, and must never be presented alongside the
native-point results.

**② Priority inverted: the synergy benchmark is P0.** The benchmark's point is the **native point
of Hebbian ↔ e-prop** — the weight the two lines already share (input → hidden). The original
criterion was "each alone fails, only the mixture works". The e-prop ↔ R-STDP counterfactual arm
comes **after** the benchmark, and is designed once benchmark results exist.

**③ Three-way mixing and the scheduling dimension stay in phase five.** They are not pulled
forward because the benchmark needs them.

**④ Retained**: the test infrastructure that passes 43 tests stays; the per-row cosine and
retention **joint reporting** of conflict adjudication stays.

## Consequences

- **The native point's shape is set by the task**: sMNIST feeds one row of pixels per step, so the
  shared weight is `28 → 256`, not static MNIST's `784 → 256`. This is not a smaller model; it is
  what the task's form dictates.
- **Criterion evolution must leave a trace**: the original criterion demanded "H alone fails,
  E alone fails", and measurement refuted it — pure Hebbian lifted the Fisher ratio from 0.309 to
  0.472. On 2026-10-18 it was replaced by the **synergy-margin criterion**
  (`Fisher(MIX) − max(Fisher(H), Fisher(E)) ≥ δ = 0.05`), written **before any MIX number was seen**.
  Changing a criterion without recording it in an ADR leaves later readers unable to explain why
  the conclusion changed.
- **The counterfactual arm does not disappear, it gets labelled**: the shared-interface route can
  still be run, results must be written as counterfactual, and it may not be used to answer
  "does synergy hold".
- **Phase five's boundary stays clean**: three-way mixing and the scheduling dimension appear in
  no experiment of the current phase.

⚠️ This ADR fixes the rulings and the boundaries that follow; it adds no empirical claim. The
benchmark's own numbers live in
[`sweep_results/arbiter_synergy_task_spec.md`](../../sweep_results/arbiter_synergy_task_spec.md)
and the results directory.

## Implementation outcome (closed 2026-10-24)

⚠️ **Written after the data**: this records execution and the terminal state only. It changes
neither the three decisions above nor any criterion text.

### Baseline (v3, five seeds)

| Arm | Fisher | Synergy |
| :--- | ---: | :--- |
| H | 0.472 | — |
| E | 0.331 | — |
| **MIX (fixed 50/50)** | **0.651** | **+0.179** (δ = 0.05; both criteria pass) |

### The adaptive arm never ran: no objective passed its own pre-check

The ruling was pre-registered first (2026-10-24); then two candidate objectives were tested, and
each failed its own check:

| Candidate | Check | Result |
| :--- | :--- | :--- |
| Fisher directly as the objective | α sweep on 8 / 50 / 200 / 800-step probes | Range 0.026–0.039, not growing with steps and not monotone in α ⇒ **noise**. Seeing α's effect needs a probe close to a full run (37,480 steps) ⇒ 32 evaluations ≈ 7 h, 15× over budget |
| Continuous proxy (mean cosine to both arms) | Spearman ρ ≥ 0.5 against Fisher, positive direction | **Peaks at α = 0.9** (Fisher peaks at 0.5); worse, α = 0 and α = 1 give the same value 0.501 while the two endpoints differ by 0.14 in Fisher ⇒ **no resolution where it matters** |

⇒ The accurate wording at the time was "**not measurable**", never "falsified" (see
[ADR-0014](ADR-0014-adaptive-arbitration-unmeasurable-and-fit-retained.en.md)).

### That evening: R1 / R2 (each pre-registered **before** its data)

| α (R1, static) | median Fisher | [q1, q3] |
| ---: | ---: | :--- |
| 0.3 | 0.3640 | [0.3606, 0.4501] |
| 0.4 | 0.5767 | [0.5631, 0.6270] |
| **0.5** | **0.6506** | [0.6356, 0.6515] |
| 0.6 | 0.6430 | [0.6388, 0.6432] |
| 0.7 | 0.6211 | [0.6044, 0.6219] |

- **R1 (static optimal α)**: α\* = **0.5**, 5/5 seeds clear the gate ⇒ per the pre-registered
  branch, the conclusion is "**equal-proportion mixing is optimal on this benchmark**".
  ⚠️ The paired 0.6 − 0.5 median is −0.008 with overlapping intervals, i.e. **statistically
  indistinguishable**; both sentences must be written together.
- **R2 (slow adaptation: α(t) rides the routine validation, zero extra training cost)**:
  0.6417 [0.6390, 0.6428]; same-split control (α ≡ 0.5) 0.6323. Paired **+0.0029 < δ = 0.05
  ⇒ fails**; versus MIX_frozen it is −0.0087. Trajectory: all five seeds drove α **monotonically
  to the upper bound 0.75–0.80** — the slow drift chased the *instantaneous* validation signal
  during training, **the opposite direction** from R1's static optimum.

### Closed

Per the pre-registered cap — "**two arms only**; no third rescue arm after R1/R2":

> **On this benchmark, no adaptive arbitration scheme beats fixed 50/50 mixing; the static
> optimum itself is 0.5.**

This is a **measured negative**, no longer "not measurable". P4 closes as a methodology paper.

### Disposition of the two carry-overs this ADR promised

1. **`Decision ②`: the e-prop ↔ R-STDP counterfactual arm "comes after the baseline, designed
   once baseline results exist".** The baseline results exist and the adaptive question is closed
   ⇒ **its design precondition is met, yet it has never been designed or run.** It is not a
   "rescue arm" (the two-arm cap does not cover it) but an independent counterfactual experiment;
   per `Decision ①` it **may never enter the main conclusion**. Current state: **not done, and
   blocking nothing**.
2. **`Decision ③` "three-way mixing and the scheduling dimension stay in phase five"**: still
   holds; untouched by this line.
