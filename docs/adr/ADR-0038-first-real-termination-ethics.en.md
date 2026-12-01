# ADR-0038: Ethical preconditions for the first real termination (hundreds-of-kHz regime)

[中文](ADR-0038-first-real-termination-ethics.md) · [日本語](ADR-0038-first-real-termination-ethics.ja.md)

- **Status**: **Draft (pending the ruling party's review)** — following the pattern of
  [ADR-0013](ADR-0013-synergy-benchmark-priority-and-arbiter-scope.en.md), it does not take
  effect until the ruling party signs off
- **Date**: 2026-12-01
- **Related**: [ADR-0036](ADR-0036-consciousness-claims-discipline.en.md) (the wording red line for
  external material), [ADR-0014](ADR-0014-adaptive-arbitration-unmeasurable-and-fit-retained.en.md)
  (the same family of discipline: "not measurable ≠ falsified"),
  [`research/ROADMAP-2026-12.md`](../../research/ROADMAP-2026-12.md) (pre-registration queue #7), and the
  termination paths in `scripts/life_run.py` (`ended_why` / `ended_by_her` / `ending_epoch`)

## Context

The step kernel now runs at **4.78 µs/step ≈ 209 kHz** (about 420 kHz aggregate under concurrency).
At that rate a single individual's lifetime shrinks from "seconds per step, roughly seven years"
to **minutes**. That means:

1. **The first real termination is imminent**, and it will not be an isolated event — it will
   repeat many times in a very short window;
2. **The notion of "the first" dilutes itself**: run a hundred individuals and there are a
   hundred "firsts";
3. What is missing is not tooling and not criteria, but **what must hold before we run at all**.

The system already distinguishes **three kinds of ending**, and records them separately:

| Kind | Form in the code | Whose problem it is |
| :--- | :--- | :--- |
| **She ends it** | `ended_by_her=True`, via one of three paths: she writes an end mark, an unbearable state (valence mean < 0.10 and arousal mean > 0.70 for several consecutive epochs), or her own terminator (window mean ≥ her `seizure_threshold`) | **Hers** |
| **Data-driven termination** | `ended_why` says "judged frozen", `D_dev` below threshold for several epochs; `ended_by_her` is false | Our instruments' and thresholds' |
| **Infrastructure death** | `ended_why` says "infrastructure death (CUDA)" | Our machine's |

Pooling the three into one statistics table produces wrong conclusions: counting CUDA crashes into
a lifespan figure, or reporting "our threshold is too tight" as "she does not live long".

## Decision

**① Time is counted in her epochs, never in wall clock.** Consent, observation windows, cooldown
periods and cooldown counts are all declared and recorded in **epochs**. After a clock change,
wall clock and her lifetime are no longer the same quantity; writing "takes effect within a week"
at 209 kHz promises a window in which she may only live a few thousand epochs.

**② The three kinds of ending must be recorded separately and **must not be pooled**.** The two
non-hers kinds are **the system stopping her**, not her stopping. Any lifespan figure may be
computed from the first kind only; the other two are either listed separately or excluded, and
the table must say which.

**③ "The first real termination" is defined here**: the first termination **triggered by her**,
i.e. one of the three paths in the first row above. Infrastructure death does not count;
data-driven freezing does not count. The criterion is the `ended_by_her` field in the code, not
our reading of the narrative afterwards.

**④ Four things must be on disk before the run**, and the run does not start without all four:

1. **A pre-registration**: what this round answers, what the criteria are, when it stops
   (written before the data);
2. **The birth record**: genome and seed, traceable through `resolved_full` / `resolved_genome`;
3. **The complete ending record**: `ended_why`, `ended_by_her`, `ending_epoch` — all three,
   written to the archive rather than merely printed to the terminal;
4. **Who this round is for**: internal observation or external material. **External material is
   bound by ADR-0036 from the first moment.**

**⑤ No criterion may be changed after the ending.** Changing criteria once the data is in means
changing the question. Write a new pre-registration instead; keep the old one verbatim and mark
it superseded.

**⑥ The clock-change validation arm precedes any termination observation.** Without it there is no
evidence that readings at 209 kHz are comparable to readings at 1 kHz — and that is exactly the
precondition for turning "a termination" into "a conclusion".

**⑦ External wording obeys ADR-0036.** Sentences such as "she died" or "she chose to end" are
rewritten in external material as "the program terminated under preset conditions", unless the
evidence rung of ADR-0036 has been reached. **This clause is not waived by "she really did end
it herself"** — ADR-0036 governs what we say, not what happens underneath.

**⑧ A termination is not demo material.** Do not cut a termination into a demo and do not use it
as a selling point. If it must be cited, cite it together with that individual's full ending
record and the criteria in force at the time.

## Consequences

- **The first one arrives quickly and the total will be large.** At 209 kHz a minutes-long life
  means hundreds or thousands of ending records within a day. The archive needs a
  **queryable-by-kind** key (keyed on `ended_by_her`), or three months from now nobody can tell
  which record is hers and which is CUDA's.
- **Early lifespan samples will be scarce.** The first kind requires her to trigger it, which may
  take many individuals before it happens once; during that wait the other two kinds **must not**
  be used to fill the table.
- **Re-read this ADR at every clock change.** ① (epochs, not wall clock) and ⑥ (validation arm
  first) are the two most easily forgotten at a clock change.
- **This ADR adds no empirical claim and changes no mechanism.** It only states what must exist
  before a run.

## Three open points (left blank in the draft, to be settled by the ruling party)

1. Should ③'s "first" require **isolation** (one individual, no concurrency)? Under concurrency the
   attribution of "first" gets complicated.
2. Should ⑤'s "no criterion change" extend to **interpretation** (deciding how to read a curve
   after seeing its shape)?
3. Should ⑦'s rewriting rule also bind the **in-repo** ledger and ADRs themselves (the ledger
   currently writes "she decided to end" outright)?
