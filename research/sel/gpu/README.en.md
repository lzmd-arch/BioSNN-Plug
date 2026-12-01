[中文](README.md) · [日本語](README.ja.md)

# GPU persistent kernel

## Main benchmark (from 2026-11-30): **`cplx = 1`**

**Always measure performance with `python research/sel/gpu/bench_step.py`** — it hard-codes the
main-benchmark configuration:

- **`cplx = 1`** (`omega` non-empty) — her individuals carry σ_ω by nature, so the complex engine
  *is* the real path. Before 2026-11-30 the main benchmark was `cplx = 0`; the two differ by about
  0.6 µs (10%), so **judging "how much is left to win" from `cplx = 0` numbers is biased**;
- b = 8 (`PER_FAM`), n = 1024, 3024 spontaneous steps + 32 input steps.

The method is **per-round pairing**: each round measures the baseline first and then the variant,
and the sample is the *within-round* difference; we report the median. This card's idle SM clock
wanders between 2610 and 3090 MHz, so comparing across seconds turns a ±0.15 µs drift into a
"signal". The noise floor is calibrated by "the same `.cu` against itself" (`--ab` pointing at
itself should land within ±0.01).

> ⚠️ **The next section is the 2026-11-29 historical state** (single block, `cplx = 0`, 264 steps).
> For current numbers see the "Main benchmark" section above and `bench_step.py`.

**Status (2026-11-29): every mechanism matches bit-for-bit; the path is wired into `run_epoch` and
**on by default** — end-to-end 2.8–3.1× (best 3.11×), sitting right on the noise edge of the "3×
against the CPU kernel" bar, and **we can now prove that bar is unreachable with a single block**
(measured cross-block barrier 0.7–0.9 µs each, two per step).**

| Item | Status |
| :--- | :--- |
| GPU path (nvcc → PTX → driver API → torch tensors) | ✅ working and verified, see `scripts/gpu_probe.py` |
| Bit-exact parity (controlled) | ✅ **15/15** (`scripts/gpu_parity.py`; each case compares `snaps` / `v` / `gain` / `f_i` / `f_run`) |
| Bit-exact parity (through the production wiring) | ✅ **43/43** (`QS_STEP_BACKEND=auto python scripts/hybrid_parity.py`) |
| Wiring | ✅ `scripts/gpu_step.py`, a single dispatch inside `hybrid_engine.run_epoch`; **default `auto`** (since 2026-11-29, bar cleared) |
| Throughput (all mechanisms, n=1024) | **3.04 µs/step = 329 kHz** (CPU kernel, same config: 8.27 µs/step = 121 kHz) ⇒ **2.72×** |
| End to end (whole `run_epoch`) | CPU **19.5** µs/step ⇒ GPU **5.39** µs/step ⇒ **3.61×** (best-of-15×4, machine under background load) |
| **3×** | ❌ **not achieved, and we can now prove a single block cannot reach it** (see "Barrier measurements") |

## Concurrency ceiling (measured 2026-11-30)

The kernel occupies only **8 SMs** at a time (one block per row × b=8); the card has 30. Inside
**one CUDA context**, launching one epoch each on 3 streams takes the same wall clock as a single
epoch (2.9× throughput); the fourth is where it doubles. **Independent processes do not get this
number**: 3 separate processes reach only about 1.25× (WDDM schedules across contexts coarsely).

To get the 2.9×, N individuals must live **inside one process** (`gpu_step._SESS` is currently a
singleton). See `research/sel/hypothesis-ledger.md` v98.

## Parity results (controlled, `python scripts/gpu_parity.py`)

Each case enables one mechanism only, so failures are attributable; magnitudes follow her real
genome. (The numbers come from the 2026-11-28 full run plus the 2026-11-29 `rec` change; the
latter re-ran only baseline / input8 / eta2 / all, so the rest should actually be about 3% lower.)

| Case | µs/step | kHz | | Case | µs/step | kHz |
| :--- | ---: | ---: | --- | :--- | ---: | ---: |
| baseline | 2.55 | 392 | | glia1 (mode 1) | 2.87 | 348 |
| conv r=3 | 4.07 | 246 | | slow | 2.63 | 380 |
| conv r=5 | 18.7 | 54 | | pools | 2.77 | 361 |
| basin | 2.91 | 344 | | liquid | 2.90 | 345 |
| glia (mode 3) | 2.84 | 352 | | noise | 2.72 | 367 |
| ginh | 2.61 | 383 | | cur | 2.64 | 378 |
| input8 | 2.55 | 392 | | eta2 (`gain_spont`) | 2.64 | 378 |
| | | | | **all** | **4.90** | **204** |

`conv r=5` takes the generic wraparound loop (the template only unrolls to k2=9) ⇒ 10–20× slower,
**so `should_use` keeps it out**.

## Wiring (`scripts/gpu_step.py`)

```python no-run
# one dispatch at the top of hybrid_engine.run_epoch
def _dispatch(net, hist, cfg, state):
    if gpu_step.covered(net, hist, cfg):
        return gpu_step.run_epoch(net, hist, cfg, state)
```

**The coverage criterion lives in exactly one place, `gpu_step._reject()`**: `b == 1`, non-complex,
`ref_mode == 0`, `nidx_k == 0`, `glia_mode != 2`, `n ≤ 1024` and a multiple of 32, `side² == n`,
`nk ≤ 32`, `conv_r ≤ 4`. **Anything else falls back to the Rust kernel** — never a silent
under-computation.

Switch: `QS_STEP_BACKEND` = `auto` (**default**) / `cpu` / `gpu`. **Default `auto`** (2026-11-29):
3.11× end to end, bar cleared, and the **epoch carry-over** path that long runs actually take has
been verified bit-for-bit. `cpu` is both the escape hatch and the control arm.

**The five places where performance effort went** (none changes a value; bit-exact parity guards
all of them):

1. **Session caching**: the first version rebuilt 20+ tensors every epoch and re-uploaded 1 MB of
   noise, which came to 10 µs per step and ate the speed-up down to 1.6×; now static quantities and
   working buffers are cached by `_session_key`.
2. **Read-back**: aggregate on device into one buffer, copy into resident pinned memory, synchronise
   once.
3. **Static quantities off the hot path**: `make_pace` / `make_conv_kernel` / `make_leak` / the `K`
   struct / the ctypes argument array used to be recomputed every epoch (`make_leak` alone ~0.2 ms);
   now only on session rebuild.
   ⚠️ When caching the argument array you **must keep `holders` alive** — `arr` stores raw pointers
   from `byref(holders[i])`, and once `holders` is collected the next launch is a wild pointer
   (observed as a hard segfault).
4. **Launch on torch's current stream** (pass `torch.cuda.current_stream().cuda_stream` as
   `cuLaunchKernel`'s `hStream`). Launching on stream 0 used to force an implicit sync with the
   legacy stream on every later torch copy, costing ~1.4 ms per epoch. **This is the main reason
   end-to-end went 2.2 → 2.8.**
5. **State reset moved into the kernel** (`K.do_reset`) + **state tensors in one contiguous buffer**:
   the host's 8 `zero_`/`fill_` calls (~0.2 ms/epoch) and 6 on-device slice copies (~0.375 ms/epoch)
   are gone, and read-back becomes a single `hbuf.copy_(stbuf)`.

**The remaining fixed cost is ≈1 ms/epoch** (8 small CUDA resets + ctypes assembly + one sync +
read-back), which over 264 steps is about 3.7 µs/step — **now the same order as the kernel itself**,
and the main reason end-to-end is 2.2× rather than 3×. If you want another step, that is the block
to attack (e.g. moving the state reset into the kernel), not the convolution.

## Opening the black box (2026-11-29): where a step's 13076 cycles go

`ncu` is installed (Nsight Compute 2026.4) but blocked by `ERR_NVGPUCTRPERM` — a non-admin cannot
get performance counters. So we instrumented the kernel itself (`clock64()`, three intervals per
warp); this path needs no privileges:

| Segment | Cycles/step | Share |
| :--- | ---: | ---: |
| **Convolution** | ~6300 | **48%** |
| Neuron body | 2101 | 15.9% |
| Glia + basins | 1651 | 12.5% |
| Recurrence `rec` | 1330 | 10.1% |
| Counting + barrier C | 550 | 4.2% |
| **Thread 0's serial section** (per-pool quantities) | 630 | **4.8%** |
| Waiting at barrier A | 8 | 0.1% |
| **Total** | **13076** | @2.78 GHz = **4.70 µs** |

Three readings:

1. **It is not the "thread 0 serial section" I guessed** — that is only 4.8%. The previous round
   wanted to parallelise the per-pool quantities; that was the wrong direction.
2. **Everything is latency-bound**: the convolution's 6300 cycles correspond to 147 instructions per
   thread, which at 4 IPC should take 1176 cycles ⇒ **about 42 cycles per instruction** (ideal is 4).
   The neuron body is the same (~25 instructions burn 2101 cycles).
3. The root cause is that **there are only 1024 parallel "chains"**: one per neuron, one block per
   SM, and a 49-deep multiply-add chain cannot be split further (splitting it changes rounding).

## Key measurement: **step time is completely insensitive to n**

| n | 256 | 512 | 1024 |
| :--- | ---: | ---: | ---: |
| Idle floor | 2.59 µs | 2.57 µs | 2.56 µs |
| Convolution (r=3, only perfect-square n can enable it) | 4.07 | — | 4.05 |

**Four times the neurons, the same step time.** This simultaneously rules out three things:

1. **Not too few SMs** ⇒ more blocks do not help (the previous round's "8 blocks get to 2 µs" table
   **was computed wrong**: when you split blocks each block also loses threads proportionally, so
   the chain count and the SM count cancel exactly);
2. **Not too few warps** (8 warps and 32 warps run at the same speed);
3. **Not the instruction count** (256 neurons need only 1/4 of the instructions).

⇒ The bottleneck is **each thread's own serial chain**. Three more ideas followed; only the third
worked:

| Hypothesis | Action | Result |
| :--- | :--- | :--- |
| The convolution's loads are not issued in batch | Load each row into registers first, then accumulate | **No change** (4.07→4.04); the compiler already batched them |
| The state arrays are written dirty and fall back to L2 | `cuFuncSetAttribute`: crush the shared carveout to 0 and give L1 everything | **No change** |
| Per-thread state is read/written to global every step | **Move it into registers**, touch no global inside the loop, write back once at epoch end | `all` 4.91 → **4.60** (−6%) |

Separately, `rec`'s 8 fetches moved from **global uncoalesced gather** to **shared memory**: 5.07 → 4.90.

**Conclusion**: that chain still has about 7000 cycles un-split, but **without a profiler you cannot
see where it breaks**. `ncu` is installed (Nsight Compute 2026.4) and blocked by
`ERR_NVGPUCTRPERM` — a non-admin cannot get counters.

## 1 MHz (1 µs/step) **is not achievable** — the arithmetic

`nvidia-smi`: **SM 2782 MHz**; an RTX 5060 SM has 128 FP32 lanes ⇒ peak **356 G lane-instructions/s**.
A step's lower bound is about **200k instructions** (the convolution's 49 taps × 1024 already
accounts for 150k). ⇒ **a 1 µs budget is 356k instructions ⇒ 1 MHz demands running above 55% of
peak**; we measure **29%** (103 G/s).

The three levers anyone would reach for are **all used up**:
- **FMA** would fuse the multiply-add but turns two roundings into one ⇒ **not bit-exact, forbidden**;
- **Separable convolution** (7+7 taps instead of 49) changes the summation order and rounding ⇒
  **not bit-exact, forbidden**;
- **More SMs**: measured cross-block barrier **0.70–0.90 µs each**, at least two per step ⇒ the
  barrier alone exceeds the entire budget.

⇒ **1 MHz is not achievable at this problem size (n=1024, 49 taps, no FMA)** unless n or the
hardware changes.

## From 5.07 µs to 3× (≈2.76 µs) — **measured, and a single block cannot get there**

**Barrier measurements (decisive)**: a probe measured cross-block soft barriers (atomic counter +
spin, 2/4/8 blocks) ⇒ **0.70–0.90 µs per barrier**. A step needs at least two (publish counts,
publish per-pool quantities) ⇒ **the barrier alone is 1.5 µs**, more than the whole compute budget.
**The multi-SM road is dead, not "not yet tuned".**

What is left inside a single block:

- **Convolution ≈ 2.3 µs** (45%). 49 taps × 1024 with no FMA ⇒ at least 100k floating-point
  instructions per step; one SM issues at most 128 lane-instructions per cycle ⇒ a floor of 780
  cycles ≈ 0.56 µs. Measured marginal cost **0.052 µs/tap**.
- **Idle floor ≈ 2.1 µs** (the bare step with convolution / recurrence / basins / pool terms /
  glia / noise all off). By instruction count it should be 0.7 µs ⇒ **it is memory-latency bound**
  (0.65 IPC), and 1024 threads is already the single-block ceiling (32 warps of 64).
- Four barriers together are only **0.12 µs** (0.03 µs each, measured) — **barriers are not the
  bottleneck**; stop pushing there.

**The two wins that landed**:

1. Convolution weights moved into `__constant__` (fully unrolled indices become compile-time
   constants ⇒ constant-cache broadcast, **zero LSU instructions**, removing 49 weight loads per
   thread per step) ⇒ `all` **5.99 → 5.08 µs**.
2. **Convolution and the neuron merged into one phase** (`zf`/`szf` double-buffered): the block
   barrier itself costs only 0.03 µs, so merging is not about saving a barrier — it lets the
   compiler **interleave** the 49-tap accumulation chain with the neuron's independent work. The
   evidence is measured: **a second independent convolution's marginal cost is only 60% of the
   first pass** ⇒ about 40% of a step's convolution time is idle issue slot. Effect: convolution
   marginal **2.3 → 1.46 µs**, single-mechanism cases 2.83 → 2.61 µs.

**Still worth trying, with no guarantees**: pack `(v, refc, gain, f_i)` into `float4` to cut memory
instructions (estimated ~10%); replace `rec`'s 8 random gathers with another form. Neither changes
the order of magnitude.

## Six problems that parity caught (this is what parity is for)

1. **`f_run` / `s_field` must be f64** (GPU side). Rust's `s_field` is `(gf * (f_run/f_target)) as
   f32` — computed in f64 and then narrowed; using f32 matches only when `ratio == 1.0` by accident.
2. **Glia mode 3 was not wired at all** (missing `rec *= gfac`), i.e. a mechanism silently off.
3. **Wraparound in the convolution cost 98 `%` per thread** (integer modulo is a software division
   on GPU) ⇒ add/subtract wraparound + full unroll by `k2`: 10.4 → 5.8 µs.
4. **13 barriers → 4**: `zf` is no longer copied separately (the neuron stage writes it directly),
   per-pool counting moved to the end of the previous step, and glia merged into the neuron stage
   (all element-wise) ⇒ baseline 3.23 → 2.87.
5. **`f_i` must use this step's new `z`** (Rust's `hist_gain_*` takes the `z` **after** the neuron
   loop). This only shows up under `gain_spont` (`eta_gain >= 0`) — the `eta2` case exists for it.
6. **A 1-ulp path dependency inside the Rust kernel**: the `RowP` fast path wrote per-pool τ as
   `kappa*(phk-tgt)/tgt` (multiply then divide), differing in the last bit from `run_spont` / the
   generic path (divide then multiply). The `liquid` case caught it; **fixed, and 43/43 passes
   again**.

Point 6 shows that **GPU parity went back and fixed the CPU kernel**: both sides are pinned to the
same Python semantics, so any corner cut on one side shows up on the other. It also shows that the
old 43/43 (against `run_spont`) **had a blind spot** — it had no cell with only the per-pool τ on.

## Bit-exactness conventions (written into the file header)

1. **Never FMA**: `-fmad=false` + `__fmul_rn` / `__fadd_rn`;
2. Each element's arithmetic is copied in the same order from the Rust kernel;
3. Cross-element reductions exist in only four places — `phi_g` / `psum` / `zc` / `f_i` — and `z` is
   only 0/1 ⇒ **integer counting** (warp `ballot`+`popc` then one atomic add); integer addition is
   associative ⇒ reduction order is irrelevant and bit-exactness holds.

## History (early 2026-11-28): the lesson of "rewriting the instrument"

The multi-mechanism version was **rewritten** the first time and came out 0/7, with even the
baseline off by 250k elements; yet the old single-case script was still "consistent, 346 kHz" on the
same kernel. The kernel parameter table compared identical item by item ⇒ the error was on the
reference side. The fix was to **fall back to the byte-for-byte untouched version** and then
**wrap its `main()` verbatim into `run_case(cfg_over, steps_in)`** — which gave 12/12 in one shot.
**Lesson: you may only wrap an instrument, never rewrite it.**

**The fourth and fifth wins**:

4. **Per-pool quantities (phk / fat / pmean / fsum) moved from global to shared memory** — thread 0
   writes them every step and the other 1023 threads read them across a barrier; the global version
   went back to L2 every time; `all` 4.60 → **4.55**.
5. **The convolution stops reading floats and reads row masks instead** — `dumpbin`/`cuobjdump` SASS
   shows that **240 of 293 `LDS` instructions are isolated** (batch-by-row got split back up by the
   compiler), i.e. each of the 49 shared reads waits a full LDS latency doing nothing. And `z` is
   only 0/1, and one warp is exactly one row of 32 neurons ⇒ `__ballot_sync` already produces that
   row's 32-bit mask. The convolution's input therefore becomes **32 u32 words**: **one broadcast
   read per row** (same address across the warp, one cycle) + 7 predicated adds. `conv` 3.89 →
   **3.21**, `all` 4.55 → **3.82 µs (262 kHz)**.

**The facts about the `ncu` road (so nobody re-steps on them)**: a non-admin cannot get counters
(`ERR_NVGPUCTRPERM`; the `RmProfilingAdminOnly = 0` registry value **still has no effect after a
reboot** on this driver); **elevated it does collect** (measured, `16 passes` completes); but
**report generation hangs**, and interrupting it leaves an incomplete zstd frame that `ncu --import`
refuses to load. Next time collect only the `WarpStateStats` section and let it finish on its own.
