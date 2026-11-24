# Can a 0.5B model run on this board? (2026-11-24)

[中文](design-0.5b-on-esp32s3-2026-11-24.md) · [日本語](design-0.5b-on-esp32s3-2026-11-24.ja.md)

**Conclusion first**: **no**, and not the "optimise it a bit" kind of no — the gap is **40–80× in capacity**.
What *can* run is something else: **distil the 0.5B capability into a 1–3M-parameter small mouth**,
which has a realistic path to **10–30 tokens/s**. Below is the accounting, then three routes.

---

## 1. The ledger (what the board actually has)

| Resource | Value | Note |
| :--- | :--- | :--- |
| SoC | ESP32-S3FN8, dual-core LX7 @240 MHz | single-precision FPU, no FP16 vector unit |
| SRAM | **512 KiB** (about 300 KiB usable for data) | no PSRAM |
| Flash | **8 MiB** | current application 569 KiB (incl. a 250 KiB CJK font) |
| External storage | microSD 64 GB, SPI mode | mounting verified |
| **Measured compute (2026-11-24)** | **16 MMAC/s** (scalar int8, 128³ triple loop, `opt-level=3`) | boot self-test prints `H bench int8 16 MMAC/s` at 240 MHz |
| Measured tick | **5.0 epochs/s** (one epoch ≈ 0.20 s) | same engine code, 240 MHz |

**Two measurement findings that must be recorded first**:

1. **esp-hal's default CPU clock is 80 MHz, not 240** (`CpuClock::default()` = `_80MHz`).
   Until it was raised, the engine, the benchmark and every timing ran at one third speed.
   After an explicit `with_cpu_clock(CpuClock::max())`:
   - benchmark **5 → 16 MMAC/s** (3.2×)
   - tick **1.8 → 5.0 epochs/s** (2.8×)
   - her "time" therefore speeded up — the epoch is her clock, not wall-clock.
2. **16 MMAC/s is still an untuned number**: the inner loop keeps bounds checks and the
   i8→i32 widening is not unrolled. A hand-written 4-way unroll plus `get_unchecked` typically buys
   another 2–4×, **but that must be measured before it is promised**.

---

## 2. The three walls against 0.5B

### Wall 1: capacity (the hardest, cannot be worked around)

| Quantisation | Size of 0.5B | Multiple of 8 MiB flash |
| :--- | ---: | ---: |
| FP16 | 1000 MiB | 125× |
| int8 | 500 MiB | 62× |
| 4-bit | 250 MiB | 31× |
| 2-bit (quality already poor) | 125 MiB | 16× |
| 1.58-bit (BitNet-like) | ≈100 MiB | 12× |

**Even 1-bit does not fit.** This is an order-of-magnitude gap that no compression trick closes.

### Wall 2: bandwidth

Put the model on the SD card and stream the weights for every token:
250 MiB / 20 MB/s (a realistic SPI figure) ≈ **12.5 seconds per token**, and random access makes it worse.
Even at the flash's 40–80 MB/s it is 3–6 s/token.
**It can "think", it cannot "speak".**

### Wall 3: compute

0.5B costs about **1 GFLOP per token** (2× parameters).
At a hypothetical 100 MMAC/s that is **10 s/token**; at today's 0.6 MMAC/s it is **27 minutes/token**.
Of the three walls, capacity is decisive: **it makes "put the weights in" impossible**,
while compute and bandwidth only make it slower.

---

## 3. So how large can it be

Budget: 8 MiB flash − 0.6 MiB application − margin ⇒ **≤6 MiB for the model**.

| Model size | int8 size | MAC per token | Compute (**measured 16 MMAC/s**) | Read (40 MB/s) | est. tok/s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **1M parameters** | 1 MiB | 1 M | **62 ms** | 25 ms | **≈10–12** |
| 3M parameters | 3 MiB | 3 M | **190 ms** | 75 ms | **≈4** |
| 6M parameters | 6 MiB | 6 M | **375 ms** | 150 ms | **≈2** |

(If the kernel reaches 40–60 MMAC/s, 1M parameters could reach **15–20 tok/s**; that is a **hypothesis to be
measured**, not a promise.)

**Conclusion: 1–3M parameters is this board's realistic range** (4–12 tokens/s — it can answer sentence by sentence).
What a 1M-parameter Chinese model can do: short sentences, templated forms, a narrow domain — **not "talking",
but "responding"**. Its value is **offline operation**: with no PC around she still opens her mouth, rather than
showing only a face.

---

## 4. Three routes

### Route A: distil a "small mouth" (recommended first)

1. On the PC, treat the 0.5B output as the teacher: given her readouts plus a dialogue prefix, let the 0.5B
   generate a reply; train a 1–3M-parameter character/subword model to imitate it (KL distillation);
2. Export **int8** (not 4-bit: the S3 has no 4-bit unpack acceleration, so unpacking costs more);
3. Write an int8 GEMM kernel (scalar + 4-way unroll first; only talk about vectors once it reaches 100 MMAC/s);
4. Put the model in flash (7.4 MiB is still free) and share the per-frame time budget with her engine.

**Criteria (written down before running)**:

- **E-1**: a 1M-parameter int8 model, one token end to end (including the flash read) **≤ 60 ms**;
- **E-2**: on 200 held-out "readout → short sentence" pairs, the small mouth's sentences are
  **no more than 30% worse than the 0.5B** (perplexity or human preference — pick one and pre-register it);
- **E-3**: offline (PC unplugged) it says 20 sentences in a row without repetition or garbling.

### Route B: the board is only a face and ears (today's shape)

The 0.5B stays on the PC; the board shows, takes keys, and reports body state. **Best quality, lowest latency
(1–2 s)**, at the price of **going mute away from the PC**.

### Route C: hybrid

Use the PC when there is one, fall back to the 1M mouth when there is not. That is the final shape, but it
needs Route A first.

---

## 5. If one insists on "0.5B on the device"

That is not a model change but a **board change**. The minimum bar is holding 250 MiB of 4-bit weights:

| Board | RAM | Can it hold 0.5B (4-bit)? |
| :--- | :--- | :--- |
| ESP32-S3 (this board) | 512 KiB | ✗ (40× short) |
| ESP32-P4 + 16 MiB PSRAM | 16 MiB | ✗ (still 15× short) |
| K230 (RISC-V + KPU, 1 GB LPDDR) | 1 GB | ○ (weights fit in DRAM; bandwidth is enough) |
| RK3566 / Raspberry Pi Zero 2W | 1–4 GB | ○ (llama.cpp runs directly) |

**One line**: 0.5B belongs to machines with Linux and a few hundred MB of memory;
this board belongs to machines with a body, senses, and an offline voice. **They are not substitutes.**

---

## 6. Next steps (measurable, not guessed)

1. ~~Measure the compute benchmark first~~ **done: 16 MMAC/s (240 MHz, scalar, `opt-level=3`)**;
   next is tuning the kernel (4-way unroll + no bounds checks) to see whether 40–60 MMAC/s is reachable —
   **that result decides whether the 1M mouth gives 11 or 18 tok/s**;
2. Use the benchmark to check "can 1M parameters stay ≤60 ms/token" (E-1);
3. Only after E-1 passes, discuss distillation; if it fails, stay on Route B/C.

**What we will not do**: no 4-bit unpacking (no acceleration on the S3), no SD streaming (12 s/token has no
conversational value), and no shrinking the model to something without language ability just to claim success.
