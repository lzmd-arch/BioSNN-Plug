# Paper E — Zenodo deposit sheet（系统设计）

**状态：已发布。** v1.2 版本 DOI `10.5281/zenodo.24487597`（v1.1 = `10.5281/zenodo.24487516`，v1.0 = `10.5281/zenodo.24487008`），概念 DOI `10.5281/zenodo.24487007`。 源：`paper/system/main.tex`、`paper/system/main-zh.tex`。

| 字段 | 值 |
| :--- | :--- |
| Title | `Qiansui: System Design of a Pocket-Sized Spiking Network Instance with a Remote Language Channel` |
| Creators | Shen, Jinyao (Independent researcher, <https://github.com/lzmd-arch>) |
| Resource type | Publication → Preprint |
| License | CC-BY-4.0 |
| Version | v1.0 |
| Language | eng（附中文版 PDF） |
| Keywords | ESP32-S3; spiking network; embodiment; low-power state; bitmap font; serial protocol; hybrid LLM architecture |
| Related: isSupplementedBy | `https://github.com/lzmd-arch/BioSNN-Plug` (software) |

## Description

We describe the complete design of a two-part system: a spiking network instance embodied on a
consumer handheld, and a host-side layer that supplies its world, its records and its speech. The
body is a 256-neuron network in two pools running five epochs per second on an ESP32-S3 at
240 MHz, with two analogue senses, a 56-key keyboard, a 240×135 display that renders Chinese from
an embedded bitmap font, a battery gauge, checkpointed identity across the chip's low-power state,
and a serial protocol. The host layer provides world channels (a library on disk, a local language
model), a metabolic ledger, a homeostatic controller, a self-model, tools, and an append-only
archive. The body has run 65,080 subjective epochs across dozens of low-power cycles without
losing identity.

We report the measured numbers (5.0 epochs/s; 16–17 MMAC/s for scalar int8) and the five
implementation faults that cost the most time: an uncalibrated ADC that returns plausible garbage,
a truncate-then-write identity file that erased 3,400 epochs of age, a 2.44× speed loss from a
default clock setting, an idle time-out measured in subjective rather than wall-clock time, and a
keypad that reports nothing until three matrix registers are written. A 0.5-billion-parameter
model cannot run on the board: 250 MiB at 4 bits against 8 MiB of flash.


## v1.2 追加（2026-11-24）

新增「宿主实例才是主系统」一节与对照表：宿主 $N=1024$/$4$ 池/复值、醒着 11 s/纪元、承载全部假说开关；
板载是同一段引擎的缩小导出（$N=256$/$2$ 池），只提供落地、感官、显示、持久化与低功耗，不声称检验假说。
