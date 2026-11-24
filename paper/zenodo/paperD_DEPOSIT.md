# Paper D — Zenodo deposit sheet（场与秩）

**状态：已发布。** v1.2 版本 DOI `10.5281/zenodo.24487515`（v1.1 = `10.5281/zenodo.24487115`，v1.0 = `10.5281/zenodo.24487006`），概念 DOI `10.5281/zenodo.24487005`。 源：`paper/physics/main.tex`、`paper/physics/main-zh.tex`。

| 字段 | 值 |
| :--- | :--- |
| Title | `Fields and Rank: Three Pre-Registered Hypotheses, and What the Measurements Did to Them` |
| Creators | Shen, Jinyao (Independent researcher, <https://github.com/lzmd-arch>) |
| Resource type | Publication → Preprint |
| License | CC-BY-4.0 |
| Version | v1.0 |
| Language | eng（附中文版 PDF） |
| Keywords | complex-valued networks; global and local fields; gauge; rank coherence; phase gradient; negative results |
| Related: isSupplementedBy | `https://github.com/lzmd-arch/BioSNN-Plug` (software) |

## Description

We test three hypotheses about the dynamics of a complex-valued spiking network. (H1) A global
field acts as a synchroniser while a local field acts as a spatial differentiator. (H2) Rank
coherence — the purity of a density matrix built from the state Gram matrix — is the quantity that
tracks usable structure. (H3) A phase-coherence order parameter is a precursor of collapse.

H1 holds descriptively: the local-field gain moves a measured rank from 4.88 to 6.62 as it goes
from 0 to 2, while the global-field gain leaves the same quantity flat. Coupled to a gauge
argument, H1 splits into two sharper predictions, and there the result inverts: the prediction
that should be empty (a global field is a gauge) holds at ΔD_phase = +0.18, and the prediction
that should carry the structure (a local field carries a phase gradient) fails in two independent
implementations — ΔD_phase = −0.13, then +0.01 while firing rose by 30%. H3 fails: the coherence
ratio is 0.365, 0.486 and 0.386 across three endings, too small for a detector, and it is
computable from real-valued spikes anyway. H2 remains untested: its two auxiliary readouts have
been identically zero in every run to date. The one positive reading that survives is that the
local field is a strong operating-point setter — an excitatory lever rather than an informational
one.


## v1.1 追加（2026-11-24）

新增 §5「深化形式，以及与生物脑的对应」：算子视角、P2 失败的三种可分辨解释、H2 的尺度不变与可分性、
H3 换成成对相位一致性（PPC）、以及四条生物对应（Buzsáki 2012 / Fries 2005 / Vinck 2010 / Stringer 2019）。
仓库里的完整版在 `research/sel/design-three-field-hypotheses-deepened.md`。
