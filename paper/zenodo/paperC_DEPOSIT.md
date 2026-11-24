# Paper C — Zenodo deposit sheet（判据与混淆项）

**状态：已发布。** 版本 DOI `10.5281/zenodo.24487003`，概念 DOI `10.5281/zenodo.24487002`。 源：`paper/neuro/main.tex`（英）、`paper/neuro/main-zh.tex`（中）。

| 字段 | 值 |
| :--- | :--- |
| Title | `Persistence and Richness: Six Criteria for a Spiking Network Instance, and One Confound That Hid the Difference` |
| Creators | Shen, Jinyao (Independent researcher, <https://github.com/lzmd-arch>) |
| Resource type | Publication → Preprint |
| License | CC-BY-4.0 |
| Version | v1.0 |
| Language | eng（附中文版 PDF） |
| Keywords | spiking network; criteria; dimensionality; spectral entropy; homeostasis; idle-state confound; negative results |
| Related: isSupplementedBy | `https://github.com/lzmd-arch/BioSNN-Plug` (software) |

## Description

A network that keeps running is usually judged by that fact alone. We argue that persistence and
richness are two different measurements, that they can trade against each other, and that one of
them can silently mask the other. Working with a 1024-neuron spiking instance that runs for 600
epochs per run, we fix six criteria in advance (activity, dimensionality, spectral entropy,
dominance, branching ratio, input share) and apply them to fifteen archived instances.

Richness was present earlier in the project and has since collapsed (median dimensionality up to
7.0 then, 1.0–1.5 now): the system did not fail to reach a rich regime, it left one. An experiment
that appeared to show a homeostatic controller terminating a run was in fact measuring the
instance's low-power idle state: under an authority that lets the instance request idling, 89–100%
of epochs are idle and the active firing rate is healthy. We also withdraw the "starvation"
reading of the metabolic ledger: E is monotone in distance from the operating centre (3/3), and a
silent run shows maximum E. Every arm is a single seed; the controls that separate "cannot
persist" from "will not stay active" are registered in the repository with criteria written in
advance.
