# FiLM × SNN × LLM: a source check

[中文](film-snn-llm.md) · [日本語](film-snn-llm.ja.md)

**Check date**: 2026-11-16
**Subject**: an externally compiled document, *"A plan for FiLM modulators and SNN–LLM fusion"*
(8,373 characters, 7 sections), which claims that "0.5B SNN + 0.5B LLM + FiLM bridge = a 1B
personality-and-memory core" has no exact precedent.

**Method**: for every name, a public web search recording **whether a primary source can be located**.
**This is not peer review** — "it can be found" does not mean "the conclusion is sound".
Anything that could not be located is marked *not located*; nothing is inferred.

## Conclusion first

| Verdict | Count |
| :--- | ---: |
| Real, and correctly described | 7 |
| Real, but **the document's description is substantively wrong** | 4 |
| Real, but **not a research publication** (commercial package / blog / model card / dataset) | 8 |
| Not located | 1 |

**The most important line**: of the 23 items, only **5** come from a peer-reviewed venue
(ICLR / AAAI / TMLR / CVPR Workshop / MobiSys Poster). The rest are arXiv preprints, self-published
Zenodo records, HuggingFace model cards, a Zhihu article, and npm packages.
**So this document is a lead sheet, not a literature review.**

---

## 1. Real and correctly described

| Name | What it is | Source |
| :--- | :--- | :--- |
| **FiLM** | Perez et al., AAAI 2018; feature-wise linear modulation `γ·F+β` | classic paper |
| **Temporal FiLM** | Birnbaum et al., **NeurIPS 2019**; an RNN emits time-varying γ/β to widen the receptive field | [arXiv:1909.06628](https://arxiv.org/abs/1909.06628) |
| **Nord v4.2** | a 618.8M pure-SNN language model, trained from scratch, 87–93% sparse | [Zenodo 19487510](https://zenodo.org/records/19487510), [GitHub](https://github.com/gtausa197-svg/-Project-Nord-Spiking-Neural-Network-Language-Model), [HF](https://huggingface.co/zerdovzad/Nord-AI) (preprint, personal project) |
| **SpikeWhale-SNN-216M** | a frozen virtual-cell model as the bridge, emitting `thr_gain/beta_gain/in_gain` | [HF Quazim0t0/SpikeWhale-SNN-216M](https://huggingface.co/Quazim0t0/SpikeWhale-SNN-216M) (model repo, **no paper**) |
| **SpikeLLM** | Xingrun Xing et al., **ICLR 2025**; GIF neurons + Optimal Brain Spiking | [arXiv:2407.04752](https://arxiv.org/abs/2407.04752) |
| **SpikingLM** | Yu Liang et al., **AAAI 2025 Oral**; DAS + Spike2Max attention | AAAI 2025 |
| **SpikingMamba-1.3B** | Huang/Tang/Wang et al., **TMLR 2026-01**; distilled from Mamba, SI-LIF | TMLR |

## 2. Real, but the document gets it wrong

| Name | What the document says | What it actually is |
| :--- | :--- | :--- |
| **FiSTA** | "FiLM combined with **SNN** for dynamic spatio-temporal features, firing rate cut by ~34%" | **It has nothing to do with SNNs.** FiSTA = FiLM-Modulated Spatio-Temporal Attention, published for elbow-pose prediction on a humanoid arm ([HL-IK](https://hl-ik.github.io/static/pdf/HL-IK.pdf)). The document mistook an adjacent work ("SCTFA", spiking spatio-temporal attention) for FiSTA. **The "34% reduction" cannot be checked.** |
| **ConscienceScience_Archon_25k** | "25,000 records" | The dataset exists ([WithinUsAI/Conscience_25k](https://huggingface.co/datasets/WithinUsAI/Conscience_25k)) but holds **about 1,147 records**. "25k" is a nominal name, not a row count. |
| **SymbolicLight** | "a 0.5B-token training budget" | The main model is **194M parameters, 3B tokens**; 0.5B tokens appears only in an **equal-budget ablation** ([arXiv:2605.21333](https://arxiv.org/abs/2605.21333)). The two are not the same thing. |
| **Time-FiLM (spiking version)** | "Time-FiLM is used for spiking neural encoding and similar temporal tasks" | Temporal FiLM itself is real (above), but the **"spiking version (Ma et al. 2023)" appears only on a secondary review page** (emergentmind); no primary paper was found. Marked **unverified**. |

## 3. Real, but not research literature

| Name | What it actually is | Usable as precedent? |
| :--- | :--- | :--- |
| **Cortexia** | an **npm commercial package** (closed, paid, ~1 download/week), claiming 500K spiking neurons + 6 brain regions + neurotransmitters | No. It is product marketing, not a checkable method |
| **Genesis Brain** | an **npm commercial package** (v9.0.1, ~220 weekly downloads), but with an OSF pre-registered experiment (emotion consistency, persona persistence, neuromodulator state) | Careful. The pre-registration is stronger than Cortexia, but it is still vendor self-report |
| **Nezha** | [Zenodo 18032595](https://zenodo.org/records/18032595), self-published technical report v11.0 (SNN System 1 + Active Inference System 2, hippocampus/amygdala/neuroendocrine) | The description is accurate, but **self-published, not peer reviewed** |
| **EMBER** | [arXiv:2604.12167](https://arxiv.org/abs/2604.12167), 220,000-neuron SNN + replaceable LLM, STDP | Relatively reliable (preprint), but the authors state **N=1 and preliminary ablations** |
| **VITA** | a **Zhihu column article**, 115,200-neuron SNN + frozen Qwen3-4B as a "language cortex" | The project is real, **no paper at all** |
| **arthemis-lm** | [HF rootxhacker/arthemis-lm](https://huggingface.co/rootxhacker/arthemis-lm), 155.8M Llama+SNN+LTC | Model card only, no paper |
| **HybridIntelligence-0.5B** | [HF Merlin-Research/HybridIntelligence-0.5B](https://huggingface.co/Merlin-Research/HybridIntelligence-0.5B), Falcon-H1-0.5B + LIF selector | All results **self-reported**; no third-party evaluation found |
| **Neuromorphic-Memory-Architecture** | [GitHub Papapa1986](https://github.com/Papapa1986/Neuromorphic-Memory-Architecture-for-Conscious-AI-Systems), "engram fragments" as non-rewritable ethical constraints | A speculative personal repo; **not a technical basis** |

## 4. Real but needs a caveat

| Name | Caveat |
| :--- | :--- |
| **Context as Threshold** | It is [a Lacuna hypothesis page](https://lacuna.tiptreesystems.com/hypothesis/context-as-threshold-spiking-networks-whose-firing-rules-encode-biological-c6ae390947e2d494), **not a paper**. The algebra is right: `ReLU(γx+β)=γ·ReLU(x+β/γ)`, so FiLM is equivalent to changing the threshold to `θ/γ` and shifting the membrane potential by `β/γ`. **But only for γ>0**; the document omits that premise. |
| **Firebolt-VL** | [arXiv:2604.04579](https://arxiv.org/abs/2604.04579), CVPR 2026 Workshop. **The arXiv listing overlaps heavily with 2511.11177**; check this before citing. |
| **CTP-Hybrid** | [Zenodo 20120983](https://zenodo.org/records/20120983), a self-published report; the description (20M pure-spiking baseline, no self-attention, no LayerNorm) is **accurate**. |
| **EdgeSpike-LoRA** | a MobiSys Companion '26 **Poster** (DOI `10.1145/3812835.3814881`), not a full paper. |
| **BrainTransformers** | [arXiv:2410.14687](https://arxiv.org/abs/2410.14687), BrainGPTForCausalLM. Not listed separately in the document; it belongs to the "SNN-ified LLM" path. |

## 5. Not located

| Name | Situation |
| :--- | :--- |
| **The "ICML 2026 extended version" of SpikingLM** | Not mentioned in the document; it appeared in searches and could not be independently confirmed |

---

## Three direct consequences for our own work

1. **The novelty claim "no exact precedent" does not hold, and we do not need it.**
   Only 5 of the items are peer reviewed, and **VITA's approach (frozen Qwen3-4B + SNN read-out modulating
   sampling) is structurally very close to our V1**. In outward-facing material we **must not claim an
   "unoccupied niche"**.

2. **The document's scale differs from ours by three orders of magnitude.**
   The document is "0.5B SNN + 0.5B LLM"; V1 is **frozen Qwen2.5-0.5B + a 12-dimensional state vector → FiLM**,
   with the state coming from a few 16-neuron pools. **This document is not the design basis for V1.**

3. **If we cite, cite these five**: FiLM (AAAI 2018), Temporal FiLM (NeurIPS 2019),
   SpikeLLM (ICLR 2025), SpikingLM (AAAI 2025), SpikingMamba (TMLR 2026).
   Everything else is labelled "preprint / model card / product page" and never written as "research shows".
