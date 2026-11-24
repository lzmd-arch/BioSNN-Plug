# FiLM × SNN × LLM 参考照合

[中文](film-snn-llm.md) · [English](film-snn-llm.en.md)

**照合日**：2026-11-16
**対象**：外部でまとめられた『FiLM 変調器と SNN-LLM 融合方案の整理』（8,373 字、7 節）。
「0.5B SNN + 0.5B LLM + FiLM ブリッジ = 1B の人格・記憶コア」に完全な先例はない、と主張している。

**方法**：名前ごとに公開ネット検索を行い、**一次資料にたどり着けるか**だけを記録した。
**これは査読ではない**——「見つかる」は「結論が正しい」を意味しない。
見つからないものは一律「未特定」とし、推測はしない。

## 結論から

| 判定 | 件数 |
| :--- | ---: |
| 実在し、記述も正しい | 7 |
| 実在するが、**記述に実質的な誤りがある** | 4 |
| 実在するが、**研究文献ではない**（商用パッケージ／ブログ／モデルカード／データセット） | 8 |
| 特定できず | 1 |

**最重要**：23 件のうち査読付きの場（ICLR / AAAI / TMLR / CVPR Workshop / MobiSys Poster）に
由来するのは **5 件だけ**。残りは arXiv プレプリント、Zenodo の自公開、HuggingFace のモデルカード、
Zhihu の記事、npm パッケージである。
**したがってこの文書は調査の手がかりであって、文献レビューとしては引用できない。**

---

## 一、実在し、記述も正しい

| 名前 | 何か | 出所 |
| :--- | :--- | :--- |
| **FiLM** | Perez et al., AAAI 2018、特徴量ごとの線形変調 `γ·F+β` | 古典的文献 |
| **Temporal FiLM** | Birnbaum et al., **NeurIPS 2019**、RNN が時変の γ/β を出して受容野を広げる | [arXiv:1909.06628](https://arxiv.org/abs/1909.06628) |
| **Nord v4.2** | 618.8M の純 SNN 言語モデル、ゼロから学習、87–93% 疎 | [Zenodo 19487510](https://zenodo.org/records/19487510)、[GitHub](https://github.com/gtausa197-svg/-Project-Nord-Spiking-Neural-Network-Language-Model)、[HF](https://huggingface.co/zerdovzad/Nord-AI)（プレプリント、個人プロジェクト） |
| **SpikeWhale-SNN-216M** | 凍結した仮想細胞モデルをブリッジにし、`thr_gain/beta_gain/in_gain` を出す | [HF Quazim0t0/SpikeWhale-SNN-216M](https://huggingface.co/Quazim0t0/SpikeWhale-SNN-216M)（モデル倉、**論文なし**） |
| **SpikeLLM** | Xingrun Xing et al., **ICLR 2025**、GIF ニューロン + Optimal Brain Spiking | [arXiv:2407.04752](https://arxiv.org/abs/2407.04752) |
| **SpikingLM** | Yu Liang et al., **AAAI 2025 Oral**、DAS + Spike2Max attention | AAAI 2025 |
| **SpikingMamba-1.3B** | Huang/Tang/Wang et al., **TMLR 2026-01**、Mamba から蒸留、SI-LIF | TMLR |

## 二、実在するが、文書の記述が誤っている

| 名前 | 文書の記述 | 実際 |
| :--- | :--- | :--- |
| **FiSTA** | 「FiLM と **SNN** を組み合わせた動的な時空間特徴抽出、発火率が約 34% 低下」 | **SNN とは無関係。** FiSTA = FiLM-Modulated Spatio-Temporal Attention で、発表用途はヒューマノイド腕の肘姿勢予測（[HL-IK](https://hl-ik.github.io/static/pdf/HL-IK.pdf)）。文書は隣接研究「SCTFA（スパイキング時空間注意）」を FiSTA と取り違えている。**「34% 低下」は照合不能。** |
| **ConscienceScience_Archon_25k** | 「25,000 件の記録」 | データセットは存在する（[WithinUsAI/Conscience_25k](https://huggingface.co/datasets/WithinUsAI/Conscience_25k)）が、**実際は約 1,147 件**。「25k」は名目上の名前で行数ではない。 |
| **SymbolicLight** | 「0.5B トークンの学習予算」 | 主モデルは **194M パラメータ、3B トークン**。0.5B トークンは**等予算のアブレーション**にだけ現れる（[arXiv:2605.21333](https://arxiv.org/abs/2605.21333)）。両者は別物。 |
| **Time-FiLM（スパイキング版）** | 「Time-FiLM はスパイキング神経符号化などの時系列課題に使われている」 | Temporal FiLM 自体は実在する（上記）が、**「スパイキング版（Ma et al. 2023）」は二次的なレビュー頁（emergentmind）にしか現れない**。一次論文は見つからず、**未確認**と判定。 |

## 三、実在するが、研究文献ではない

| 名前 | 実際の形態 | 先例として使えるか |
| :--- | :--- | :--- |
| **Cortexia** | **npm の商用パッケージ**（クローズド・有償、週約 1 ダウンロード）。500K スパイキングニューロン + 6 脳領域 + 神経伝達物質を主張 | 不可。製品宣伝であり検証可能な方法ではない |
| **Genesis Brain** | **npm の商用パッケージ**（v9.0.1、週約 220 ダウンロード）。ただし OSF の事前登録実験（感情の一貫性、人格の持続性、神経調質状態）がある | 慎重に。事前登録がある点は Cortexia より強いが、依然として提供者側の自己評価 |
| **Nezha（哪吒）** | [Zenodo 18032595](https://zenodo.org/records/18032595) の自公開技術報告 v11.0（SNN System 1 + Active Inference System 2、海馬／扁桃体／神経内分泌） | 記述は妥当だが**自公開・査読なし** |
| **EMBER** | [arXiv:2604.12167](https://arxiv.org/abs/2604.12167)、220,000 ニューロンの SNN + 交換可能な LLM、STDP | 比較的信頼できる（プレプリント）。ただし著者自身が **N=1、アブレーションは予備的**と述べている |
| **VITA** | **Zhihu のコラム記事**、115,200 ニューロンの SNN + 凍結 Qwen3-4B を「言語皮質」に | プロジェクトは実在、**論文は皆無** |
| **arthemis-lm** | [HF rootxhacker/arthemis-lm](https://huggingface.co/rootxhacker/arthemis-lm)、155.8M Llama+SNN+LTC | モデルカードのみ、論文なし |
| **HybridIntelligence-0.5B** | [HF Merlin-Research/HybridIntelligence-0.5B](https://huggingface.co/Merlin-Research/HybridIntelligence-0.5B)、Falcon-H1-0.5B + LIF セレクタ | 結果は**すべて自己申告**。第三者評価は見つからない |
| **Neuromorphic-Memory-Architecture** | [GitHub Papapa1986](https://github.com/Papapa1986/Neuromorphic-Memory-Architecture-for-Conscious-AI-Systems)、「engram fragments」を書き換え不能な倫理制約として使う | 思弁的な個人倉庫。**技術的根拠にはできない** |

## 四、実在するが注記が必要

| 名前 | 注記 |
| :--- | :--- |
| **Context as Threshold** | [Lacuna の hypothesis 頁](https://lacuna.tiptreesystems.com/hypothesis/context-as-threshold-spiking-networks-whose-firing-rules-encode-biological-c6ae390947e2d494)であり、**論文ではない**。数学自体は正しい：`ReLU(γx+β)=γ·ReLU(x+β/γ)` ⇒ FiLM は閾値を `θ/γ` にし膜電位を `β/γ` ずらすことに等しい。**ただし γ>0 のときだけ**で、文書はこの前提を落としている。 |
| **Firebolt-VL** | [arXiv:2604.04579](https://arxiv.org/abs/2604.04579)、CVPR 2026 Workshop。**arXiv の記載は 2511.11177 と本文が大きく重複している**。引用前に必ず確認する。 |
| **CTP-Hybrid** | [Zenodo 20120983](https://zenodo.org/records/20120983) の自公開報告。20M の純スパイキング基線、自己注意なし・LayerNorm なし、という記述は**妥当**。 |
| **EdgeSpike-LoRA** | MobiSys Companion '26 の **Poster**（DOI `10.1145/3812835.3814881`）であり、長文ではない。 |
| **BrainTransformers** | [arXiv:2410.14687](https://arxiv.org/abs/2410.14687)、BrainGPTForCausalLM。文書では独立に挙げられていないが、「SNN 化 LLM」の系列に属する。 |

## 五、特定できず

| 名前 | 状況 |
| :--- | :--- |
| **SpikingLM の「ICML 2026 拡張版」** | 文書には無い。検索で現れたが独立には確認できなかった |

---

## 私たち自身の作業への三つの直接的影響

1. **「完全な先例がない」という新規性の主張は成立しないし、必要でもない。**
   この一覧で査読付きなのは 5 件だけであり、**VITA のやり方（凍結 Qwen3-4B + SNN 読み出しでサンプリングを変調）は
   私たちの V1 と構造的に非常に近い**。外向けの材料で**「空席の生態的地位」を主張してはならない**。

2. **文書のスケールは私たちのものと三桁違う。**
   文書は「0.5B SNN + 0.5B LLM」。V1 は**凍結 Qwen2.5-0.5B + 12 次元の状態ベクトル → FiLM** で、
   状態は数個の 16 ニューロン池から来る。**この文書は V1 の設計根拠ではない。**

3. **引用するならこの 5 件**：FiLM（AAAI 2018）、Temporal FiLM（NeurIPS 2019）、
   SpikeLLM（ICLR 2025）、SpikingLM（AAAI 2025）、SpikingMamba（TMLR 2026）。
   それ以外は一律「プレプリント／モデルカード／製品頁」と表記し、「研究により示された」とは書かない。
