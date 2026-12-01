# アーキテクチャ決定記録（ADR）

[中文](README.md) · [English](README.en.md)

> プロジェクト計画書 §12.4 は、ADR を「bus factor = 1 に対抗する中核手段」と位置づけています。
> 本プロジェクトはメンテナが一人で、コードは「どうやるか」を説明できても、
> 「**なぜそうやるのか**」と「**他に何を試したのか**」は説明できません——ADR がこの部分を補います。

## ADR に書くべきこと

**重大なトレードオフ**ごとに 1 本。判断基準は単純です：後から見た人が「ここはなぜそう書かなかったのか」
と問い、その答えがコードの中にないなら、ADR が 1 本必要です。

## 書式

Michael Nygard の古典的な 4 段構成を採用します：

| セクション | 内容 |
| :--- | :--- |
| **Context** | 当時の制約と背景。制約を書いていない ADR は再評価できません。 |
| **Decision** | 何を決めたか。平叙文で「我々は X をした」と書きます。 |
| **Consequences** | 利点、代償、そして**どの不利益を受け入れたか**。 |
| **Alternatives** | 真剣に検討したうえで却下した案、および却下した理由。 |

## ステータス

`提案` / `承認済み` / `非推奨`（どの ADR に置き換えられたか）/ `置換済み`。

**ADR は一度記録したら本文を変更しません。** 考えが変わったときは新しく 1 本書き、互いにリンクします。

## 索引

| 番号 | タイトル | ステータス |
| :--- | :--- | :--- |
| [ADR-0001](ADR-0001-skeleton-as-separate-library.ja.md) | スケルトンライブラリを `biosnn-bus` として独立させる | 承認済み |
| [ADR-0002](ADR-0002-numpy-core-torch-optional.ja.md) | スケルトンライブラリのコアは numpy、torch はオプションのブリッジ | 承認済み |
| [ADR-0003](ADR-0003-entry-point-plugin-discovery.ja.md) | プラグイン発見はグローバルレジストリではなく entry points を使う | 承認済み |
| [ADR-0004](ADR-0004-monorepo-uv-workspace.ja.md) | 2 リポジトリではなく monorepo + uv workspace を採用 | 承認済み |
| [ADR-0005](ADR-0005-versioning-policy.ja.md) | バージョン方針：スケルトンライブラリは semver、研究コードは 12 か月の免責期間 | 承認済み |
| [ADR-0006](ADR-0006-plugin-interface-fidelity.ja.md) | `ModalityPlugin` はプロジェクト計画書 §2.3 の元のシグネチャを維持 | 承認済み |
| [ADR-0007](ADR-0007-td-ltp-critic-provenance.ja.md) | Critic は TD-LTP を採用、出典は Frémaux et al. (2013) | 承認済み |
| [ADR-0008](ADR-0008-spikingjelly-license-and-python-floor.ja.md) | SpikingJelly は OIOSL 1.0 を採用、それに伴い開発環境の Python 下限を引き上げ | 承認済み |
| [ADR-0009](ADR-0009-w3-behaviour-policy-and-trace-centring.ja.md) | W3 の行動方策を Boltzmann サンプリングにし、サンプリング確率で痕跡を中心化する | 承認済み |
| [ADR-0010](ADR-0010-eprop-quadratic-storage-and-trace-propagation.ja.md) | e-prop の二次記憶量は成立するが、§3.1 の是正措置（Trace Propagation の採用）は採用しない | 承認済み |
| [ADR-0011](ADR-0011-gas-modality-as-out-of-repo-plugin.ja.md) | ガス（化学センシング）モダリティはリポジトリ外のサードパーティパッケージとして提供し、packages/ には置かない | 承認済み |
| [ADR-0012](ADR-0012-taaf-locality-and-bus-output-contract.ja.md) | TAAF の局所性のレッドライン、未決の射影層の学習規則、`SpikeBus` 出力形状の契約 | 部分採用 |
| [ADR-0013](ADR-0013-synergy-benchmark-priority-and-arbiter-scope.ja.md) | 協同性ベンチマークを P0 へ；共有インターフェース案は却下（反対事実アームのみ）；三者混合は第 5 フェーズ据え置き | 採択済み |
| [ADR-0014](ADR-0014-adaptive-arbitration-unmeasurable-and-fit-retained.ja.md) | 適応的仲裁は「測定不能」（「反証」ではない）；`ESArbiter.fit` は待機で保持；P4 の見出し転換 | 採択済み |
| [ADR-0015](ADR-0015-world-model-as-phase-four-component.ja.md) | 世界モデルを第 4 フェーズの正式コンポーネントに（スケジュール不変） | 採択済み |
| [ADR-0016](ADR-0016-arousal-channel-and-consolidation-experiment.ja.md) | 覚醒チャネルのコンポーネント化（「本能」の命名を含む）と固定化比較実験の予定 | 採択済み |
| [ADR-0017](ADR-0017-cl-main-route-switch-and-replay-first.ja.md) | CL 主路線を Route R へ（リプレイ先行）；Route W は保持；第 4 フェーズ入口を書き換え | 採用済み |
| [ADR-0018](ADR-0018-task-aware-cl-gate.ja.md) | 第 3 フェーズ CL ゲートをタスク認識 CIL（task-incremental）へ；純粋 CIL の陰性結果は保持 | 採用済み |
| [ADR-0019](ADR-0019-stage-four-entry-decoupled-from-relearn.ja.md) | 第 4 フェーズ入口を再学習 3× から切り離す；3× は未達の開放項目 | 採用済み |
| [ADR-0020](ADR-0020-phase-five-m0-readonly-mcp.ja.md) | フェーズ5 M0：読み取り専用 MCP 骨格（LLM 接続なし・書き込みなし） | 採用済み |
| [ADR-0021](ADR-0021-criterion-death-conditions.ja.md) | 判定基準の死亡条件を先に書く | 採用済み |
| [ADR-0022](ADR-0022-restatement-dashboard.ja.md) | 判定基準書き換えダッシュボード（唯一の登録先） | 採用済み |
| [ADR-0023](ADR-0023-llm-ablation-arm.ja.md) | LLM 協調の主張には三腕アブレーションを必須とする | 採用済み |
| [ADR-0024](ADR-0024-stub-llm-probe.ja.md) | まず stub-LLM で自律トリガを探針する | 採用済み |
| [ADR-0025](ADR-0025-p3-flagship-observation-vs-intervention.ja.md) | 「観察学習 vs 介入学習」を第 4 フェーズの旗艦とする | 採用済み |
| [ADR-0026](ADR-0026-mcp-write-tools-and-explicit-arming.ja.md) | MCP の書き込みツールと明示的武装（M0 → M1）：既定は読み取り専用、`--allow-write`、呼び出しごとに監査 | 採用済み |
| [ADR-0027](ADR-0027-write-tools-are-proposals.ja.md) | 書き込みツールは提案：`propose.*` に改名、恒久的に代替コアのみ | 採用済み |
| [ADR-0028](ADR-0028-metacog-gate-threshold-first.ja.md) | メタ認知ゲート：仕組みは実物どおり、製品はまず閾値を測定（三次元ゲートは単一閾値と同等；スパイク版は予定のみ） | 採用済み |
| [ADR-0029](ADR-0029-research-line-archival.ja.md) | 研究ラインのアーカイブ：純 CIL と W3 スパイク actor をアーカイブ、第 5 フェーズのトリガは「保留」とし再開条件を明記 | 採用済み |
| [ADR-0030](ADR-0030-mainline-shift-to-spiking-sos.ja.md) | メインラインをスパイク SoS へ：三つの前提を先に整え、整うまで訓練しない。撤回条件も明記 | 採用済み |
| [ADR-0031](ADR-0031-mainline-to-scale.ja.md) | メインラインをスパイク SoS から規模実験へ：H1' は二度不成立。5k–8k の精度-規模曲線と資源曲線、判据を先に落とす | 採用済み |
| [ADR-0032](ADR-0032-sel-research-track.ja.md) | SEL スパイク表現層を研究項目として：段階的、メインライン外、召回・ゲートに接続しない、重みは配布しない（P2–P5 は ADR-0034 で終了） | 採用済み |
| [ADR-0033](ADR-0033-capacity-axis-archival.ja.md) | 容量の軸をアーカイブ：ニューロンも接続も精度を買えない（膝は 8k 付近）。既定は 8k + fan-in 32 | 採用済み |
| [ADR-0034](ADR-0034-sel-distillation-archival.ja.md) | SEL パルス蒸留経路をアーカイブ：概念は保持、TI-LIF + CWSSA + SSM + KD は停止；製品は Phase 2 に戻し、線 A が唯一の活動研究線 | 採用済み |
| [ADR-0035](ADR-0035-local-learning-lm.ja.md) | 局所学習規則による言語モデルの事前学習を新しい支線として再開、M0 を先行。M0/M0b は不合格（S0 で再帰電流のスケール欠陥と判明、kill 撤回）；**S1 で 0.5×/1.0× に較正しても再帰は悪化**；**S2 はテンプレートで五シード勝利（+7.7pp）、R1b は合成ラダーで E +13.6pp・M 引き分け**；**R0b は実会話で二折とも 10–11pp 劣り、いずれも収束済み → 🔴 境界** | 採用済み（合成は正・実テキストは🔴） |
| [ADR-0036](ADR-0036-consciousness-claims-discipline.ja.md) | 意識に関する主張の規律：語彙の許可／禁止リスト、主張ラダー（L0–L2、L3 は到達不能）、二つのマイルストーンゲート | 採用済み |
| [ADR-0037](ADR-0037-version-renumbering-anchor-v1.ja.md) | バージョン再番号：旧 V1 を V0.5 としてアーカイブし、人格と記憶核を V1 とする | 採用済み |
| [ADR-0038](ADR-0038-first-real-termination-ethics.ja.md) | 最初の実終局に課す倫理的前提条件（数百 kHz 帯）：時間は彼女のエポックで数える、三種類の終わりを別々に記録、走らせる前に四つを残す、対外表現は ADR-0036 に従う | **草案（審査待ち）** |
