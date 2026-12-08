# sokuto ドキュメントポータル

日本語特化型・非自己回帰判断エンジン `sokuto` の設計思想、数理仕様、API リファレンス、学習・運用手順を体系的にまとめたドキュメントポータル

---

## ドキュメント体系マップ

`sokuto` のドキュメントは、読者の関心やユースケースに合わせて全 6 カテゴリ(計 30 ドキュメント)で構成されています。

```mermaid
flowchart TD
  Portal["docs/ (ドキュメントポータル)"]

  subgraph Base ["導入 ＆ 連携"]
    GS["1. getting-started/<br />(理念・導入・クイックスタート)"]
    API["2. api/<br />(REST API・ガードレール・監視)"]
  end

  subgraph Core ["理論 ＆ 実証"]
    ARCH["3. architecture/<br />(決定数理・SAB・Gating・OOD安全弁)"]
    BENCH["4. benchmarks/<br />(精度・較正ECE・CPUレイテンシ・他実装との比較)"]
  end

  subgraph Implementation ["再現 ＆ 運用"]
    TRAIN["5. training/<br />(SFT・RLCD・事後較正・INT8量子化)"]
    OPS["6. operations/<br />(Docker・エアギャップ配備・CPU最適化)"]
  end

  Portal --> GS
  Portal --> API
  Portal --> ARCH
  Portal --> BENCH
  Portal --> TRAIN
  Portal --> OPS
```

---

## 目的・対象読者別おすすめルート

| あなたの目的                                | おすすめの閲覧順序                       | 主な対象ドキュメント                                                                                                                                          |
| :------------------------------------------ | :--------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **まず動かしてみたい**                      | 概要理解 → 起動 → 疎通確認               | [理念と価値](getting-started/overview.md) → [クイックスタート](getting-started/quickstart.md)                                                                 |
| **自社アプリ / バックエンドに組み込みたい** | API 仕様 → スキーマ定義 → ガードレール   | [API 共通仕様](api/index.md) → [POST /v1/systemone](api/systemone.md) → [入力ガードレール](api/guardrails.md)                                                 |
| **なぜ動くのか？数理と構造を知りたい**      | 全体設計 → プリミティブ数理 → 安全弁     | [アーキテクチャ全体像](architecture/index.md) → [プリミティブ数理](architecture/primitives.md) → [OOD 安全弁](architecture/ood-safety.md)                     |
| **実測性能とベンチマークを精査したい**      | 総括 → 較正性能 (ECE) → CPU 遅延         | [ベンチマーク総括](benchmarks/index.md) → [精度・較正 ECE](benchmarks/accuracy-calibration.md) → [レイテンシ・スループット](benchmarks/latency-throughput.md) |
| **自社独自データで再学習・最適化したい**    | 環境構築 → データセット → SFT/RLCD       | [学習基盤概要](training/index.md) → [データセット作成](training/datasets.md) → [多重タスク SFT](training/sft.md)                                              |
| **閉域網・オンプレミス環境へ配備したい**    | コンテナ選定 → エアギャップ配備 → 最適化 | [Docker 運用](operations/docker.md) → [エアギャップ配備](operations/airgap.md) → [CPU 最適化](operations/optimization.md)                                     |

---

## 各カテゴリの詳細とドキュメント一覧

### 1. [Getting Started](getting-started/overview.md)(導入編)

**対象**: 全員、新規導入検討者

`sokuto` の基本的な理念、なぜ自己回帰 LLM ではなく System One モデルが必要なのか、ローカル環境でミリ秒判定を体験するための最短ステップを解説

- [overview.md](getting-started/overview.md): プロジェクトの理念、業務の判断エンジンに求められる要件、ローカル運用のメリット
- [quickstart.md](getting-started/quickstart.md): リポジトリクローンから Docker Compose による起動チュートリアルと基本リクエスト疎通
- [installation.md](getting-started/installation.md): スタンドアロンバイナリ、Docker Compose、GHCR コンテナ、ソースビルド(Cargo)の導入手順

### 2. [API Reference](api/index.md)(インターフェース仕様編)

**対象**: アプリケーション開発者、バックエンドエンジニア

RESTful な推論エンドポイントの詳細仕様、型定義スキーマ、堅牢な本番運用のための入力サニタイズ・ガードレール、ヘルスチェックおよび Prometheus メトリクス仕様を網羅的に記載

- [index.md](api/index.md): API 共通仕様、認証方針、エンドポイント一覧、HTTP ステータスコード、エラーコード
- [systemone.md](api/systemone.md): `POST /v1/systemone` の完全仕様(State, Questions, Criteria, Answers, Gating レスポンス)
- [guardrails.md](api/guardrails.md): 実務入力ロバスト化(禁止パターンの遮断、上限の検証、線形化、縮約、記号正規化、日時の絶対化、バイモーダル検知)の動作原理と設定
- [monitoring.md](api/monitoring.md): `/health`, `/ready` によるプローブ設定と Prometheus メトリクス(12 種。レイテンシ・確信度分布・ゲーティング・DAG)仕様

### 3. [Architecture](architecture/index.md)(設計思想 & 数理仕様編)

**対象**: システムアーキテクト、研究開発者、コア開発者

Python による学習基盤と Rust による推論基盤の責務分離、3 大プリミティブ(Choice, Score, Noul)の数理モデル、候補の位置バイアスへの対策としての SAB、ヘルムホルツ自由エネルギーに基づく OOD 安全弁の仕組みを、配布モデルの実測と分けて解説

- [index.md](architecture/index.md): 全体設計、Python 学習境界と Rust 本番ランタイムの責務分離アーキテクチャ
- [primitives.md](architecture/primitives.md): Choice(Softmax)、Score(段階ごとの softmax と RPS)、Noul(差分シグモイドと BCE)の数理定義
- [attention-sab.md](architecture/attention-sab.md): 特殊トークン `[OP]` セントロイド初期化と置換同変アテンション(SAB: Set Attention Block)
- [gating.md](architecture/gating.md): 正規化エントロピー $\tilde{H}$ と Top-Margin $M$ による複合確信度スコアリングと Gating 機構
- [ood-safety.md](architecture/ood-safety.md): ヘルムホルツ自由エネルギー原理、低温安全弁回路(配布の Tier 2 の設定は $T_{\text{energy}}=0.15$)、ハイブリッド安全弁
- [runtime.md](architecture/runtime.md): ONNX Runtime の物理コア基準のスレッド数、セッションプール、確率の計算でのバッファの再利用、mimalloc の設定

### 4. [Benchmarks](benchmarks/index.md)(実機検証 & 性能評価編)

**対象**: モデル評価者、AI パフォーマンスエンジニア

Tier 1 (130M-INT8) と Tier 2 (310M-INT8) のスペック対比、Banking77-ja などでの分類精度、確率の較正(Adaptive ECE 約 27〜32% で、較正は不十分)、CPU 単一／バッチ推論遅延の実測データを、測定の条件とともに公開します。

- [index.md](benchmarks/index.md): Tier 1 (130M) vs Tier 2 (310M) のスペック対比表、ハードウェア環境、検証プロトコル
- [accuracy-calibration.md](benchmarks/accuracy-calibration.md): 判定精度(Banking77-ja の Choice は Tier 2 が約 86%、Tier 1 が約 58%。Noul は MARC-ja で約 96〜97%)、較正の実測(Adaptive ECE 約 27〜32%)
- [latency-throughput.md](benchmarks/latency-throughput.md): CPU 推論レイテンシ(Choice K=3 の p50 が Tier 1 約 13ms、Tier 2 約 23ms)、サーバー経由の遅延、バッチのスループット、スレッド数の比較
- [ood-evaluation.md](benchmarks/ood-evaluation.md): 自由エネルギー OOD 検知の評価(手作りの 26 件で、検知率は約 92%。Tier 2 は ID の約 31% も棄却)
- [quantization-parity.md](benchmarks/quantization-parity.md): FP32 と INT8 の判定一致率(診断用評価で約 93〜100%)、ファイル容量の削減率(Tier 1 約 45%、Tier 2 約 56%)
- [comparison.md](benchmarks/comparison.md): Laya や Cloudflare の Clef 系など、System One 形式の判定 API を持つ他の実装との、日本語での精度・較正・順序・遅延の比較

### 5. [Training](training/index.md)(学習・量子化パイプライン編)

**対象**: 機械学習エンジニア、データサイエンティスト

自社ドメインの独自タスクに対応させるためのデータセット準備、多重タスク SFT、厳密適格スコアに基づく RLCD 学習(配布モデルは通っていません)、事後温度較正、および動的 INT8 量子化パイプラインの再現手順を提供します。

- [index.md](training/index.md): `train/` ディレクトリ構成、`uv` による Python 仮想環境構築、学習ワークフロー概要
- [datasets.md](training/datasets.md): JGLUE 変換パイプライン、Evol-Instruct 合成データ生成の仕組み(データは同梱しません)、ハードネガティブ混入
- [sft.md](training/sft.md): 3 系統 Differential LR、複合損失(既定は CE / RPS / BCE。LS、Focal、EMD、ASL、InfoNCE は任意)の実装
- [rlcd.md](training/rlcd.md): 厳密適格スコアリング規則(Log / Spherical / Brier / RPS)に基づく RLCD(GRPO と Listwise DPO)と、効果の測定状況
- [calibration.md](training/calibration.md): 候補数バケット別正則化付き温度最適化と `calibration.json` 生成手順
- [quantization.md](training/quantization.md): ONNX エクスポート(動的バッチ・シーケンス)と Head FP32 保護ハイブリッド動的 INT8 量子化

### 6. [Operations](operations/index.md)(本番運用 & インフラ編)

**対象**: SRE、インフラエンジニア、セキュリティ担当者

本番環境へのデプロイメントパターン、Docker コンテナの運用、完全閉域網(エアギャップ)配備手順、CPU コア・メモリのチューニング、CI/CD のワークフローを解説

- [index.md](operations/index.md): 推論基盤のデプロイメントパターン一覧、可用性設計、セキュリティ境界
- [docker.md](operations/docker.md): マルチステージビルド(`Dockerfile.cpu`, `Dockerfile.dist`, `Dockerfile.allinone`)の使い分けと運用
- [airgap.md](operations/airgap.md): `package_release.sh` によるオフライン配布パッケージ作成と、`test_airgap.sh` による外部遮断下の起動の確認手順
- [optimization.md](operations/optimization.md): 物理コア自動検出、`SOKUTO_POOL_SIZE`、メモリのサイジング(Tier 2 の常駐は、macOS の実測で約 0.9〜1.6GB)
- [cicd.md](operations/cicd.md): GitHub Actions のリリース(Linux x86_64/arm64 と macOS arm64 のバイナリ、ブラウザ向けの WASM パッケージ、GHCR の Multi-Arch イメージ)、Rustdoc の公開、エクスポート検証、WASM のビルド確認のワークフロー
