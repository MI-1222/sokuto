# sokuto モデル学習・量子化ガイド

`sokuto` の非自己回帰型判断エンジンを、
自社ドメインの独自タスクやプライベートコーパスへ適合させるための
学習・事後較正・ONNX エクスポート・動的 INT8 量子化パイプラインの手順を示します。

> [!NOTE]
> この章は、**学習コードの現行の構成と既定値**を説明します。
> Hugging Face Hub で配布している Tier 1 / Tier 2 の構成は、この構成とは異なります。
> 配布モデルの構成は、次のとおりです。
>
> - Tier 2: SAB と Choice のヘッドを持つ。RLCD は通っていない
> - Tier 1: SAB も型ごとのヘッドも持たない。RLCD は通っていない
>
> 配布モデルの実測値は [ベンチマーク (docs/benchmarks/index.md)](../benchmarks/index.md) にあります。

---

## 1. パイプライン全体像

モデル学習・量子化パイプラインは、Python 学習環境(`train/`)で実行され、
最終的に Rust 推論ランタイム(`crates/sokuto-runtime`)が要求する成果物バンドル(`models/`)を出力します。

```mermaid
flowchart TD
  subgraph Data ["1. データ構築 （train/data/)"]
    D1["JGLUE / 業務規約 / 独自JSONL"] --> DP["UnifiedDatasetBuilder<br/>（動的 Criteria シャッフル)"]
    D2["LLM 合成データ （任意。データは同梱しない)"] --> DP
    DP --> DS["学習・検証・較正用データセット"]
  end

  subgraph Train ["2. モデル学習 （train/training/）"]
    DS --> SFT["SFT （教師あり指示学習）<br/>3系統 Differential LR<br/>複合損失 JevMultiTaskLoss （既定は CE / RPS / BCE）"]
    SFT --> SFT_CKPT["SFT 最良チェックポイント"]
    SFT_CKPT --> RLCD["RLCD （較正強化学習 / 任意）<br/>厳密適格スコア報酬<br/>GRPO / Listwise DPO"]
    RLCD --> BEST_CKPT["最適化済みモデル重み"]
  end

  subgraph Calib ["3. 事後較正 （train/calibration/）"]
    BEST_CKPT --> CACHE["検証セット・ロジットキャッシュ"]
    CACHE --> OPT["正則化付き温度最適化<br/>（Bounded Brent 法）"]
    OPT --> CALIB_JSON["calibration.json<br/>（候補数バケット別最適温度）"]
  end

  subgraph Export ["4. エクスポート ＆ 量子化 （train/export/）"]
    BEST_CKPT --> ONNX_EXP["ONNX 動的軸エクスポート<br/>（TorchScript 方式 / Opset 17）"]
    ONNX_EXP --> FP32_ONNX["FP32 ONNX モデル"]
    FP32_ONNX --> QUANT["ハイブリッド動的 INT8 量子化<br/>（決定ヘッド側のノードを FP32 のまま除外）"]
    QUANT --> INT8_ONNX["INT8 ONNX モデル"]
    CALIB_JSON --> BUNDLE["成果物バンドル統合"]
    INT8_ONNX --> BUNDLE
    BUNDLE --> RUNTIME["Rust 本番推論ランタイム<br/>（例: models/quantized/ （Tier 1）、models/modernbert-310m-int8/ （Tier 2））"]
  end
```

---

## 2. ディレクトリ構成 (`train/`)

学習基盤はプロジェクトルート直下の `train/` ディレクトリに集約されています。

```txt
train/
├── pyproject.toml              # Python 依存関係定義 (Python >= 3.13)
├── uv.lock                     # 再現性を担保する厳密なロックファイル
├── contract.py                 # Python ↔ Rust ランタイム成果物引き渡し契約
├── main.py                     # SFT 学習の統一エントリーポイント
├── common/                     # 複数の工程が使う、工程に依存しない処理 (Git の情報、乱数のシード、終了コードなど)
├── data/                       # データローダー・変換器・合成パイプライン
│   ├── benchmarks/             # ベンチマークのデータと、その生成コマンド
│   ├── converters/             # JGLUE / OSS コーパス変換器
│   ├── synthetic/              # 合成データ生成パイプライン (生成済みのデータは同梱しない)
│   ├── builders.py             # 統一データセットビルダー
│   ├── formatter.py            # [OP] マーカー挿入・動的シャッフル
│   └── schema.py               # データ型スキーマ定義 (Choice / Score / Noul)
├── models/                     # モデルアーキテクチャ定義
│   ├── backbone.py             # ModernBERT 日本語バックボーンローダー
│   └── decision_head.py        # 型の FiLM・SAB・スカラー MLP からなるデシジョンヘッド
├── training/                   # 学習ループ・最適化エンジン
│   ├── losses/
│   │   └── loss.py             # 幾何学的複合損失エンジン (JevMultiTaskLoss)
│   ├── sft/
│   │   ├── config.py           # SFT ハイパーパラメータ設定
│   │   ├── trainer.py          # SFT トレーナー本体
│   │   └── run_sft.py          # SFT 実行スクリプト
│   ├── rlcd/
│   │   ├── scoring.py          # 厳密適格スコアリング規則エンジン
│   │   ├── rlcd_config.py      # RLCD / Listwise DPO 設定
│   │   ├── rlcd_trainer.py     # RLCD トレーナー本体
│   │   └── run_rlcd.py         # RLCD 実行スクリプト
│   └── hierarchical/           # 粗密の階層の SFT
├── calibration/                # 事後温度較正エンジン
│   ├── config.py               # 較正バケット定義・設定
│   ├── optimizer.py            # Bounded Brent 法による温度最適化
│   ├── evaluator.py            # ECE・Brier・信頼性ダイアグラム評価
│   ├── verify_model_criteria.py # 検証データでの合否判定の一括評価 CLI (calibration.json は出力しない)
│   └── run_eval.py             # 保存済みのメトリクスから、図とレポートを生成する CLI
├── export/                     # ONNX 出力・量子化
│   ├── exporter.py             # ONNX 動的軸エクスポート
│   ├── quantize.py             # Head FP32 保護ハイブリッド動的 INT8 量子化
│   ├── validator.py            # PyTorch ↔ ONNX の形状の検証と、検証ゲート
│   ├── bundle.py               # Rust 配布バンドルパッケージャ
│   └── run_export.py           # FP32 の ONNX エクスポートとバンドル生成 CLI (量子化は export.quantize)
├── eval/                       # 配布モデルの評価 (Choice・Score・Noul・OOD の診断用評価など)
├── pipeline/                   # 運用で使うパイプライン (CoT の自己進化蒸留)
├── notebooks/                  # marimo のノートブック
├── testing/                    # テストで共有する補助関数と軽い部品
└── runs/                       # 学習と評価の出力先 (git の管理外)
```

---

## 3. 環境構築手順 (`uv`)

本プロジェクトでは、高速かつ決定論的な環境再現のために [`uv`](https://docs.astral.sh/uv/) を採用しています。
Python 3.13 以上の環境を自動的に管理します。

### 仮想環境の初期化と依存パッケージの同期

リポジトリ直下の `train/` ディレクトリに移動し、`uv sync` を実行します。

```bash
cd train

# 仮想環境の作成と依存関係のインストール
uv sync
```

仮想環境内の健全性を確認するため、ユニットテストを実行します。

```bash
# 基本ユニットテストの実行
uv run pytest -v -m "not slow"
```

すべてのテストが `PASSED` となれば、学習基盤の準備は完了です。

---

## 4. モデル Tier 構成と選択基準

`sokuto` では、
要求レイテンシと、候補数や説明文の有無に応じて 2 つのモデル Tier を提供しています。
本ドキュメントでは配布の既定である **Tier 2 (310M)** を主軸に解説します。

| 項目                          | Tier 2 (配布の既定)                                                 | Tier 1 (超低遅延)                                                                                                             | 備考                                                                                                                                                                                                    |
| :---------------------------- | :------------------------------------------------------------------ | :---------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **バックボーン**              | `sbintuitions/modernbert-ja-310m`                                   | `sbintuitions/modernbert-ja-130m`                                                                                             | 形態素解析器不要の BPE トークナイザー                                                                                                                                                                   |
| **パラメータ数**              | 約 310M                                                             | 約 130M                                                                                                                       | デシジョンヘッド含む                                                                                                                                                                                    |
| **INT8 モデルのファイル容量** | **537.5 MiB** (563,632,511 B、FP32 比 55.62% 減)                    | **278.4 MiB** (291,956,556 B、FP32 比 44.95% 減)                                                                              | ファイル容量であり、常駐メモリではない。Tier 2 の常駐メモリは約 0.9〜1.6GB、長い State では約 2.9〜3.3GB。Tier 1 はピークが約 1.5GB (回によって約 1.1〜1.5GB。macOS、プール 1、2,352 文字の State まで) |
| **CPU 推論遅延 (p50)**        | **23.47 ms**                                                        | **12.88 ms**                                                                                                                  | 短い State、1 問、Choice (K=3)、トークナイズから決定の解決まで、Apple M4 Pro、反復 500 回、5 回の p50 の中央値。サーバー経由の実際の入力では、これより長い                                              |
| **想定する用途**              | 説明文のある少数の候補への一次振り分け (人や System 2 の確認と併用) | 大量のイベントの粗い振り分け、低遅延の前段フィルタ (正解率は Tier 2 より大きく低い。誤りを許容できるか、確認が入る場合に限る) | 配布モデルの精度の差は、[ベンチマーク](../benchmarks/index.md) を参照                                                                                                                                   |

学習時のバッチサイズ、勾配累積、混合精度は、利用するハードウェアに合わせて選びます。
必要な VRAM の目安は、測っていません。

> [!TIP]
> **Tier の切り替え方法**
>
> SFT 学習 (`training.sft.run_sft` / `main.py`) では、`--model-name-or-path` 引数により Tier を切り替えます。
>
> - Tier 2 (標準): `--model-name-or-path sbintuitions/modernbert-ja-310m`
> - Tier 1 (軽量): `--model-name-or-path sbintuitions/modernbert-ja-130m`
>
> 後続の RLCD 学習 (`training.rlcd.run_rlcd`) では、
> `--checkpoint-dir` で該当 Tier のチェックポイントを引き継ぎます。
> ONNX エクスポート (`export.run_export`) では、
> チェックポイント同梱の `config.json` からバックボーンが自動判定されます (明示指定時は `--backbone` 引数を使用)。

---

## 5. ドキュメント一覧

学習・量子化ガイドは以下の 5 つのステップで構成されています。

1. **[データセット作成ガイド (datasets.md)](datasets.md)**:
   JGLUE 変換パイプライン、合成データ生成の仕組み (データは同梱しない)、ネガティブサンプリング、動的シャッフル、および自社独自データの追加手順。
2. **[多重タスク SFT ガイド (sft.md)](sft.md)**:
   3 系統 Differential LR、複合損失エンジン(既定は CE / RPS / BCE。LS・Focal・EMD・ASL・InfoNCE は任意)、および SFT 学習実行手順。
3. **[RLCD / Listwise DPO ガイド (rlcd.md)](rlcd.md)**:
   厳密適格スコアリング規則(Log / Spherical / Brier / RPS)に基づく確率較正強化学習と選好アライメント手順。
4. **[事後温度較正ガイド (calibration.md)](calibration.md)**:
   候補数バケット別 Bounded Brent 法による温度最適化と `calibration.json` 生成、信頼性ダイアグラム評価。
5. **[ONNX エクスポート ＆ INT8 量子化ガイド (quantization.md)](quantization.md)**:
   動的軸 ONNX エクスポート、エクスポートの検証ゲート、Head FP32 保護ハイブリッド動的 INT8 量子化、パリティ検証、および Rust 向けバンドル生成。
