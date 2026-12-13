# calibration

学習済みモデルの温度を、質問の型と候補数のバケットごとに求め直す事後較正と、その評価です。
配布する `calibration.json` は、`notebooks/04_temperature_scaling.py` がこのパッケージを使って書き出します。
手順と判定の基準は [docs/training/calibration.md](../../docs/training/calibration.md) にあります。

## ファイル

| ファイル                   | 内容                                                                                                                                                                                                                       |
| :------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `config.py`                | 較正の設定 (`CalibrationRunConfig`)。探索の範囲、バケットの定義と、バケットの式 (`matches_bucket_expr`)                                                                                                                    |
| `optimizer.py`             | 検証データのロジットを集め (`LogitCache`)、バケットごとに NLL を最小にする温度を求める (`TemperatureOptimizer`)                                                                                                            |
| `evaluator.py`             | 較正の指標。ECE (等幅と等頻度)、NLL、Brier スコア、確信度の区間ごとの正解率、Wilson の信頼区間、信頼性図のデータ                                                                                                           |
| `reporter.py`              | 達成条件の合否の判定 (`evaluate_exit_criteria`) と、JSON と Markdown のレポート                                                                                                                                            |
| `diagram.py`               | 信頼性図と、較正の前後の比較の図の描画                                                                                                                                                                                     |
| `run_eval.py`              | コマンド。保存済みの指標から、図、合否、レポートを作る                                                                                                                                                                     |
| `verify_model_criteria.py` | コマンド。チェックポイントを検証データで評価し、固定の基準で合否を表示する (`calibration.json` は書き出さない)。Rust のガードレールのテスト (`cargo test -p sokuto-server --test guardrails`) も実行し、結果を合否に入れる |

## 関係図

矢印は import の向きです。`common/` への矢印は省きます。

各要素は、このディレクトリのファイルを青の太い枠、ほかの場所を灰色の点線の枠で表します。

```mermaid
flowchart LR
  run_eval["run_eval（コマンド）"] --> reporter["reporter"]
  run_eval --> diagram["diagram"]
  exit["verify_model_criteria（コマンド）"] --> optimizer["optimizer"]
  exit --> config["config"]
  notebook["notebooks/04_temperature_scaling"] --> optimizer
  notebook --> config
  optimizer --> config
  optimizer --> evaluator["evaluator"]
  optimizer --> reporter
  optimizer --> diagram
  optimizer --> contract["contract.py（calibration.json の形式）"]
  optimizer --> schema["data/schema.py（質問の型）"]
  evaluator --> contract
  exit --> training["training（検証データの準備）"]
  exit --> models["models"]
  classDef own fill:#dbe7f7,stroke:#3f6aa8,stroke-width:2px,color:#1b2430
  classDef ext fill:#f4f4f2,stroke:#9a9a96,stroke-width:1px,stroke-dasharray:4 3,color:#4a4a48
  class run_eval,reporter,diagram,exit,optimizer,config,evaluator own
  class notebook,contract,schema,training,models ext
```

`eval/ood/virtual_none.py` は `config.matches_bucket_expr` を、`eval/system/bench_multiclass.py` は `CalibrationEvaluator` を使います。

## 担当する範囲

- 温度の最適化と、バケットごとの温度の決定
- 較正の指標の計算、合否の判定、図とレポート

## 担当しない範囲

- `calibration.json` の形式の定義 (`contract.py` の `CalibrationConfig`)。Rust のランタイムとの契約です
- 配布モデル (INT8 の ONNX) をサーバー経由で測る較正の評価 (`eval/`)
- 学習中の検証の指標 (`training/sft/validation_metrics.py`)
