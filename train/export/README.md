# export

学習済みのチェックポイントを ONNX に書き出し、INT8 に量子化して、Rust のランタイムが読む成果物のバンドルにします。
書き出したモデルが PyTorch と同じ判定をすることを、いくつかの確認 (ゲート) で確かめます。
手順は [docs/training/quantization.md](../../docs/training/quantization.md) にあります。

## コマンド

| コマンド                          | 内容                                                                                                                                                |
| :-------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------- |
| `export.run_export`               | FP32 の ONNX の書き出し、形状の検証とゲート、バンドルの生成                                                                                         |
| `export.quantize`                 | INT8 の量子化、FP32 とのパリティの検証、グラフの監査                                                                                                |
| `export.behavior_gate`            | データに依存しない振る舞いを確かめる。候補の置換同変性、パディングの不変性、小さなモデルを過学習させての型の切り替え (書き出しと量子化の後も残るか) |
| `export.parity_gate`              | 診断用評価の一式の記録を、FP32 と量子化後で突き合わせる                                                                                             |
| `export.fixture_gate`             | 配布するモデルのフィクスチャを作り、Rust のサーバーの値と照合する                                                                                   |
| `export.train_loop_parity`        | 学習時の検証値を、書き出したモデルで同じ手順で再現する                                                                                              |
| `export.generate_parity_fixtures` | Rust のパリティのテストが読む、Python の参照値を作る                                                                                                |
| `export.contract_fixtures`        | Rust の契約の結合テストに使う、小さなモデルのバンドルを作る                                                                                         |
| `export.export_dual`              | State と質問を分けた構成を、2 つの ONNX に書き出す                                                                                                  |
| `export.upload_hf`                | 成果物を Hugging Face Hub に公開する。公開する意図があるときだけ実行する                                                                            |

## ファイル

上のコマンドのほかに、次のモジュールがあります。

| ファイル               | 内容                                                                                   |
| :--------------------- | :------------------------------------------------------------------------------------- |
| `exporter.py`          | `JevDecisionModel` を ONNX に書き出す (動的な軸はバッチ、系列長、候補数)               |
| `validator.py`         | 書き出した ONNX を、PyTorch と比べて検証し、検証のゲートを実行する                     |
| `validation_result.py` | 検証の結果の型 (`ValidationResult`、ゲートとテストケースの結果)                        |
| `bundle.py`            | 成果物のバンドル (`model.onnx`、トークナイザー、`calibration.json`、メタデータ) の生成 |
| `graph_audit.py`       | ONNX のグラフの監査 (型の入力、決定ヘッドが FP32 のまま残ること、量子化の範囲)         |
| `head_nodes.py`        | 量子化から除く決定ヘッドの演算を、グラフの接続から決める                               |
| `sequence_padding.py`  | ランタイムと同じ系列長の切り上げ (4 の倍数) とパディングの ID                          |
| `type_switch_task.py`  | 型で正解の規則が変わる人工のタスクと、それを過学習させる小さなモデル                   |

## 関係図

矢印は import の向きです (主なものだけ)。検証 (`validator`) はゲート (`behavior_gate`) を経てバンドルの生成と量子化 (`bundle`、`quantize`) を読み込むため、バンドルが要約を書き出す検証の結果の型は `validation_result` に分けて、循環を避けています。

各要素は、このディレクトリのファイルを青の太い枠、ほかの場所を灰色の点線の枠で表します。

```mermaid
flowchart LR
  run_export["run_export"] --> exporter["exporter"]
  run_export --> validator["validator"]
  run_export --> bundle["bundle"]
  validator --> result["validation_result"]
  bundle --> result
  quantize["quantize"] --> bundle
  quantize --> graph_audit["graph_audit"]
  graph_audit --> head_nodes["head_nodes"]
  validator --> parity_gate["parity_gate"]
  validator --> graph_audit
  validator --> behavior_gate["behavior_gate"]
  behavior_gate --> type_switch["type_switch_task"]
  behavior_gate --> quantize
  behavior_gate --> bundle
  behavior_gate -->|"混在バッチの組み立て"| parity_gate
  parity_gate --> padding["sequence_padding"]
  generate["generate_parity_fixtures"] --> padding
  fixture_gate["fixture_gate"] --> generate
  contract_fixtures["contract_fixtures"] --> behavior_gate
  train_loop["train_loop_parity"] --> run_export
  train_loop --> training["training"]
  behavior_gate --> harness["eval/harness（問い合わせ、サーバーの起動）"]
  fixture_gate --> harness
  parity_gate --> suite["eval/suite（一式の記録の形）"]
  parity_gate --> harness
  fixture_gate --> robustness["eval/robustness（バッチのずれ）"]
  exporter --> contract["contract.py（テンソルの名前と形）"]
  bundle --> contract
  classDef own fill:#dbe7f7,stroke:#3f6aa8,stroke-width:2px,color:#1b2430
  classDef ext fill:#f4f4f2,stroke:#9a9a96,stroke-width:1px,stroke-dasharray:4 3,color:#4a4a48
  class run_export,exporter,validator,bundle,result,quantize,graph_audit,head_nodes,parity_gate,behavior_gate,type_switch,padding,generate,fixture_gate,contract_fixtures,train_loop own
  class training,harness,suite,robustness,contract ext
```

## 担当する範囲

- ONNX の書き出し、INT8 の量子化、成果物のバンドルの生成
- 書き出したモデルと PyTorch、Rust のサーバーとの一致の確認
- 成果物の公開

## 担当しない範囲

- テンソルの名前と形、`calibration.json` の形式の定義 (`contract.py`)
- 温度の較正 (`calibration/`)
- 推論の実行 (Rust の `crates/`)
