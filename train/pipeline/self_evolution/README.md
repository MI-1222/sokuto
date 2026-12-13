# pipeline/self_evolution

運用中にエスカレーションした難しい事例を集め、フロンティアの LLM の推論 (CoT) を中間の判断の列に直して、モデルを学習し直す自己進化のパイプラインです。
個人情報の匿名化、2 つの LLM による照合、過去のデータとの混ぜ方、回帰の品質の判定を含みます。

このパイプラインを実行するコマンドはありません。
`eval/system/verify_system_criteria.py` が、設定、記録、品質の判定 (`config.py`、`log_store.py`、`quality_gate.py`) を使って、健全性の基準を判定します。
それ以外のモジュール (クライアント、蒸留、学習、統合の実行) は、テストからだけ呼ばれます。

## ファイル

| ファイル               | 内容                                                                            |
| :--------------------- | :------------------------------------------------------------------------------ |
| `config.py`            | パイプラインの設定 (匿名化、照合、リプレイ、蒸留、差分プライバシー、品質の判定) |
| `log_store.py`         | エスカレーションした事例の記録                                                  |
| `anonymizer.py`        | HMAC による一貫した疑似匿名化                                                   |
| `clients.py`           | フロンティアの LLM の非同期のクライアント                                       |
| `verifier.py`          | 2 つの LLM による照合                                                           |
| `cot_distiller.py`     | LLM の推論を、中間の判断の列に直す                                              |
| `replay_buffer.py`     | 新しい事例と過去のデータを、決まった比率で混ぜる                                |
| `distillation_loss.py` | 蒸留の損失                                                                      |
| `trainer.py`           | 下位の層を固定し、勾配に雑音を足して学習する                                    |
| `quality_gate.py`      | 回帰のテストの品質の判定                                                        |
| `runner.py`            | 上の手順を順に実行する                                                          |

## 関係図

矢印は import の向きです (主なものだけ)。

各要素は、このディレクトリのファイルを青の太い枠、ほかの場所を灰色の点線の枠で表します。

```mermaid
flowchart LR
  runner["runner"] --> log_store["log_store"]
  runner --> anonymizer["anonymizer"]
  runner --> verifier["verifier"]
  runner --> cot["cot_distiller"]
  runner --> replay["replay_buffer"]
  runner --> trainer["trainer"]
  runner --> quality_gate
  clients["clients"] -->|"照合のクライアントの型"| verifier
  trainer --> loss["distillation_loss"]
  trainer --> data["data（Dataset、整形）"]
  quality_gate["quality_gate"] --> config["config"]
  quality_gate --> log_store
  trainer --> replay
  log_store --> anonymizer
  verifier --> log_store
  cot --> verifier
  replay --> config
  exit["eval/system/verify_system_criteria"] --> quality_gate
  exit --> log_store
  exit --> config
  classDef own fill:#dbe7f7,stroke:#3f6aa8,stroke-width:2px,color:#1b2430
  classDef ext fill:#f4f4f2,stroke:#9a9a96,stroke-width:1px,stroke-dasharray:4 3,color:#4a4a48
  class runner,log_store,anonymizer,verifier,cot,replay,trainer,clients,loss,quality_gate,config own
  class data,exit ext
```

## 担当する範囲

- 運用中の事例から、学習し直すデータを作って学習する手順

## 担当しない範囲

- 最初の学習 (`training/`)
- 配布モデルの評価 (`eval/`)
