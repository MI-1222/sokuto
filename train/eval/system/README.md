# eval/system

システム全体の Exit Criteria の判定と、反事実の対照セットの評価です。

## ファイル

| ファイル                          | 内容                                                                                               |
| :-------------------------------- | :------------------------------------------------------------------------------------------------- |
| `eval_exit_criteria.py`           | コマンド。DAG の制御、ガードレール、スキーマの変換、カスケード、自己進化の基準を判定する           |
| `verify_long_context_criteria.py` | コマンド。State と質問を分けた構成と、中間の特徴量のキャッシュの基準を判定する                     |
| `bench_counterfactual.py`         | 反事実の対照セット (前提を少し変えると判定が変わる組) で、DAG の判定を測る                         |
| `bench_multiclass.py`             | 多クラスの意図の分類のベンチマーク                                                                 |
| `prompt_recipe.py`                | 対照セットのデータの定義と読み込み、作るためのプロンプトの雛形。同梱の置き場 (`CONTRAST_SETS_DIR`) |
| `contrast_sets/`                  | 同梱の対照セット (Rust のテストも読む)                                                             |

## 関係図

矢印は import の向きです (主なものだけ)。ラベルの付いた矢印は、読み書きや通信を表します。

```mermaid
flowchart LR
  exit["eval_exit_criteria"] --> counterfactual["bench_counterfactual"]
  exit --> multiclass["bench_multiclass"]
  exit --> sdk[["sokuto-sdk（sokuto.schema、cascade）"]]
  exit --> self_evolution["pipeline/self_evolution"]
  counterfactual --> recipe["prompt_recipe"]
  recipe -->|"読む"| sets["contrast_sets/"]
  verify["verify_long_context_criteria"] --> models["models/dual_seq.py"]
  verify --> niah["data/benchmarks/niah_long.py"]
  suite["eval/suite"] --> recipe
  suite --> counterfactual
  rust["crates/sokuto-runtime/tests/counterfactual_dag.rs"] -.->|"読む"| sets
```

## 担当する範囲

- システム全体の基準の判定と、そのレポート
- 反事実の対照セットの定義と同梱

## 担当しない範囲

- 配布モデル単体の診断 (ほかのサブパッケージ)
