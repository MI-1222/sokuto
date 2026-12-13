# eval/system

システム全体の Exit Criteria の判定です。反事実の対照セットの評価は `eval/counterfactual` にあります。

## ファイル

| ファイル                          | 内容                                                                                     |
| :-------------------------------- | :--------------------------------------------------------------------------------------- |
| `verify_system_criteria.py`       | コマンド。DAG の制御、ガードレール、スキーマの変換、カスケード、自己進化の基準を判定する |
| `verify_long_context_criteria.py` | コマンド。State と質問を分けた構成と、中間の特徴量のキャッシュの基準を判定する           |
| `bench_multiclass.py`             | 多クラスの意図の分類のベンチマーク                                                       |

## 関係図

矢印は import の向きです (主なものだけ)。

各要素は、このディレクトリのファイルを青の太い枠、ほかの場所を灰色の点線の枠で表します。

```mermaid
flowchart LR
  exit["verify_system_criteria"] --> counterfactual["eval/counterfactual（対照セット）"]
  exit --> multiclass["bench_multiclass"]
  exit --> sdk[["sokuto-sdk（sokuto.schema、cascade）"]]
  exit --> self_evolution["pipeline/self_evolution"]
  multiclass --> calibration["calibration/evaluator.py"]
  verify["verify_long_context_criteria"] --> models["models/dual_seq.py"]
  verify --> niah["data/benchmarks/niah_long.py"]
  classDef own fill:#dbe7f7,stroke:#3f6aa8,stroke-width:2px,color:#1b2430
  classDef ext fill:#f4f4f2,stroke:#9a9a96,stroke-width:1px,stroke-dasharray:4 3,color:#4a4a48
  class exit,multiclass,verify own
  class counterfactual,self_evolution,calibration,models,niah,sdk ext
```

## 担当する範囲

- システム全体の基準の判定と、そのレポート

## 担当しない範囲

- 配布モデル単体の診断 (ほかのサブパッケージ)
- 反事実の対照セットの定義と判定 (`eval/counterfactual`)
