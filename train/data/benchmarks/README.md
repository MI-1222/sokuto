# data/benchmarks

学習と評価で使う、小さなベンチマークのデータです。

## ファイル

| ファイル                   | 内容                                                                      |
| :------------------------- | :------------------------------------------------------------------------ |
| `banking77_ja_test.jsonl`  | Banking77 の意図の日本語の検証用の発話。`generate_banking77_ja.py` が作る |
| `generate_banking77_ja.py` | コマンド。上の JSONL を、このディレクトリに作り直す                       |
| `niah_long.py`             | 日本語の NIAH (長い文の中から 1 文を探す) の対照のサンプル                |

## 関係図

矢印は import の向きです (主なものだけ)。ラベルの付いた矢印は、読み書きや通信を表します。

各要素は、このディレクトリのファイルを青の太い枠、ほかの場所を灰色の点線の枠で表します。

```mermaid
flowchart LR
  generate["generate_banking77_ja（コマンド）"] --> hierarchical["data/hierarchical.py（意図の一覧）"]
  generate -->|"書き出す"| jsonl["banking77_ja_test.jsonl"]
  niah["niah_long"] --> schema["data/schema.py"]
  converter["data/converters/niah.py"] --> niah
  verify["eval/system/verify_long_context_criteria.py"] --> niah
  readers["eval/choice、eval/ood、eval/external、eval/system"] -.->|"読む"| jsonl
  classDef own fill:#dbe7f7,stroke:#3f6aa8,stroke-width:2px,color:#1b2430
  classDef ext fill:#f4f4f2,stroke:#9a9a96,stroke-width:1px,stroke-dasharray:4 3,color:#4a4a48
  class generate,jsonl,niah own
  class hierarchical,schema,converter,verify,readers ext
```

## 担当する範囲

- リポジトリに同梱する、小さなベンチマークのデータと、その作り方

## 担当しない範囲

- 配布モデルの評価セット (`eval/` の `*_sets/`)
- 公開データセットの取得 (`data/converters/`)
