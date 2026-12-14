# data/synthetic/long_context

契約書や規程のような長い文書から、条項の依存関係をたどる判断のデータを作るパイプラインです。
LLM は使わず、規則に沿って組み立てます。

## ファイル

| ファイル                  | 内容                                                             |
| :------------------------ | :--------------------------------------------------------------- |
| `dag_extractor.py`        | 文書の条項と、条項どうしの参照 (依存関係の有向グラフ) を取り出す |
| `multihop_synthesizer.py` | 依存関係を複数たどって答える判断のシナリオを作る                 |
| `contrast_generator.py`   | 判断を変える最小の書き換えの組 (対照のペア) を作る               |
| `ood_injector.py`         | 範囲外 (該当なし) のサンプルを、決まった割合で混ぜる             |
| `pipeline.py`             | 上の手順を順に実行し、`UnifiedSample` の列にする                 |

## 関係図

矢印は import の向きです (主なものだけ)。

各要素は、このディレクトリのファイルを青の太い枠、ほかの場所を灰色の点線の枠で表します。

```mermaid
flowchart LR
  pipeline["pipeline"] --> dag["dag_extractor"]
  pipeline --> multihop["multihop_synthesizer"]
  pipeline --> contrast["contrast_generator"]
  pipeline --> ood["ood_injector"]
  multihop --> dag
  contrast --> multihop
  ood --> multihop
  converter["data/converters/synthetic_long.py"] --> pipeline
  classDef own fill:#dbe7f7,stroke:#3f6aa8,stroke-width:2px,color:#1b2430
  classDef ext fill:#f4f4f2,stroke:#9a9a96,stroke-width:1px,stroke-dasharray:4 3,color:#4a4a48
  class pipeline,dag,multihop,contrast,ood own
  class converter ext
```

## 担当する範囲

- 長文の判断のサンプルの組み立て (依存関係、対照のペア、範囲外の混入)

## 担当しない範囲

- 長い入力を扱うモデルの拡張 (`models/long_context.py`、`models/dual_seq.py`)
- 長文の検証の基準の判定 (`eval/system/verify_long_context_criteria.py`)
