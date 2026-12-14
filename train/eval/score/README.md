# eval/score

Score の診断用評価です。

## ファイル

| ファイル              | 内容                                                                                                                                                          |
| :-------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `score_diagnostic.py` | コマンド。JGLUE JSTS の dev の文の類似度を 6 段階で問い、Score の指標を求める                                                                                 |
| `score_business.py`   | コマンド。業務の段階の評価セット (`score_sets/business.json`) で、段階数と説明文の形式ごとに測る。`--reversal` で段階の順序を反転した場合の期待値の動きを測る |
| `score_sets/`         | 業務の段階の評価セット                                                                                                                                        |

## 関係図

矢印は import の向きです (主なものだけ)。ただし、`score_sets/` への「読む」の矢印は、ファイルを読む関係です。

各要素は、このディレクトリのファイルを青の太い枠、下のディレクトリを緑、ほかの場所を灰色の点線の枠で表します。

```mermaid
flowchart LR
  diagnostic["score_diagnostic"] --> harness["eval/harness"]
  diagnostic -->|"JSTS の取得元、尺度、基準、サブセットの名前"| jglue["data/converters/jglue*.py"]
  business["score_business"] --> harness
  business -->|"読む"| sets["score_sets/"]
  suite["eval/suite"] --> business
  classDef own fill:#dbe7f7,stroke:#3f6aa8,stroke-width:2px,color:#1b2430
  classDef sub fill:#e6efe3,stroke:#6a8a5f,stroke-width:1px,color:#1b2430
  classDef ext fill:#f4f4f2,stroke:#9a9a96,stroke-width:1px,stroke-dasharray:4 3,color:#4a4a48
  class diagnostic,business own
  class sets sub
  class harness,jglue,suite ext
```

`score_diagnostic` は、JSTS の取得元とリビジョン、尺度と基準を変換器 (`data/converters/jglue.py`、`jglue_jsts.py`) から読み込み、学習データとそろえて評価します。サブセットの名前は、変換器のクラス (`JGlueJSTSConverter.subset`) から読みます。指示文は、学習データとは別の固定の文です。評価から変換器への依存ですが、学習データの作り直しで変換器の構成を見直すため、今は変えていません。

## 担当する範囲

- Score の指標と、段階の順序への頑健さの測定

## 担当しない範囲

- Score の損失と学習中の指標 (`training/`)
