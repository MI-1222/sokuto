# eval/score

Score の診断用評価です。

## ファイル

| ファイル              | 内容                                                                                                                                                          |
| :-------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `score_diagnostic.py` | コマンド。JGLUE JSTS の dev の文の類似度を 6 段階で問い、Score の指標を求める                                                                                 |
| `score_business.py`   | コマンド。業務の段階の評価セット (`score_sets/business.json`) で、段階数と説明文の形式ごとに測る。`--reversal` で段階の順序を反転した場合の期待値の動きを測る |
| `score_sets/`         | 業務の段階の評価セット                                                                                                                                        |

## 関係図

矢印は import の向きです (主なものだけ)。ラベルの付いた矢印は、読み書きや通信を表します。

```mermaid
flowchart LR
  diagnostic["score_diagnostic"] --> harness["eval/harness"]
  diagnostic --> jglue["data/converters/jglue*.py"]
  business["score_business"] --> harness
  business -->|"読む"| sets["score_sets/"]
  suite["eval/suite"] --> business
```

## 担当する範囲

- Score の指標と、段階の順序への頑健さの測定

## 担当しない範囲

- Score の損失と学習中の指標 (`training/`)
