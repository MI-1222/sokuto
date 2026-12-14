# eval/noul

Noul の診断用評価です。

## ファイル

| ファイル             | 内容                                                                                         |
| :------------------- | :------------------------------------------------------------------------------------------- |
| `noul_diagnostic.py` | コマンド。質問の対照 (肯定と否定)、State の対照、部分入力のプローブで、判定の一貫性を測る    |
| `noul_checklist.py`  | コマンド。切り口ごとのチェックリスト (否定、数値、例外、感情の反転、情報の欠落、回帰) で測る |
| `noul_sets/`         | 質問の対照、State の対照、チェックリストの評価セット                                         |

## 関係図

矢印は import の向きです (主なものだけ)。ラベルの付いた矢印は、読み書きや通信を表します。

各要素は、このディレクトリのファイルを青の太い枠、下のディレクトリを緑、ほかの場所を灰色の点線の枠で表します。

```mermaid
flowchart LR
  checklist["noul_checklist"] --> diagnostic["noul_diagnostic（進捗の間隔）"]
  checklist --> harness["eval/harness"]
  diagnostic --> harness
  diagnostic -->|"読む"| sets["noul_sets/"]
  checklist -->|"読む"| sets
  classDef own fill:#dbe7f7,stroke:#3f6aa8,stroke-width:2px,color:#1b2430
  classDef sub fill:#e6efe3,stroke:#6a8a5f,stroke-width:1px,color:#1b2430
  classDef ext fill:#f4f4f2,stroke:#9a9a96,stroke-width:1px,stroke-dasharray:4 3,color:#4a4a48
  class checklist,diagnostic own
  class sets sub
  class harness ext
```

## 担当する範囲

- Noul の判定の一貫性と、切り口ごとの正解率の測定

## 担当しない範囲

- Noul の損失と学習 (`training/`)
