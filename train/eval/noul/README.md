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

```mermaid
flowchart LR
  checklist["noul_checklist"] --> diagnostic["noul_diagnostic（進捗の間隔）"]
  checklist --> harness["eval/harness"]
  diagnostic --> harness
  diagnostic -->|"読む"| sets["noul_sets/"]
  checklist -->|"読む"| sets
```

## 担当する範囲

- Noul の判定の一貫性と、切り口ごとの正解率の測定

## 担当しない範囲

- Noul の損失と学習 (`training/`)
