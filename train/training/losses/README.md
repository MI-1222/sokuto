# training/losses

SFT と粗密の SFT が使う損失です。型が混ざったバッチの複合損失と、型ごとの損失を持ちます。

## ファイル

| ファイル              | 内容                                              |
| :-------------------- | :------------------------------------------------ |
| `loss.py`             | 型が混ざったバッチの複合損失 (`JevMultiTaskLoss`) |
| `type_keys.py`        | 損失と指標で質問の型を表す名前                    |
| `choice_losses.py`    | Choice の損失 (ラベル平滑化と Focal Loss)         |
| `score_losses.py`     | Score の順序尺度の損失 (EMD、RPS)                 |
| `noul_losses.py`      | Noul の 2 値の損失 (BCE、ASL)                     |
| `auxiliary_losses.py` | 補助の損失と罰則 (説明文の有無の偏り、InfoNCE)    |

## 関係図

矢印は import の向きです (主なものだけ)。

各要素は、このディレクトリのファイルを青の太い枠、ほかの場所を灰色の点線の枠で表します。

```mermaid
flowchart LR
  loss["loss"] --> parts["choice_losses、score_losses、noul_losses、auxiliary_losses"]
  loss --> type_keys["type_keys"]
  sft["training/sft"] -->|"trainer、diagnostics"| loss
  sft -->|"diagnostics、validation_metrics"| type_keys
  hierarchical["training/hierarchical（hierarchical_loss）"] -->|"Choice の損失"| parts
  classDef own fill:#dbe7f7,stroke:#3f6aa8,stroke-width:2px,color:#1b2430
  classDef ext fill:#f4f4f2,stroke:#9a9a96,stroke-width:1px,stroke-dasharray:4 3,color:#4a4a48
  class loss,parts,type_keys own
  class sft,hierarchical ext
```

## 担当する範囲

- SFT の複合損失と型ごとの損失、型ごとの重み付け
- 損失と指標で使う質問の型の名前

## 担当しない範囲

- RLCD の損失 (`training/rlcd/rlcd_loss.py`) と粗密の損失 (`training/hierarchical/hierarchical_loss.py`)
- 学習ループと指標の集計 (`training/sft/`)
