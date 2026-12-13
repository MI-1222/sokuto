# training/hierarchical

粗い候補と細かい候補の 2 段で学習する、粗密の階層の SFT です。

## コマンド

| コマンド                                     | 内容                              |
| :------------------------------------------- | :-------------------------------- |
| `training.hierarchical.run_hierarchical_sft` | 粗い候補と細かい候補の 2 段の SFT |

## ファイル

| ファイル                  | 内容                                        |
| :------------------------ | :------------------------------------------ |
| `hierarchical_config.py`  | 粗密の SFT の設定                           |
| `hierarchical_loss.py`    | 粗密の損失と、階層の整合性の正則化          |
| `hierarchical_trainer.py` | 粗密の SFT の学習ループと、2 段の推論の再現 |
| `run_hierarchical_sft.py` | 粗密の SFT のコマンド                       |

## 関係図

矢印は import の向きです (主なものだけ)。

```mermaid
flowchart LR
  run["run_hierarchical_sft"] --> trainer["hierarchical_trainer"]
  run --> config["hierarchical_config"]
  trainer --> config
  trainer --> loss["hierarchical_loss"]
  loss -->|"Choice の損失"| losses["training/losses"]
  trainer --> data["data（粗密の対応表と Dataset）"]
  trainer --> models["models"]
```

`training/sft` の学習ループは使わず、自分の学習ループを持ちます。

## 担当する範囲

- 粗密の SFT の学習ループ、損失、設定

## 担当しない範囲

- 粗密の対応表とデータの組み立て (`data/hierarchical.py`、`data/hierarchical_dataset.py`)
- 通常の SFT (`training/sft/`)
