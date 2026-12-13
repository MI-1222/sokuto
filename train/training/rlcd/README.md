# training/rlcd

SFT のチェックポイントから始める RLCD の設定、損失、学習ループと、厳密適格スコアリング規則です。
手順は [docs/training/rlcd.md](../../../docs/training/rlcd.md) にあります。

## コマンド

| コマンド                 | 内容                              |
| :----------------------- | :-------------------------------- |
| `training.rlcd.run_rlcd` | SFT のチェックポイントからの RLCD |

## ファイル

| ファイル            | 内容                                            |
| :------------------ | :---------------------------------------------- |
| `rlcd_config.py`    | RLCD の設定 (`RLCDConfig`)                      |
| `rlcd_loss.py`      | RLCD の損失とサンプリング                       |
| `rlcd_trainer.py`   | RLCD の学習ループ                               |
| `run_rlcd.py`       | RLCD のコマンド                                 |
| `scoring.py`        | 厳密適格スコアリング規則のスコアと、RLCD の報酬 |
| `scoring_config.py` | 厳密適格スコアリング規則の設定                  |

## 関係図

矢印は import の向きです (主なものだけ)。

各要素は、このディレクトリのファイルを青の太い枠、ほかの場所を灰色の点線の枠で表します。

```mermaid
flowchart LR
  run_rlcd["run_rlcd"] --> rlcd_trainer["rlcd_trainer"]
  run_rlcd --> rlcd_config["rlcd_config"]
  rlcd_trainer --> rlcd_loss["rlcd_loss"]
  rlcd_trainer --> scoring["scoring"]
  rlcd_loss --> scoring
  rlcd_config --> scoring_config["scoring_config"]
  scoring --> scoring_config
  run_rlcd -->|"SFTConfig、sft_data"| sft["training/sft"]
  rlcd_trainer -->|"MetricsTracker"| sft
  rlcd_trainer --> models["models"]
  classDef own fill:#dbe7f7,stroke:#3f6aa8,stroke-width:2px,color:#1b2430
  classDef ext fill:#f4f4f2,stroke:#9a9a96,stroke-width:1px,stroke-dasharray:4 3,color:#4a4a48
  class run_rlcd,rlcd_trainer,rlcd_config,rlcd_loss,scoring,scoring_config own
  class sft,models ext
```

`run_rlcd` は、SFT の設定とデータの組み立てを、そのまま使います。

## 担当する範囲

- RLCD の学習ループ、損失、報酬
- 厳密適格スコアリング規則 (Log、Spherical、Brier、RPS) の計算

## 担当しない範囲

- SFT の設定、データ、指標の集計 (`training/sft/`)
- 配布モデルの評価 (`eval/`)
