# training

SFT、RLCD、粗密の階層の SFT の学習ループ、損失、指標、設定です。
手順は [docs/training/](../../docs/training/index.md) にあります。

## コマンド

| コマンド                        | 内容                              |
| :------------------------------ | :-------------------------------- |
| `training.run_sft`              | SFT。`train/main.py` も同じ       |
| `training.run_rlcd`             | SFT のチェックポイントからの RLCD |
| `training.run_hierarchical_sft` | 粗い候補と細かい候補の 2 段の SFT |

## ファイル

**設定**

| ファイル                 | 内容                                                                              |
| :----------------------- | :-------------------------------------------------------------------------------- |
| `config.py`              | SFT の設定 (`SFTConfig`)。YAML と JSON での保存と読み込み。未知の項目は読み飛ばす |
| `rlcd_config.py`         | RLCD の設定 (`RLCDConfig`)                                                        |
| `hierarchical_config.py` | 粗密の SFT の設定                                                                 |
| `scoring_config.py`      | 厳密適格スコアリング規則の設定                                                    |

**学習ループ**

| ファイル                  | 内容                                                                                                    |
| :------------------------ | :------------------------------------------------------------------------------------------------------ |
| `sft_data.py`             | SFT の訓練と検証のサンプル、`Dataset`、バッチの組み立て。`run_rlcd` も使う                              |
| `trainer.py`              | SFT の学習ループ (`SFTTrainer`)。検証、チェックポイントの保存、早期終了                                 |
| `rlcd_trainer.py`         | RLCD の学習ループ                                                                                       |
| `hierarchical_trainer.py` | 粗密の SFT の学習ループと、2 段の推論の再現                                                             |
| `optim.py`                | オプティマイザに渡すパラメータのグループ分け (バックボーン、埋め込み、ヘッドの学習率と、重み減衰の有無) |
| `summary.py`              | 実行の終わりに書く要約 (`final_summary.md`)                                                             |

**損失**

| ファイル               | 内容                                              |
| :--------------------- | :------------------------------------------------ |
| `loss.py`              | 型が混ざったバッチの複合損失 (`JevMultiTaskLoss`) |
| `type_keys.py`         | 損失と指標で質問の型を表す名前                    |
| `choice_losses.py`     | Choice の損失 (ラベル平滑化と Focal Loss)         |
| `score_losses.py`      | Score の順序尺度の損失 (EMD、RPS)                 |
| `noul_losses.py`       | Noul の 2 値の損失 (BCE、ASL)                     |
| `auxiliary_losses.py`  | 補助の損失と罰則 (説明文の有無の偏り、InfoNCE)    |
| `rlcd_loss.py`         | RLCD の損失とサンプリング                         |
| `hierarchical_loss.py` | 粗密の損失と、階層の整合性の正則化                |

**指標と診断**

| ファイル                | 内容                                                                                    |
| :---------------------- | :-------------------------------------------------------------------------------------- |
| `metrics.py`            | バッチごとの正解率などの集計 (`MetricsTracker`)                                         |
| `validation_metrics.py` | 検証の終わりにまとめて計算する較正と順序の指標。定義は `eval/harness/metrics.py` と同じ |
| `metric_selection.py`   | 最良のチェックポイントと早期終了に使う指標の選択と比較                                  |
| `diagnostics.py`        | 型ごとの損失と勾配ノルム、Score の確信を持った誤り                                      |
| `position_bias.py`      | Choice の候補の並べ替えに対する確率の変化                                               |
| `scoring.py`            | 厳密適格スコアリング規則のスコアと、RLCD の報酬                                         |

テストは、対象と同じディレクトリに、原則として `test_<モジュール名>.py` で置きます。

## 関係図

矢印は import の向きです (主なものだけ)。

```mermaid
flowchart LR
  run_sft["run_sft"] --> trainer["trainer"]
  run_rlcd["run_rlcd"] --> rlcd_trainer["rlcd_trainer"]
  run_rlcd --> sft_data["sft_data"]
  run_hier["run_hierarchical_sft"] --> hier_trainer["hierarchical_trainer"]
  trainer --> sft_data
  trainer --> loss["loss"]
  trainer --> optim["optim"]
  trainer --> validation["validation_metrics、metrics、diagnostics、position_bias"]
  trainer --> summary["summary"]
  rlcd_trainer --> rlcd_loss["rlcd_loss"]
  rlcd_loss --> scoring["scoring"]
  hier_trainer --> hier_loss["hierarchical_loss"]
  loss --> parts["choice_losses、score_losses、noul_losses、auxiliary_losses"]
  sft_data --> data["data（変換器、Dataset、サンプラー）"]
  trainer --> data
  hier_trainer --> data
  trainer --> models["models"]
  validation -.->|"validation_metrics だけ"| harness["eval/harness/metrics"]
```

## 担当する範囲

- 学習ループ、損失、学習中の検証の指標、チェックポイントの保存
- 学習の設定と、その保存と読み込み

## 担当しない範囲

- データセットの変換とサンプルの整形 (`data/`)
- モデルの構造 (`models/`)
- 学習の後の温度の較正 (`calibration/`)
- 配布モデルの評価 (`eval/`) と ONNX の書き出し (`export/`)
