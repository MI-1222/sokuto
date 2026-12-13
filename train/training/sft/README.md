# training/sft

SFT の設定、データ、学習ループ、学習中の指標と診断です。
手順は [docs/training/sft.md](../../../docs/training/sft.md) にあります。

## コマンド

| コマンド               | 内容                        |
| :--------------------- | :-------------------------- |
| `training.sft.run_sft` | SFT。`train/main.py` も同じ |

## ファイル

**設定と学習ループ**

| ファイル      | 内容                                                                                                    |
| :------------ | :------------------------------------------------------------------------------------------------------ |
| `config.py`   | SFT の設定 (`SFTConfig`)。YAML と JSON での保存と読み込み。未知の項目は読み飛ばす                       |
| `sft_data.py` | SFT の訓練と検証のサンプル、`Dataset`、バッチの組み立て。`training.rlcd.run_rlcd` も使う                |
| `trainer.py`  | SFT の学習ループ (`SFTTrainer`)。検証、チェックポイントの保存、早期終了                                 |
| `run_sft.py`  | SFT のコマンド                                                                                          |
| `optim.py`    | オプティマイザに渡すパラメータのグループ分け (バックボーン、埋め込み、ヘッドの学習率と、重み減衰の有無) |
| `summary.py`  | 実行の終わりに書く要約 (`final_summary.md`)                                                             |

**指標と診断**

| ファイル                | 内容                                                                                    |
| :---------------------- | :-------------------------------------------------------------------------------------- |
| `metrics.py`            | バッチごとの正解率などの集計 (`MetricsTracker`)。`training.rlcd.rlcd_trainer` も使う    |
| `validation_metrics.py` | 検証の終わりにまとめて計算する較正と順序の指標。定義は `eval/harness/metrics.py` と同じ |
| `metric_selection.py`   | 最良のチェックポイントと早期終了に使う指標の選択と比較                                  |
| `diagnostics.py`        | 型ごとの損失と勾配ノルム、Score の確信を持った誤り                                      |
| `position_bias.py`      | Choice の候補の並べ替えに対する確率の変化                                               |

## 関係図

矢印は import の向きです (主なものだけ)。

```mermaid
flowchart LR
  run_sft["run_sft"] --> trainer["trainer"]
  run_sft --> config["config"]
  trainer --> sft_data["sft_data"]
  sft_data --> config
  trainer --> optim["optim"]
  trainer --> summary["summary"]
  trainer --> validation["validation_metrics、metrics、metric_selection、position_bias"]
  trainer --> diagnostics["diagnostics"]
  config --> diagnostics
  trainer --> losses["training/losses"]
  diagnostics --> losses
  validation -.->|"validation_metrics の型の名前"| losses
  validation -.->|"validation_metrics だけ"| harness["eval/harness/metrics"]
  sft_data --> data["data（変換器、Dataset、サンプラー）"]
  trainer --> models["models"]
```

`config` は、診断の既定値 (確信を持った誤りの閾値、勾配ノルムの間隔) を `diagnostics` から読みます。そのため、`SFTConfig` を読み込むと、`diagnostics` を経て損失 (`training/losses`) も読み込まれます。

## 担当する範囲

- SFT の学習ループ、検証、チェックポイントの保存、早期終了
- SFT の設定と、その保存と読み込み
- 学習中の検証の指標と診断

## 担当しない範囲

- 損失の定義 (`training/losses/`)
- RLCD と粗密の SFT (`training/rlcd/`、`training/hierarchical/`)
- 学習の後の温度の較正 (`calibration/`)
