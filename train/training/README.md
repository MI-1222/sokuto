# training

SFT、RLCD、粗密の階層の SFT の学習ループ、損失、指標、設定です。
手順は [docs/training/](../../docs/training/index.md) にあります。

## コマンド

| コマンド                                     | 内容                              |
| :------------------------------------------- | :-------------------------------- |
| `training.sft.run_sft`                       | SFT。`train/main.py` も同じ       |
| `training.rlcd.run_rlcd`                     | SFT のチェックポイントからの RLCD |
| `training.hierarchical.run_hierarchical_sft` | 粗い候補と細かい候補の 2 段の SFT |

## サブパッケージ

| ディレクトリ                            | 内容                                                            |
| :-------------------------------------- | :-------------------------------------------------------------- |
| [losses/](losses/README.md)             | 型が混ざったバッチの複合損失と、Choice、Score、Noul、補助の損失 |
| [sft/](sft/README.md)                   | SFT の設定、データ、学習ループ、学習中の指標と診断              |
| [rlcd/](rlcd/README.md)                 | RLCD の設定、損失、学習ループと、厳密適格スコアリング規則       |
| [hierarchical/](hierarchical/README.md) | 粗密の SFT の設定、損失、学習ループ                             |

`test_cli_modules.py` は、各コマンドを読み込んでもログの設定を変えないことと、引数の受け取り、`main.py` の委譲、設定の誤りでの終了コードを確かめるテストです。
`test_layering.py` は、テストを除くソースについて、サブパッケージの依存の向き (下の関係図) を import 文から確かめ、3 つのコマンドを新しいインタプリタで読み込むテストです。
テストは、対象と同じディレクトリに、原則として `test_<モジュール名>.py` で置きます。

## 関係図

矢印は import の向きです (主なものだけ)。

各要素は、下のディレクトリを緑、ほかの場所を灰色の点線の枠で表します。

```mermaid
flowchart LR
  sft["sft"] --> losses["losses"]
  rlcd["rlcd"] -->|"設定、データ、MetricsTracker"| sft
  hierarchical["hierarchical"] -->|"Choice の損失"| losses
  sft --> data["data（変換器、Dataset、サンプラー）"]
  sft --> models["models"]
  hierarchical --> data
  sft -.->|"validation_metrics だけ"| harness["eval/harness/metrics"]
  classDef sub fill:#e6efe3,stroke:#6a8a5f,stroke-width:1px,color:#1b2430
  classDef ext fill:#f4f4f2,stroke:#9a9a96,stroke-width:1px,stroke-dasharray:4 3,color:#4a4a48
  class sft,losses,rlcd,hierarchical sub
  class data,models,harness ext
```

`rlcd` は、SFT の設定 (`SFTConfig`) とデータ (`sft_data`) をそのまま使います。
`hierarchical` は、`sft` の学習ループを使わず、自分の学習ループを持ちます。

## 担当する範囲

- 学習ループ、損失、学習中の検証の指標、チェックポイントの保存
- 学習の設定と、その保存と読み込み

## 担当しない範囲

- データセットの変換とサンプルの整形 (`data/`)
- モデルの構造 (`models/`)
- 学習の後の温度の較正 (`calibration/`)
- 配布モデルの評価 (`eval/`) と ONNX の書き出し (`export/`)
