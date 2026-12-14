# notebooks

学習、評価、較正を、画面で設定を変えながら試す marimo のノートブックです。
`01` と `02` は、学習と評価をボタンを押すまで実行しません。`03` は小さなデモのモデルの学習を、`04` は較正を、開いた時点で実行します。

```bash
cd train
uv run marimo edit notebooks/01_sft_train.py
```

## ファイル

| ファイル                    | 内容                                                               |
| :-------------------------- | :----------------------------------------------------------------- |
| `01_sft_train.py`           | SFT の設定を画面で変えて学習する                                   |
| `02_scoring_rules.py`       | 厳密適格スコアリング規則の重みを変えて、チェックポイントを評価する |
| `03_rlcd_train.py`          | RLCD の設定と、損失と報酬の計算を試す (小さなデモの学習を含む)     |
| `04_temperature_scaling.py` | 事後の温度較正をして、配布する `calibration.json` を書き出す       |

ノートブックは、開いたディレクトリ (`train/`、`train/notebooks/`、リポジトリのルート) から `train/` を探して、モジュールの検索パスに足します。
`03` は、開くと結果を `runs/rlcd/` (開いたときの作業ディレクトリからの相対パス) に書きます。`04` は、既定では、どこで開いても `train/runs/calibration/` に書きます (設定の YAML を読み込んだときは、その `output_dir` に書きます)。

## 関係図

矢印は import の向きです。

各要素は、このディレクトリのファイルを青の太い枠、ほかの場所を灰色の点線の枠で表します。

```mermaid
flowchart LR
  nb01["01_sft_train"] --> training["training（SFTTrainer、設定）"]
  nb01 --> models["models"]
  nb02["02_scoring_rules"] --> training
  nb02 --> data["data"]
  nb02 --> models
  nb03["03_rlcd_train"] --> training
  nb03 --> data
  nb03 --> contract["contract.py（マスク値）"]
  nb04["04_temperature_scaling"] --> calibration["calibration"]
  nb04 --> training
  nb04 --> data
  nb04 --> models
  classDef own fill:#dbe7f7,stroke:#3f6aa8,stroke-width:2px,color:#1b2430
  classDef ext fill:#f4f4f2,stroke:#9a9a96,stroke-width:1px,stroke-dasharray:4 3,color:#4a4a48
  class nb01,nb02,nb03,nb04 own
  class training,models,data,contract,calibration ext
```

## 担当する範囲

- 設定を画面で変えながら試すための入口と、結果の表示

## 担当しない範囲

- 学習と評価の処理そのもの (各パッケージ)。ノートブックはなるべくパッケージの関数を呼ぶ。ただし、`02` の評価のループと書き出し、`03` のデモのモデルとデータ、`04` の合成のロジットの生成は、ノートブックの中にある
- 再現が要る実行 (コマンド (`training.sft.run_sft` など) を使う)
