# sokuto の学習基盤 (`train/`)

sokuto の判断モデルを学習、較正、評価し、Rust の推論ランタイムが読むバンドル (`models/`) を書き出す Python のプロジェクトです。
バックボーンは `sbintuitions/modernbert-ja-310m` (Tier 2) と `sbintuitions/modernbert-ja-130m` (Tier 1) です。

手順の詳細は [docs/training/](../docs/training/index.md) にあります。この README は、ディレクトリとコマンドの入口だけをまとめます。

> [!NOTE]
> Hugging Face Hub で配布している Tier 1 / Tier 2 は、このディレクトリの現行の構成とは別の、旧構成で学習した版です。
> 違いは [docs/training/index.md](../docs/training/index.md) の冒頭にあります。

## 準備

Python 3.13 以上と [uv](https://docs.astral.sh/uv/) を使います。コマンドはすべて `train/` で実行します。モジュールは `train/` を起点に import するため (`from data.schema import ...`)、ほかのディレクトリからは実行できません。

```bash
cd train
uv sync
```

`uv sync` は、推論サーバーを呼ぶ評価が使う SDK (`sdk/python/` の `sokuto-sdk`) も、編集可能な依存として入れます。

バックボーンとデータセットは、Hugging Face Hub から取得します。一部のテストもトークナイザーを取得するため、オフラインの環境では失敗することがあります。

## テストと静的検査

```bash
uv run pytest -q -m "not slow"
uv run ruff check .
uv run ruff format --check .
uv run ty check
```

`slow` の印が付いたテストは、モデルのダウンロードや実データを伴います。モデルや前処理を変えたときに実行します。
テストは、対象のモジュールと同じディレクトリに `test_<モジュール名>.py` として置いています。

## ディレクトリ

各ディレクトリの `README.md` に、ファイルの説明、関係図、担当する範囲としない範囲を書いています。

| パス                                    | 内容                                                                                                                    |
| :-------------------------------------- | :---------------------------------------------------------------------------------------------------------------------- |
| `main.py`                               | SFT の入口 (`training.sft.run_sft` と同じ)                                                                              |
| `contract.py`                           | Rust のランタイムへ渡す成果物の契約 (ONNX のテンソル名と形状、`calibration.json` の形式)。テストは `test_contract.py`   |
| [`common/`](common/README.md)           | 複数の工程が使う、工程に依存しない処理 (Git の情報、計算装置の名前、乱数のシード、合否の文言、終了コード)               |
| [`data/`](data/README.md)               | データセットの変換 (`converters/`)、合成データの生成 (`synthetic/`)、ベンチマークのデータ、トークナイズとバッチの組み方 |
| [`models/`](models/README.md)           | バックボーンの読み込みと、決定ヘッド (FiLM、SAB、スカラー MLP)                                                          |
| [`training/`](training/README.md)       | SFT、RLCD、粗密マルチタスク SFT の学習ループと損失                                                                      |
| [`calibration/`](calibration/README.md) | 温度の最適化と、ECE などの較正の評価                                                                                    |
| [`export/`](export/README.md)           | ONNX の書き出し、INT8 量子化、パリティ検証、バンドルの生成、Hugging Face Hub への公開                                   |
| [`eval/`](eval/README.md)               | 配布モデルの評価 (Choice、Score、Noul、OOD の診断用評価など)。多くは HTTP で `sokuto-server` を呼ぶ                     |
| [`pipeline/`](pipeline/README.md)       | 運用で使うパイプライン (CoT の自己進化蒸留)                                                                             |
| [`notebooks/`](notebooks/README.md)     | marimo のノートブック (SFT、スコアリング規則、RLCD、温度スケーリング)                                                   |
| [`testing/`](testing/README.md)         | テストで共有する補助関数と軽い部品 (共有するフィクスチャは `conftest.py`)                                               |
| `runs/`                                 | 学習と評価の出力先 (git の管理外)                                                                                       |

## 関係図

矢印は import の向きです (主なものだけ)。`common/` (コマンドを持つパッケージが使う) と `contract.py` (多くのパッケージが使う) は省きます。

各要素は、下のディレクトリを緑、ほかの場所を灰色の点線の枠で表します。

```mermaid
flowchart LR
  data["data"]
  models["models"]
  training["training"]
  calibration["calibration"]
  export["export"]
  eval["eval"]
  notebooks["notebooks"]
  pipeline["pipeline"]
  testing["testing（テストの部品）"]
  sdk[["sokuto-sdk（sdk/python）"]]
  server[["sokuto-server（Rust）"]]

  models --> data
  training --> data
  training --> models
  training -->|"検証の指標の定義"| eval
  calibration --> training
  calibration --> models
  calibration --> data
  export --> models
  export --> data
  export --> training
  export --> eval
  eval --> data
  eval --> calibration
  eval --> models
  eval --> sdk
  eval -->|"HTTP"| server
  eval --> pipeline
  notebooks --> training
  notebooks --> calibration
  notebooks --> models
  notebooks --> data
  pipeline --> data
  testing --> models
  classDef sub fill:#e6efe3,stroke:#6a8a5f,stroke-width:1px,color:#1b2430
  classDef ext fill:#f4f4f2,stroke:#9a9a96,stroke-width:1px,stroke-dasharray:4 3,color:#4a4a48
  class data,models,training,calibration,export,eval,notebooks,pipeline,testing sub
  class sdk,server ext
```

## 担当する範囲

- 判断モデルの学習、較正、評価と、Rust のランタイムが読む成果物の書き出し
- 学習データの変換と合成

## 担当しない範囲

- 推論の実行とサーバー (`crates/`)
- 利用者向けの SDK (`sdk/`)。`train/` の評価は、SDK を依存として使う
- 公開の文書 (`docs/`)。手順の詳細はそちらに書く

## 主なコマンド

モジュールは `uv run python -m <モジュール>` で実行します。引数は `--help` で確かめられます。

| 工程            | モジュール                                                   | 詳細                                                                                               |
| :-------------- | :----------------------------------------------------------- | :------------------------------------------------------------------------------------------------- |
| 合成データ      | `data.synthetic.run_synthetic`                               | [datasets.md](../docs/training/datasets.md)                                                        |
| SFT             | `training.sft.run_sft` (`uv run python main.py` でも同じ)    | [sft.md](../docs/training/sft.md)                                                                  |
| RLCD            | `training.rlcd.run_rlcd`                                     | [rlcd.md](../docs/training/rlcd.md)                                                                |
| 粗密 SFT        | `training.hierarchical.run_hierarchical_sft`                 | モジュールの docstring                                                                             |
| 温度の較正      | `notebooks/04_temperature_scaling.py` (`uv run marimo edit`) | [calibration.md](../docs/training/calibration.md)。`calibration.json` はこのノートブックが出力する |
| 較正の評価      | `calibration.verify_model_criteria`、`calibration.run_eval`  | [calibration.md](../docs/training/calibration.md)                                                  |
| ONNX の書き出し | `export.run_export`                                          | [quantization.md](../docs/training/quantization.md)                                                |
| INT8 量子化     | `export.quantize`                                            | [quantization.md](../docs/training/quantization.md)                                                |
| 診断用評価      | `eval.suite.diagnostic_suite`                                | [eval/suite/README.md](eval/suite/README.md)                                                       |

## 終了コード

コマンドは、次の終了コードで終わります (`common/exit_codes.py`)。

| 終了コード | 意味                                                          |
| :--------- | :------------------------------------------------------------ |
| 0          | 成功。合否を判定するコマンドでは合格                          |
| 1          | 合否の判定が不合格、または実行中の失敗                        |
| 2          | 引数や前提の誤り (保存先が既に有る、必要な引数が足りないなど) |

`main` が実行の前に確かめる前提 (保存先、引数の組、設定やモデルや評価セットなど入力のファイルとディレクトリが有ること) と、`UsageError` で知らせる引数の値の誤りは 2 です。それ以外の、処理の途中で送出された例外 (入力のファイルはあるが、壊れていて読めない場合を含む) は、Python の既定どおり 1 になります。
診断用評価 (`eval/` の `choice`、`score` など) が表示する「合格」「不合格」は参考の判定で、終了コードには反映しません。一括実行 (`eval.suite.diagnostic_suite`) で、1 つの判定の不合格を評価の失敗と区別するためです。

## 注意

- `export.run_export` は、`--output-dir` を省略すると、リポジトリの `models/default/` に書き出します。既存の成果物を上書きしないよう、出力先を必ず指定してください
- `export.upload_hf` は、成果物を Hugging Face Hub に公開します。公開する意図があるときだけ実行してください
- 学習は長時間かかり、GPU などの計算資源を占有します。必要な VRAM の目安は測っていません
