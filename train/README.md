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

| パス                       | 内容                                                                                                |
| :------------------------- | :-------------------------------------------------------------------------------------------------- |
| `main.py`                  | SFT の入口 (`training.run_sft` と同じ)                                                              |
| `contract.py`              | Rust のランタイムへ渡す成果物の契約 (ONNX のテンソル名と形状、`calibration.json` の形式)            |
| `common/`                  | 複数の工程が使う、工程に依存しない処理 (Git の情報、計算装置の名前、乱数のシード、合否の文言、終了コード) |
| `data/`                    | データセットの変換 (`converters/`)、合成データの生成 (`synthetic/`)、ベンチマークのデータ           |
| `models/`                  | バックボーンの読み込みと、決定ヘッド (FiLM、SAB、スカラー MLP)                                      |
| `training/`                | SFT、RLCD、粗密マルチタスク SFT の学習ループと損失                                                  |
| `calibration/`             | 温度の最適化と、ECE などの較正の評価                                                                |
| `export/`                  | ONNX の書き出し、INT8 量子化、パリティ検証、バンドルの生成、Hugging Face Hub への公開               |
| `eval/`                    | 配布モデルの評価 (Choice、Score、Noul、OOD の診断用評価など)。多くは HTTP で `sokuto-server` を呼ぶ |
| `pipeline/self_evolution/` | CoT の自己進化蒸留のパイプライン (匿名化、品質の判定、リプレイバッファ)                             |
| `notebooks/`               | marimo のノートブック (SFT、スコアリング規則、RLCD、温度スケーリング)                               |
| `runs/`                    | 学習と評価の出力先 (git の管理外)                                                                   |

## 主なコマンド

モジュールは `uv run python -m <モジュール>` で実行します。引数は `--help` で確かめられます。

| 工程            | モジュール                                                   | 詳細                                                                                               |
| :-------------- | :----------------------------------------------------------- | :------------------------------------------------------------------------------------------------- |
| 合成データ      | `data.synthetic.run_synthetic`                               | [datasets.md](../docs/training/datasets.md)                                                        |
| SFT             | `training.run_sft` (`uv run python main.py` でも同じ)        | [sft.md](../docs/training/sft.md)                                                                  |
| RLCD            | `training.run_rlcd`                                          | [rlcd.md](../docs/training/rlcd.md)                                                                |
| 粗密 SFT        | `training.run_hierarchical_sft`                              | モジュールの docstring                                                                             |
| 温度の較正      | `notebooks/04_temperature_scaling.py` (`uv run marimo edit`) | [calibration.md](../docs/training/calibration.md)。`calibration.json` はこのノートブックが出力する |
| 較正の評価      | `calibration.eval_exit_criteria`、`calibration.run_eval`     | [calibration.md](../docs/training/calibration.md)                                                  |
| ONNX の書き出し | `export.run_export`                                          | [quantization.md](../docs/training/quantization.md)                                                |
| INT8 量子化     | `export.quantize`                                            | [quantization.md](../docs/training/quantization.md)                                                |
| 診断用評価      | `eval.suite.diagnostic_suite`                                | [eval/README.md](eval/README.md)                                                                   |

## 終了コード

コマンドは、次の終了コードで終わります (`common/exit_codes.py`)。

| 終了コード | 意味 |
| :-- | :-- |
| 0 | 成功。合否を判定するコマンドでは合格 |
| 1 | 合否の判定が不合格、または実行中の失敗 |
| 2 | 引数や前提の誤り (保存先が既に有る、必要な引数が足りないなど) |

`main` が実行の前に確かめる前提 (保存先、引数の組、設定のファイル) と、`UsageError` で知らせる引数の値の誤りは 2 です。それ以外の、処理の途中で送出された例外 (入力のファイルが読めない場合を含む) は、Python の既定どおり 1 になります。
診断用評価 (`eval/` の `choice`、`score` など) が表示する「合格」「不合格」は参考の判定で、終了コードには反映しません。一括実行 (`eval.suite.diagnostic_suite`) で、1 つの判定の不合格を評価の失敗と区別するためです。

## 注意

- `export.run_export` は、`--output-dir` を省略すると、リポジトリの `models/default/` に書き出します。既存の成果物を上書きしないよう、出力先を必ず指定してください
- `export.upload_hf` は、成果物を Hugging Face Hub に公開します。公開する意図があるときだけ実行してください
- 学習は長時間かかり、GPU などの計算資源を占有します。必要な VRAM の目安は測っていません
