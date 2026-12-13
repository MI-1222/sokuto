# common

学習、較正、評価、ONNX の書き出しで共有する、特定の工程に依存しない処理です。
ここに置くモジュールは、`train/` のほかのパッケージを import しません。

## ファイル

| ファイル        | 内容                                                                                                                                                                        |
| :-------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `exit_codes.py` | コマンドの終了コードの決まり (0 は成功、1 は不合格か失敗、2 は引数や前提の誤り)。理由を示して止める `exit_usage_error` と `exit_failure`、引数の値の誤りを表す `UsageError` |
| `git_state.py`  | 実行の記録に残す、Git のコミットと作業ツリーの状態                                                                                                                          |
| `device.py`     | 実行の記録に残す、計算装置の名前                                                                                                                                            |
| `seed.py`       | Python、NumPy、PyTorch の乱数のシードの設定                                                                                                                                 |
| `file_hash.py`  | ファイルの SHA-256 (モデルの同一性の記録に使う)                                                                                                                             |
| `verdict.py`    | 日本語のレポートで合否を表示する文言 (「合格」「不合格」)                                                                                                                   |

テストは、対象と同じディレクトリに `test_<モジュール名>.py` で置きます。

## 関係図

矢印は import の向きです。`common` から外への矢印はありません。

各要素は、このディレクトリを青の太い枠、ほかの場所を灰色の点線の枠で表します。

```mermaid
flowchart LR
  training["training"] --> common["common"]
  calibration["calibration"] --> common
  eval["eval"] --> common
  export["export"] --> common
  data["data（合成データとベンチマークのコマンド）"] --> common
  classDef own fill:#dbe7f7,stroke:#3f6aa8,stroke-width:2px,color:#1b2430
  classDef ext fill:#f4f4f2,stroke:#9a9a96,stroke-width:1px,stroke-dasharray:4 3,color:#4a4a48
  class common own
  class training,calibration,eval,export,data ext
```

## 担当する範囲

- 複数の工程で同じ形が要る、小さな処理と決まり
- 実行の記録 (メタデータ) に入れる値の取得

## 担当しない範囲

- 工程に固有の処理 (データの変換、損失、指標など)。それぞれのパッケージに置きます
- テストだけで使う補助 (`testing/`)
- Rust のランタイムとの契約 (`contract.py`)
