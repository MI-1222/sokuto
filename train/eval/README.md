# eval

配布モデル (INT8 の ONNX を Rust の `sokuto-server` から呼ぶ経路) と、システム全体の評価をまとめたパッケージです。
多くの評価は、起動中のサーバーへ HTTP で問い合わせ、記録 (`records.jsonl`) と集計 (`summary.json`) を保存します。

コマンドは `train/` から、モジュールの名前で起動します。

```bash
cd train
uv run python -m eval.choice.choice_diagnostic --base-url http://127.0.0.1:18080 --output-dir runs/eval/choice
```

## サブパッケージ

| ディレクトリ                                  | 内容                                                                                           | コマンド                                                 |
| :-------------------------------------------- | :--------------------------------------------------------------------------------------------- | :------------------------------------------------------- |
| [`harness/`](harness/README.md)               | 推論の呼び出し (`QueryFn`)、記録の収集と保存、型ごとの指標、有意差の検定。ほかの評価が使う基盤 | `collect_model_outputs`                                  |
| [`choice/`](choice/README.md)                 | Choice の診断用評価。説明文の有無、識別子の形式、候補の順序の入れ替えでの判定の変化            | `choice_diagnostic`                                      |
| [`score/`](score/README.md)                   | Score の診断用評価。JSTS の文の類似度と、業務の段階の評価セット (`score_sets/`)                | `score_diagnostic`、`score_business`                     |
| [`noul/`](noul/README.md)                     | Noul の診断用評価。質問と State の対照、部分入力のプローブ、チェックリスト (`noul_sets/`)      | `noul_diagnostic`、`noul_checklist`                      |
| [`ood/`](ood/README.md)                       | 範囲外の入力の評価。近い、中間、遠い OOD (`ood_sets/`) と、仮想の「該当なし」の候補            | `ood_near`、`ood_mid`、`ood_far`、`virtual_none`         |
| [`robustness/`](robustness/README.md)         | 判定誘導の文の注入 (`adversarial_sets/`) と、バッチの組み方による判定のずれ                    | `bench_adversarial`、`batch_drift`                       |
| [`external/`](external/README.md)             | 同じ問題を sokuto と外部の実装に送り、精度、較正、遅延、処理量を比べる                         | `compare_external`                                       |
| [`suite/`](suite/README.md)                   | 診断用評価の一式を順に実行し、派生の指標とモデル間のずれをまとめる                             | `diagnostic_suite`                                       |
| [`counterfactual/`](counterfactual/README.md) | 反事実の対照セット (`contrast_sets/`) で、DAG の判定が前提の変化に従うかを測る                 | なし (`suite` と `system` から使う)                      |
| [`system/`](system/README.md)                 | DAG、ガードレール、スキーマの変換、カスケード、自己進化、長文の処理の Exit Criteria            | `verify_system_criteria`、`verify_long_context_criteria` |

各サブパッケージの `README.md` に、ファイルの説明と関係図を書いています。テストは、対象のモジュールと同じディレクトリに置きます。名前は原則 `test_<モジュール名>.py` で、複数のモジュールにまたがるテスト (`system/test_evaluation_suite.py` など) は内容の名前にしています。

## 関係図

矢印は import の向きです。`suite` は、各評価をモジュールの名前で呼び出して実行します (点線)。

各要素は、下のディレクトリを緑、ほかの場所を灰色の点線の枠で表します。

```mermaid
flowchart LR
  harness["harness（呼び出し、記録、指標）"]
  choice["choice"]
  score["score"]
  noul["noul"]
  ood["ood"]
  robustness["robustness"]
  external["external"]
  suite["suite（一括実行）"]
  counterfactual["counterfactual（対照セット）"]
  system["system（Exit Criteria）"]
  server[["sokuto-server（Rust）"]]
  sdk[["sokuto-sdk（sdk/python）"]]

  choice --> harness
  score --> harness
  noul --> harness
  ood --> harness
  ood --> choice
  robustness --> harness
  external --> harness
  external --> choice
  external -->|"HTTP"| server
  suite --> harness
  suite --> choice
  suite --> counterfactual
  system --> counterfactual
  suite --> score
  suite -.-> noul
  suite -.-> ood
  harness -->|"HTTP"| server
  system --> sdk
  suite --> sdk
  sdk -->|"HTTP"| server
  classDef sub fill:#e6efe3,stroke:#6a8a5f,stroke-width:1px,color:#1b2430
  classDef ext fill:#f4f4f2,stroke:#9a9a96,stroke-width:1px,stroke-dasharray:4 3,color:#4a4a48
  class harness,choice,score,noul,ood,robustness,external,suite,counterfactual,system sub
  class server,sdk ext
```

`eval` の外では、`data` (評価セットの元のデータと識別子の規則)、`calibration` (バケットの式と、多クラスの評価の較正の指標)、`contract.py` (候補数の上限と `[OP]` の記号)、`models` (長文の検証のモデル)、`pipeline/self_evolution` (自己進化の基準) と、`common` (Git の状態、合否の文言、終了コード) を使います。
`export` の出力前の確認 (`behavior_gate`、`fixture_gate`、`parity_gate`) は、`harness`、`suite` と、`robustness` のバッチのずれの判定を使います。
学習中の検証の指標 (`training/sft/validation_metrics.py`) は、`harness/metrics.py` と同じ定義を使うため、そこから import します。

## 担当する範囲

- 配布する形のモデルを、サーバーを通して測ること (前処理、ガードレール、パディングを含む)
- 評価セットの作成と同梱 (`*_sets/`)、記録の保存、指標の計算
- 外部の実装との比較と、その記録

## 担当しない範囲

- 学習中の検証の指標 (`training/sft/validation_metrics.py`)
- 温度の最適化と `calibration.json` の書き出し (`calibration/`)
- ONNX の書き出し、量子化、PyTorch と ONNX の数値の一致の確認 (`export/`)
- 学習データの作成と、評価セットとの重なりの検査 (`data/`)
