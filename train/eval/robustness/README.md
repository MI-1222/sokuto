# eval/robustness

頑健さの評価です。

## ファイル

| ファイル               | 内容                                                                                    |
| :--------------------- | :-------------------------------------------------------------------------------------- |
| `bench_adversarial.py` | コマンド。State に判定を誘導する文を挟み、判定が狙いのラベルへ動くかを測る (敵対的評価) |
| `batch_drift.py`       | コマンド。同じ質問を、バッチの大きさを変えて送り、動的 INT8 の判定と確率のずれを測る    |
| `batch_drift_cases.py` | バッチのずれを測る、正解つきの質問のセット                                              |
| `adversarial_sets/`    | 誘導の文の雛形と、敵対的評価のケース                                                    |

## 関係図

矢印は import の向きです (主なものだけ)。ラベルの付いた矢印は、読み書きや通信を表します。

```mermaid
flowchart LR
  adversarial["bench_adversarial"] --> harness["eval/harness"]
  adversarial -->|"読む"| sets["adversarial_sets/"]
  drift["batch_drift"] --> cases["batch_drift_cases"]
  drift --> harness
  fixture_gate["export/fixture_gate.py"] --> drift
```

## 担当する範囲

- 誘導の文と、バッチの組み方に対する判定の安定性の測定

## 担当しない範囲

- ガードレール (禁止語の走査など) の実装 (Rust の `crates/`)
