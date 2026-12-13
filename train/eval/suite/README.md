# eval/suite

診断用評価の一式を、1 つのコマンドで順に実行します。
choice、score、noul、ood (near、mid、far) の評価と、反事実の対照セットの評価を含みます。ood の `virtual_none`、判定誘導 (robustness)、外部の実装との比較 (external) は含みません。

```bash
cd train
uv run python -m eval.suite.diagnostic_suite run --base-url http://127.0.0.1:18080 --output-dir runs/eval/suite
uv run python -m eval.suite.diagnostic_suite compare runs/eval/<A> runs/eval/<B>
```

## ファイル

| ファイル              | 内容                                                                                                                                                                |
| :-------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `diagnostic_suite.py` | コマンド。サブコマンドは `run` (一式の実行。`--model-dir` でサーバーを起動する)、`derive` (派生の指標の作り直し)、`compare` (2 つの一式のずれ)、`list` (評価の名前) |
| `suite_metrics.py`    | 一式の記録から、派生の指標と、モデル間のずれを求める                                                                                                                |

サーバーの起動と停止は `eval/harness/server.py` の関数を使います。各評価は、モジュールの名前で `main` を同じプロセスで呼びます。0 以外の終了コードは、その評価の失敗として記録します。反事実の対照セットだけは `main` を通さず、`run_counterfactual` が評価のクラスを直接呼びます。

## 関係図

矢印は import の向きです (主なものだけ)。点線は、モジュールの名前で `main` を呼ぶ関係です。

```mermaid
flowchart LR
  suite["diagnostic_suite"] --> metrics["suite_metrics"]
  suite --> choice["eval/choice/choice_items（条件と受け皿の引数）"]
  suite --> counterfactual["eval/counterfactual（対照セット）"]
  suite -.->|"main を呼ぶ"| others["eval/choice/choice_diagnostic、eval/score、eval/noul、eval/ood"]
  metrics --> score["eval/score"]
  metrics --> harness["eval/harness"]
  suite --> harness
  parity_gate["export/parity_gate.py"] --> suite
```

## 担当する範囲

- 評価の一式の実行、再開、記録、派生の指標、モデル間の比較

## 担当しない範囲

- 個々の評価の中身 (各サブパッケージ)
