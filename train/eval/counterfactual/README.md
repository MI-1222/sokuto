# eval/counterfactual

反事実の対照セットの評価です。前提を 1 つだけ少し変えると判定が変わる組 (対照セット) で、判定が前提の変化に従うかを測ります。小さな判断を重ねる DAG の判定と、規約の全文を 1 つの質問にした単一パスの判定を比べます。
コマンドは持たず、診断用評価の一式 (`eval/suite`) と、システム全体の Exit Criteria の判定 (`eval/system/verify_system_criteria.py`) から使います。

## ファイル

| ファイル                  | 内容                                                                                                                                |
| :------------------------ | :---------------------------------------------------------------------------------------------------------------------------------- |
| `bench_counterfactual.py` | 対照セットの DAG と単一パスでの実行 (`SokutoDagExecutor`) と、誤適用率とその片側 95% の上限、遅延の判定 (`CounterfactualEvaluator`) |
| `prompt_recipe.py`        | 対照セットのデータの定義と読み込み (`ContrastSetSuite`)、作るためのプロンプトの雛形。同梱の置き場 (`CONTRAST_SETS_DIR`)             |
| `contrast_sets/`          | 同梱の対照セット (3 つの分野、各 50 組)。Rust のテストも読む                                                                        |

## 関係図

矢印は import の向きです。ラベルの付いた矢印は、ファイルを読む関係です。

```mermaid
flowchart LR
  bench["bench_counterfactual"] --> recipe["prompt_recipe"]
  recipe -->|"読む"| sets["contrast_sets/"]
  suite["eval/suite"] --> bench
  suite --> recipe
  exit["eval/system/verify_system_criteria"] --> bench
  rust["crates/sokuto-runtime/tests/counterfactual_dag.rs"] -.->|"読む"| sets
```

推論は、使う側が渡すクライアント (`eval/suite` では SDK の `SokutoClient`) を通して送ります。

## 担当する範囲

- 対照セットの定義、同梱、読み込み
- DAG と単一パスの誤適用率と、遅延の判定

## 担当しない範囲

- サーバーの起動 (`eval/harness/server.py`) と、一式の中での実行の順序 (`eval/suite`)
- ほかの Exit Criteria の判定 (`eval/system`)
