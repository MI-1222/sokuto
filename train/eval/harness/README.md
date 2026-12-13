# eval/harness

配布モデルを通す評価の基盤です。`eval/system` と `eval/counterfactual` を除くサブパッケージは、ここの型と関数を使います。どのモジュールを使うかはサブパッケージで違うため、関係図を参照してください。`eval/external` は、HTTP の送信を自前で行い、型 (`QueryFn`、`EvalItem`)、項目の読み込み、エンドポイントのパス、検定を使います。`eval/system` は、SDK (`sokuto.schema`) と、モデル (`models/dual_seq.py`) を直接使います。

## ファイル

| ファイル                   | 内容                                                                                                                       |
| :------------------------- | :------------------------------------------------------------------------------------------------------------------------- |
| `query.py`                 | 推論を呼ぶ関数の型 (`QueryFn`) と、`POST /v1/systemone` を送る HTTP の実装 (`http_query_fn`)                               |
| `collect_model_outputs.py` | 評価の項目 (`EvalItem`) を送り、応答を記録にする (`collect_outputs`)。コマンドとしても使える                               |
| `diagnostic_common.py`     | 診断用評価の共通の処理。進捗を表示しながらの収集、項目と記録と集計の保存、OOD の項目の組み立て                             |
| `metrics.py`               | 型ごとの指標 (正解率、ECE、Brier、RPS、AUC など) と選択的分類の指標。Noul を真と判定する確率の下限 (`NOUL_TRUE_THRESHOLD`) |
| `significance.py`          | ブートストラップの信頼区間と McNemar の検定                                                                                |
| `server.py`                | 評価用のサーバー (`sokuto serve`) の起動と停止 (`managed_server`)、起動のコマンド、基準時刻と旧構成の互換フラグの設定      |

## 関係図

矢印は import の向きです (主なものだけ)。ラベルの付いた矢印は、読み書きや通信を表します。

```mermaid
flowchart LR
  collect["collect_model_outputs"] --> query["query"]
  common["diagnostic_common"] --> collect
  common --> query
  query -->|"HTTP"| server[["sokuto-server（Rust）"]]
  diag["eval/choice、score、noul、ood"] --> common
  diag --> collect
  diag --> query
  diag --> metrics["metrics"]
  robustness["eval/robustness"] --> collect
  robustness --> query
  robustness --> metrics
  suite["eval/suite"] --> metrics
  external["eval/external"] --> collect
  external --> query
  external --> significance["significance"]
  training["training/sft/validation_metrics.py"] --> metrics
  export["export の確認（behavior_gate、fixture_gate）"] --> query
  export --> server_py["server"]
  suite --> server_py
  server_py -->|"起動と停止"| server
```

## 担当する範囲

- サーバーへの問い合わせと、記録の形と保存
- 評価用のサーバーの起動と停止
- 型ごとの指標と、不確かさの計算

## 担当しない範囲

- 評価セットの中身と、評価ごとの集計 (各サブパッケージ)
