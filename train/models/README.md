# models

学習と ONNX の書き出しで使う、モデルの定義です。
配布するモデル (`JevDecisionModel`) は、バックボーンの隠れ状態から `[OP]` の位置のベクトルを集め、
型の番号で変調した決定ヘッドで、候補ごとのロジットを 1 回の順伝播で出します。

## ファイル

| ファイル           | 内容                                                                                                                                                                                                            |
| :----------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `backbone.py`      | バックボーンとトークナイザーの読み込み (`prepare_backbone_and_tokenizer`)。`[OP]` の登録と、その埋め込みの初期化。ランタイム用のトークナイザーの保存                                                            |
| `decision_head.py` | 決定ヘッドと統合モデル (`JevDecisionModel`)。`[OP]` の位置の集約 (`OptionGatherLayer`)、候補どうしの注意 (`SetAttentionBlock`)、型の FiLM (`FiLMTypedDecisionHead`)、型の番号の変換 (`build_question_type_ids`) |
| `dual_seq.py`      | State と質問を分けて計算する構成 (`DualSeqDecisionModel`)。State の符号化 (`SokutoStateEncoder`) と、それを参照する質問の評価 (`SokutoQueryEvaluator`)                                                          |
| `default/`         | 既定のトークナイザーのファイル (`tokenizer.json`、`tokenizer_config.json`)。`eval/system/verify_long_context_criteria.py` が、トークナイザーの指定が無いときに、リポジトリ直下の `models/default/` の次に探す   |
| `long_context.py`  | 長い入力のための YaRN の適用 (`apply_yarn_to_modernbert`)。大域注意の層だけ周波数を変え、局所窓の層は変えない                                                                                                   |

## 関係図

矢印は import の向きです。

```mermaid
flowchart LR
  decision_head["decision_head（JevDecisionModel）"] --> contract["contract.py（テンソルの名前、マスク値）"]
  decision_head -->|"QuestionType だけ"| schema["data/schema.py（質問の型）"]
  backbone["backbone"] --> contract
  dual_seq["dual_seq"] --> decision_head
  dual_seq --> contract
  dual_seq -->|"QuestionType だけ"| schema
  training["training"] --> decision_head
  training --> backbone
  training --> long_context["long_context"]
  export["export"] --> decision_head
  export --> backbone
  export --> dual_seq
  calibration["calibration"] --> decision_head
  calibration --> backbone
  eval_system["eval/system（長文の検証）"] --> dual_seq
  notebooks["notebooks"] --> backbone
  notebooks --> decision_head
  testing["testing"] --> dual_seq
  testing --> decision_head
```

`models` から `data` への依存は、質問の型 (`QuestionType`、`data/schema.py`) だけです。`QuestionType` は、`data`、`models`、`training`、`calibration`、`eval`、`export`、`pipeline`、`notebooks` の 40 を超えるファイル (テストを除く) が `data.schema` から読み込むため、`models` や `contract.py` には移さず、今の場所に置いています。

## 担当する範囲

- モデルの構造 (層、順伝播、型の番号の扱い)
- バックボーンとトークナイザーの準備と、`[OP]` のトークンの登録

## 担当しない範囲

- 損失、最適化、学習ループ (`training/`)
- ONNX の書き出しと、ランタイムと同じ入力の形への変換 (`export/`)
- テンソルの名前と形の契約 (`contract.py`)
