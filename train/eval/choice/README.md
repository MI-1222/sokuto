# eval/choice

Choice の診断用評価です。説明文の有無、識別子の形式、候補の順序の入れ替えで、判定がどう変わるかを測ります。

```bash
cd train
uv run python -m eval.choice.choice_diagnostic --base-url http://127.0.0.1:18080 --output-dir runs/eval/choice
```

## ファイル

| ファイル               | 内容                                                                                                                       |
| :--------------------- | :------------------------------------------------------------------------------------------------------------------------- |
| `choice_diagnostic.py` | コマンド。条件を変えた Choice の質問を送り、条件ごとに集計する。`--permutations` で順序の入れ替えを測る                    |
| `choice_items.py`      | Banking77-ja の発話と意図の説明の読み込み、指示文、条件ごとの質問の組み立て (`build_diagnostic_items`)、受け皿の意図の引数 |
| `choice_keysets.py`    | 識別子の表記の形式 (snake_case、camelCase、日本語の短い名前など) ごとの対応表                                              |

## 関係図

矢印は import の向きです (主なものだけ)。

各要素は、このディレクトリのファイルを青の太い枠、ほかの場所を灰色の点線の枠で表します。

```mermaid
flowchart LR
  diagnostic["choice_diagnostic"] --> items["choice_items"]
  diagnostic --> keysets["choice_keysets"]
  diagnostic --> harness["eval/harness"]
  items --> keysets
  items --> identifier["data/identifier.py"]
  items --> harness
  ood["eval/ood"] --> items
  external["eval/external"] --> items
  suite["eval/suite"] --> items
  suite -.->|"main を呼ぶ"| diagnostic
  classDef own fill:#dbe7f7,stroke:#3f6aa8,stroke-width:2px,color:#1b2430
  classDef ext fill:#f4f4f2,stroke:#9a9a96,stroke-width:1px,stroke-dasharray:4 3,color:#4a4a48
  class diagnostic,items,keysets own
  class harness,identifier,ood,external,suite ext
```

`eval/ood`、`eval/external`、`eval/suite` のモジュール (テストを除く) は、コマンドの `choice_diagnostic` ではなく、部品の `choice_items` だけを import します。点線は、モジュールの名前で `main` を呼ぶ関係です。

## 担当する範囲

- Choice の判定の、説明文、識別子、候補の順序への依存の測定

## 担当しない範囲

- 範囲外の入力の評価 (`eval/ood`)
- 外部の実装との比較 (`eval/external`)
