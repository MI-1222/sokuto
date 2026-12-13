# eval/choice

Choice の診断用評価です。説明文の有無、識別子の形式、候補の順序の入れ替えで、判定がどう変わるかを測ります。

```bash
cd train
uv run python -m eval.choice.choice_diagnostic --base-url http://127.0.0.1:18080 --output-dir runs/eval/choice
```

## ファイル

| ファイル               | 内容                                                                                                                           |
| :--------------------- | :----------------------------------------------------------------------------------------------------------------------------- |
| `choice_diagnostic.py` | コマンド。Banking77-ja の発話から条件を変えた Choice の質問を作り、条件ごとに集計する。`--permutations` で順序の入れ替えを測る |
| `choice_keysets.py`    | 識別子の表記の形式 (snake_case、camelCase、日本語の短い名前など) ごとの対応表                                                  |

## 関係図

矢印は import の向きです (主なものだけ)。

```mermaid
flowchart LR
  diagnostic["choice_diagnostic"] --> keysets["choice_keysets"]
  diagnostic --> harness["eval/harness"]
  diagnostic --> identifier["data/identifier.py"]
  ood["eval/ood"] --> diagnostic
  external["eval/external"] --> diagnostic
  suite["eval/suite"] --> diagnostic
```

`eval/ood` と `eval/external` は、発話と意図の説明の読み込みと、質問の組み立てを、ここから使います。

## 担当する範囲

- Choice の判定の、説明文、識別子、候補の順序への依存の測定

## 担当しない範囲

- 範囲外の入力の評価 (`eval/ood`)
- 外部の実装との比較 (`eval/external`)
