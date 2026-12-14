# eval/external

同じ日本語の Choice の問題を、sokuto と外部の推論の実装に送り、精度、較正、順序への依存、遅延、処理量を比べます。
結果は [docs/benchmarks/comparison.md](../../../docs/benchmarks/comparison.md) にあります。

## ファイル

| ファイル              | 内容                                                                                                                                                      |
| :-------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `compare_external.py` | コマンド。サブコマンドは `build` (問題セットの作成)、`run` (送信と記録)、`summarize` (集計)、`latency` (遅延)、`load` (負荷)、`load-summary` (負荷の集計) |
| `external_sets.py`    | 比較に使う問題セット (E1、E1-ja、E2)                                                                                                                      |
| `external_metrics.py` | 比較の指標の関数                                                                                                                                          |
| `external_load.py`    | 手元で動くサーバーを起動して負荷をかけ、起動時間、メモリ、CPU 時間、遅延を測る                                                                            |

API のトークンは環境変数から読み、記録にも出力にも残しません。記録には評価セットの発話が入るため、公開のリポジトリに置きません。

## 関係図

矢印は import の向きです (主なものだけ)。

各要素は、このディレクトリのファイルを青の太い枠、ほかの場所を灰色の点線の枠で表します。

```mermaid
flowchart LR
  compare["compare_external"] --> sets["external_sets"]
  compare --> metrics["external_metrics"]
  compare --> load["external_load"]
  compare --> harness["eval/harness"]
  load --> metrics
  sets --> choice["eval/choice/choice_items"]
  classDef own fill:#dbe7f7,stroke:#3f6aa8,stroke-width:2px,color:#1b2430
  classDef ext fill:#f4f4f2,stroke:#9a9a96,stroke-width:1px,stroke-dasharray:4 3,color:#4a4a48
  class compare,sets,metrics,load own
  class harness,choice ext
```

## 担当する範囲

- 外部の実装への問い合わせの形の変換と、比較の記録と集計

## 担当しない範囲

- sokuto だけの診断用評価 (ほかのサブパッケージ)
