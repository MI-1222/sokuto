# eval/ood

範囲外 (OOD) の入力の評価です。業務と関係の近いものから遠いものまで、OOD の検出の力を測ります。
結果の読み方は [docs/benchmarks/ood-evaluation.md](../../../docs/benchmarks/ood-evaluation.md) にあります。

## ファイル

| ファイル          | 内容                                                                                            |
| :---------------- | :---------------------------------------------------------------------------------------------- |
| `ood_near.py`     | コマンド。Banking77-ja の未知の意図と、正解の欠落 (Near-OOD)                                    |
| `ood_mid.py`      | コマンド。MASSIVE ja-JP の未知の意図と、分野の違う発話 (Mid-OOD)                                |
| `ood_far.py`      | コマンド。業務と無関係な日本語の文と、記号だけの候補 (Far-OOD)                                  |
| `virtual_none.py` | コマンド。Choice の質問に仮想の「該当なし」の候補を足し、クライアント側で該当なしの確率を求める |
| `ood_sets/`       | CLINC150 の範囲外の発話の日本語訳 (帰属表示は `NOTICE.md`)                                      |

## 関係図

矢印は import の向きです (主なものだけ)。点線は、モジュールの名前で `main` を呼ぶ関係です。

各要素は、このディレクトリのファイルを青の太い枠、ほかの場所を灰色の点線の枠で表します。

```mermaid
flowchart LR
  far["ood_far"] --> mid["ood_mid"]
  far --> near["ood_near"]
  mid --> near
  mid --> choice
  far --> choice
  mid --> harness
  far --> harness
  near --> choice["eval/choice/choice_items（発話と質問の組み立て）"]
  near --> harness["eval/harness"]
  virtual["virtual_none"] --> harness
  virtual --> calibration["calibration/config.py（バケット）"]
  suite["eval/suite"] -.->|"main を呼ぶ"| near
  suite -.-> mid
  suite -.-> far
  classDef own fill:#dbe7f7,stroke:#3f6aa8,stroke-width:2px,color:#1b2430
  classDef ext fill:#f4f4f2,stroke:#9a9a96,stroke-width:1px,stroke-dasharray:4 3,color:#4a4a48
  class far,mid,near,virtual own
  class choice,harness,calibration,suite ext
```

## 担当する範囲

- 範囲外の入力に対する、ゲーティングと確率の振る舞いの測定

## 担当しない範囲

- Rust のランタイムのゲーティングの判定そのもの (`crates/`)
