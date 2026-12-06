# sokuto (_即答_)

**日本語特化・TypeSafe AI「Jev (System One)」のローカル／オンプレミス完全再現・推論基盤**

文章生成を行わず、日本語ネイティブ(ModernBERT-ja)の単一フォワードパスで型付き確率決定をミリ秒単位で返す非自己回帰型判断エンジン

<div style="text-align: center">

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release: v0.4.0-alpha](https://img.shields.io/badge/Release-v0.4.0-alpha-informational.svg)](https://github.com/MI-1222/sokuto/releases)
[![Rust: 2024 Edition](https://img.shields.io/badge/Rust-2024_Edition-orange.svg?logo=rust)](Cargo.toml)
[![Docker: Multi-Arch](https://img.shields.io/badge/Docker-Multi--Arch-2496ED.svg?logo=docker)](docker-compose.yml)
[![Tier 1: 130M-INT8](https://img.shields.io/badge/Tier_1-130M--INT8_13ms-success.svg)](https://huggingface.co/MI-1222/sokuto-ja-130m-int8)
[![Tier 2: 310M-INT8](https://img.shields.io/badge/Tier_2-310M--INT8_23ms-success.svg)](https://huggingface.co/MI-1222/sokuto-ja-310m-int8)

日本語 | [English](README.en.md)

</div>

---

## Jev / System One モデル

多くの LLM は人間の「遅い思考(System 2)」のようにトークンを1つずつ自己回帰的に逐次生成し、長文テキストを出力します。

一方で、自動化やルーティングといったバックエンドの意思決定において必要とされるのは、熟考した解説文ではなく、
**即座に**答えが返ってくること、**型定義された信頼できる確率値**が返ってくることです。

```mermaid
flowchart TD
  subgraph Input ["入力 （Input）"]
    State["非構造化テキスト / JSON State"]
    Questions["型定義された質問群 （Questions）"]
  end

  Engine["sokuto 推論エンジン<br />（単一フォワードパス / 文章生成ゼロ）"]

  subgraph Output ["出力 （Output）"]
    Decision["厳密に型付けされた決定<br />（Choice / Score / Noul）"]
    Distribution["型付き確率分布 ＆ 確信度スコア"]
  end

  State --> Engine
  Questions --> Engine
  Engine -->|"低遅延 （CPU で、短い入力の Choice 1 問、K=3 が約 13〜23ms、p50）"| Decision
  Engine -->|"確率値の出力"| Distribution
```

`sokuto` は、TypeSafe AI 社が提唱する **System One Model(直観的かつ決定論的な高速判断モデル)** を、
完全オフラインの日本語環境(ModernBERT-ja バックボーン)で動作するように設計した推論エンジンです。

- **文章生成ゼロ**: テキスト生成を行わないため、生成するトークン数に応じた遅延の増加やタイムアウトが起きません。遅延は、入力の長さと質問数に応じて増えます。
- **型破綻・パースエラーの撲滅**: 出力は `Choice`(複数候補からの単一選択)、`Score`(5 段階などの段階評価。段階は 0 から数える)、`Noul`(Yes/No の真偽確率)の3大プリミティブに事前制約されます。出力はスキーマで制約されたヘッドから得るため、設計上、スキーマ違反や JSON パース失敗は起きません。診断用評価では、全評価で推論の失敗は 0 件でした。
- **確率値の出力**: 温度スケーリングによる事後較正と、厳密適格スコアに基づく RLCD の学習フェーズを備えています。ただし、現在の配布モデルは確率の較正が不十分です (Choice の Adaptive ECE は約 27〜32%)。詳しくは [精度・較正の評価](docs/benchmarks/accuracy-calibration.md) を参照してください。
- **自由エネルギー OOD 安全弁**: 想定外の未定義入力やドメイン外データをヘルムホルツ自由エネルギーで検知し、判定を拒否またはエスカレーションします。手作りの 26 件の評価での値は、[OOD 検知の評価](docs/benchmarks/ood-evaluation.md) に条件とともに載せています。

---

## なぜ本プロジェクトを作ったのか

### 1. 業務現場における課題：自己回帰 LLM の過剰品質と高遅延・高コスト

現代の業務システム(カスタマーサポートの自動トリアージ、決済・アクセスログの不正検知、規約チェックなど)において、モデルに日常的に大量に求められているのは、
「丁寧な解説文やチャット応答」ではなく、**「ミリ秒単位で確実に型付けされた決定(カテゴリ、スコア、真偽値)と信頼できる確率値」**です。
しかし、一般的な自己回帰型 LLM を業務の意思決定エンジンとして導入する際には、以下の課題が存在していました。

1. **遅延とコストの肥大化**: トークン逐次生成により 1 リクエストあたりの遅延が生成するトークン数に応じて増え、高スループットなバッチ処理やリアルタイムパイプラインでは膨大な GPU 運用コストがかかる。
2. **型破綻とパースエラーの残存**: JSON Mode やプロンプト指示を用いても、稀な構文破綻や Markdown 混入によるシステム停止リスクを原理的にゼロにできない。
3. **確率の統計的不当性(過度の確信)**: 自己回帰 LLM の出力確率は統計的に較正されておらず、誤った判断であっても高い確信度を出力しやすい。
4. **プライバシーと閉域網運用の制約**: 商用クラウド API(ChatGPT, Claude, TypeSafe Jev 等)へのデータ送信は、機密データや個人情報を扱うオンプレミス・エアギャップ環境ではコンプライアンス上採用できない。

### 2. なぜこれらの機能が実装されているのか

本プロジェクトは、TypeSafe AI 社の提唱する「Jev」の設計思想をローカル環境で再現・高度化することを目的に発足しました。

- **日本語特化バックボーン (`modernbert-ja`) の採用**
  - **直面した失敗**: 初期プロトタイプ (v0.2.1) は英語向け ModernBERT を使っていました。日本語の入力では、トークンが過剰に分割され、推論確率が一様分布に縮退しました ([ベンチマーク概要](docs/benchmarks/index.md) を参照)。
  - **技術選択**: 形態素解析器不要で Rust との親和性が高く、日本語に最適化された `sbintuitions/modernbert-ja-130m` / `310m` へ移行し、特殊トークン `[OP]` を埋め込みセントロイドで初期化しました。Banking77-ja の診断用評価 (K=8、説明文あり、770 問) で、Tier 2 の Choice は約 86% です。Tier 1 は約 58% で、Tier 2 との差が大きくなっています。
- **タスク別の損失と確率の較正**
  - **直面した失敗**: v0.2.1 では、事後温度スケーリングで求めた最適温度が、上限($T = 5.0$)に張り付いていました (v0.2.2 のプルリクエスト [#1](https://github.com/MI-1222/sokuto/pull/1) の記録)。原因の切り分けは記録に残っていません。また、順序スコアに通常の多クラス Softmax を流用したことで順序関係が破綻し、真偽判定(Noul)では境界弁別が甘く感度不足に陥りました。
  - **技術選択**: 学習コードの現行の既定では、選択(Choice)に CE、順序(Score)に RPS 損失、真偽(Noul)に BCE を使います。ラベル平滑化と非対称損失(ASL)は任意の設定で、累積順序回帰(CORAL)は旧構成であり、現行のコードにはありません。厳密適格スコアに基づく RLCD の学習フェーズもコードにありますが、**現在の配布モデルは RLCD を通っていません**。
  - **現状**: 配布モデルの確率は、較正が十分ではありません。診断用評価 (Banking77-ja、K=8) の Adaptive ECE は、Tier 1 が約 27% (自信過剰)、Tier 2 が約 32% (自信不足) です。較正後の ECE が低いことを示す測定は、現時点でありません。
- **置換同変アテンション(SAB)と記号摂動学習**
  - **対象とした問題**: 「緊急度1: 軽微」「緊急度5: 全社停止」のような選択肢で、頻出する数字トークン「1」に引っ張られる「記号頻度バイアス」と、選択肢の提示順序(先頭候補が選ばれにくい・偏る)による予測のブレです。
  - **技術選択**: 選択肢の並び順に依存しない置換同変アテンション(SAB: Set Attention Block)を設計し、ランダム記号摂動学習とプレフィックス正規化を取り入れました。
  - **現状**: SAB があるのは Tier 2 だけで、Tier 1 にはありません。Tier 2 でも、候補の順序を入れ替えると確率が変わります (診断用評価で、変動の平均は約 0.73〜4.1%、最大は条件ごとに約 37〜89%、最上位の候補が変わる質問は約 11〜95%)。記号バイアスを抑える効果の定量は、まだ載せていません。
- **ヘルムホルツ自由エネルギー OOD 安全弁**
  - **直面した失敗**: 判別型のモデルは、選択肢に正解が存在しないドメイン外入力(未知の問い合わせや想定外のログ)に対しても、いずれかの選択肢を高い確信度で無理やり選びうるため、「未定義入力への誤確信」が運用上の重大なリスクとなっていました。
  - **技術選択**: ヘルムホルツ自由エネルギー原理に基づく低温安全弁回路を内蔵し(配布の Tier 2 の設定は $T_{\text{energy}}=0.15$。Tier 1 の配布物には閾値の設定が無く、既定値で判定します)、モデル自身が「わからない」と判断して判定を拒否、または上位の自己回帰 LLM(System 2)や人間へエスカレーションする安全弁を標準装備しました。手作りの 26 件 (ID 13、OOD 13) の評価で、OOD の検知率 (再現率) は両 Tier とも **約 92%** (12/13 件) です (Tier 1 は閾値 τ=2.5 の場合で、この閾値は配布物に入っていません)。ただし Tier 2 は ID の約 31% (4/13 件) も棄却し、閾値は同じ 26 件で調整しています。
- **純 Rust ゼロアロケーション推論基盤**
  - **直面した課題**: Python / PyTorch ランタイムでは、GIL(Global Interpreter Lock)や巨大な常駐メモリ(数 GB)がボトルネックとなり、エッジや安価な CPU サーバーで安定したミリ秒遅延を実現できないことが懸念された。
  - **技術選択**: Python ランタイムを完全に排除し、Rust + ONNX Runtime によるゼロアロケーション設計を徹底。
  - **現状**: CPU のみで、短い入力の Choice (K=3) 1 問を、Tier 1 が **約 13ms**、Tier 2 が **約 23ms** (p50、Apple Silicon の Mac、トークナイズ + forward) で処理します。Score (K=5) 1 問は、Tier 1 が約 18ms、Tier 2 が約 34ms です。サーバー経由で実際の入力 (約 160 トークン、K=8) を処理すると、Tier 1 で約 25〜30ms、Tier 2 で約 50〜60ms です。ファイル容量は Tier 1 が 278.4 MiB、Tier 2 が 537.5 MiB です。Tier 2 の常駐メモリは、macOS で約 0.9〜1.6GB を測っています。長い State では約 2.9〜3.3GB で、1GB のメモリ制限では動かない可能性があります。Tier 1 の常駐メモリは、ピークが約 1.5GB で、回によって約 1.1〜1.5GB です (macOS、プール 1、2,352 文字の State まで)。

---

## 他の判定モデルとの比較 (日本語)

System One 形式の判定 API を持つ他の実装と、日本語の同じ問題で比べました。測定は 2026-12-04 に行い、その時点の結果です。対象は、手元で動かした Laya 0.5.12 (`laya-multilingual`、`laya`) と、Workers AI の API で呼んだ Cloudflare の Clef 系です。問題の作り方、信頼区間、検定、仕様の公称値は [他の判定モデルとの比較](docs/benchmarks/comparison.md) にあります。

- 値は sokuto の開発者が測ったもので、各社・各作者による測定ではありません。記載した条件での参考の測定で、各社の推奨や提携を意味しません。製品名は各社の商標です
- Jev と Gemini Decision 1 は実測していません。利用規約の本文から、測定の結果を公表できるかを判断できなかったためです

### 1. 精度・較正・順序

値は、有効数字 2 桁に丸めた概数です。較正と順序は E2 の値です。

| 実装                | 規模と動かし方                             | 正解率 E1-ja (MASSIVE ja、20 択、300 問) | 正解率 E2 (Banking77-ja、8 択、152 問) | smooth ECE (E2) | 順序の入れ替えで予測が変わった割合 (E2) |
| :------------------ | :----------------------------------------- | ---------------------------------------: | -------------------------------------: | --------------: | --------------------------------------: |
| sokuto Tier 2       | 310M、手元の CPU                           |                                      53% |                                    91% |             29% |                                     18% |
| sokuto Tier 1       | 130M、手元の CPU                           |                                      37% |                                    63% |             23% |                                     47% |
| `laya-multilingual` | 322M、手元の CPU                           |                                      39% |                                    55% |            4.4% |                                     74% |
| `laya`              | 421M、手元の CPU                           |                                      18% |                                    49% |             21% |                                     86% |
| Clef                | 27B、API (Workers AI)                      |                                      90% |                                    99% |            2.7% |                                    1.3% |
| Clef-flash          | 9B、API (Workers AI)                       |                                      91% |                                    98% |            2.4% |                                    1.1% |
| Clef-omni           | 30B の MoE (動くのは 3B)、API (Workers AI) |                                      91% |                                    97% |             11% |                                    1.3% |

- Clef-flash は、同じ入力に違う確率を返すことがあるため、全セットを 3 回送った平均です。順序による変化は、揺れだけで予測が変わる分と区別できません
- 候補のキーは、全実装で中立な ID (`o01`、`o02`、...) にそろえました。Laya はラベル名のキーのほうが正解が多く (`laya-multilingual` は、先頭 30 問で E1-ja が 13 問から 18 問、E2 が 13 問から 19 問)、この条件は Laya に不利です。sokuto は、キーの付け方で結果が変わりませんでした
- Laya の公称値 (MASSIVE ja の 20 択 100 問、英語の指示文とラベルで、`laya-multilingual` 0.64、`laya` 0.53) は、同じ作り方の問題 (E1) で再現しました。英語の指示文を使うため、上の表には載せていません

### 2. 遅延

手元で動く 4 つを、同じ機械 (Apple M4 Pro、CPU、4 スレッド) で測りました。1 問の Choice の p50 で、HTTP の往復を含みます。単位は ms です。

| 実装                | 短 (2 択、State 16 文字) | 中 (8 択、State 43 文字) | 長 (8 択、State 2,352 文字)    |
| :------------------ | -----------------------: | -----------------------: | :----------------------------- |
| sokuto Tier 1       |                       17 |                       30 | 230                            |
| sokuto Tier 2       |                       33 |                       60 | 480                            |
| `laya-multilingual` |                       32 |                       68 | 250 (1,024 トークンで切り詰め) |
| `laya`              |                       90 |                      160 | 310 (512 トークンで切り詰め)   |

- 後述の Dual-Tier スペック表の約 13ms / 約 23ms は、トークナイズと forward だけの時間です。この表は、サーバーの前処理と HTTP の往復を含み、スレッド数も 4 に固定しています
- Clef 系は、同じ機械から Workers AI の API に送り、p50 が約 160〜440ms でした。ネットワークの往復と配信側の待ちを含むため、手元の値と並べて速さの優劣を決めません

### 3. 処理量・メモリ・起動

手元で動く sokuto と `laya-multilingual` に、同じ 452 問 (E1-ja と E2) を続けて送りました。各実装の標準の HTTP サーバーを、スレッドとプロセスの数だけ指定して動かしました。CPU の割り当て (同時に使えるスレッドの数) をそろえ、構成ごとに 6 回測った中央値です (Apple M4 Pro、macOS、2026-12-06)。測った順番の偏りが出ないよう、どの構成も順番の平均が同じになるように並べました。値は、有効数字 2 桁に丸めた概数です。

| 実装 (CPU の割り当て)                            | 件/秒 (同時接続 1) | 件/秒 (同時接続 8) | 1 件の CPU 時間 |  メモリのピーク (範囲) |    起動 |
| :----------------------------------------------- | -----------------: | -----------------: | --------------: | ---------------------: | ------: |
| sokuto Tier 1、プール 1 (4)                      |                 23 |                 23 |          110 ms | 1.4 GiB (1.0〜1.4 GiB) | 0.88 秒 |
| sokuto Tier 1、プール 2 (8)                      |                 23 |                 44 |          110 ms | 1.8 GiB (1.6〜1.8 GiB) |  1.2 秒 |
| sokuto Tier 2、プール 1 (4)                      |                 11 |                 12 |          230 ms | 1.5 GiB (1.5〜2.0 GiB) |  1.1 秒 |
| sokuto Tier 2、プール 2 (8)                      |                 11 |                 21 |          230 ms | 2.1 GiB (2.1〜2.8 GiB) |  1.7 秒 |
| `laya-multilingual`、4 スレッド (4)              |                 13 |                 13 |          150 ms |                1.6 GiB |  6.1 秒 |
| `laya-multilingual`、8 スレッド (8)              |                 13 |                 13 |          180 ms |                1.6 GiB |  5.8 秒 |
| `laya-multilingual`、2 プロセス × 4 スレッド (8) |                 13 |                 19 |          150 ms |                3.2 GiB |  6.3 秒 |

- Laya は、Laya の文書が CPU で推奨する設定 (inter-op のスレッドを 1) で起動しました。既定の起動との差は、測定の揺れの範囲でした
- CPU の割り当てが同じなら、Tier 2 は Laya より処理件数が約 12% 少なく、CPU を約 1.6 倍使います。差は主に 20 択の問題で出て、8 択の問題では差が約 3% でした。Tier 1 は、Laya の約 1.75 倍の件数を処理します
- 同時の要求には、sokuto はセッションのプールを、Laya はプロセスを増やして対応します。割り当て 8 では、Tier 2 (プール 2) の処理件数は Laya (2 プロセス) の約 1.1 倍で、メモリのピークは約 2.1 GiB と約 3.2 GiB でした。Laya は 1 つのプロセスのままスレッドを増やしても、処理件数が伸びませんでした
- メモリは、macOS の物理フットプリントです。sokuto の値は回によって 2〜3 通りに分かれるため、範囲を併記しました (Laya はほぼ一定)。RSS は、圧縮されたページを含まず、回ごとに大きく揺れたため使っていません。sokuto の CPU 時間には、ONNX Runtime のスピン待ちが含まれている可能性があります。Linux、x86、コンテナでは測っていません
- 入力は短い発話が中心で、長い入力は 2,352 文字の 1 種類です。sokuto は入力が長いほどメモリが増えます。Laya は 1,024 トークンを超える入力を切り詰めます
- 候補の数で差が変わるため、表の値は、2 つの問題セットの配分 (8 択 152 問、20 択 300 問) に依存します。セットごとの内訳は [他の判定モデルとの比較](docs/benchmarks/comparison.md) の第 4.7 節にあります

### 4. 結果の読み方

- 手元で動く 4 つの中では、日本語の 2 セットとも、Tier 2 の正解率が最も高くなりました (McNemar 検定、Holm の補正後 p < 0.001)
- Clef 系は、公称で 9B〜30B のモデル (sokuto は 130M と 310M) を API で動かしています。正解率は sokuto を大きく上回り、順序による変化も小さくなりました。同じ規模での手法の比較ではありません
- 較正の値が小さくても、正解率が低い場合があります (E2 の `laya-multilingual`)。sokuto Tier 2 はすべてのセットで自信不足 (E2 では平均確信度が約 0.63、正解率が約 0.91)、Tier 1 は自信過剰でした
- E2 の発話と、E1-ja の候補の説明文は、このリポジトリで書いたものです。sokuto に有利に働く可能性があり、その影響は測っていません

### 5. sokuto の特徴

1. **日本語に最適化したバックボーン**
   - `sokuto` は日本語に最適化された `sbintuitions/modernbert-ja` を採用している。Banking77-ja の診断用評価 (K=8、説明文あり) で、Tier 2 の Choice は約 86%、Noul は MARC-ja の感情判定で約 97% である。
   - 候補数が増えると下がり (Tier 2 で K=30 は約 41%)、候補に説明文が無いと下がる (K=8 で約 67%)。
   - 上の比較で、Laya の英語版 `laya` の正解率は、指示文と候補の説明文も日本語にした E1-ja で約 18% だった (英語の指示文とラベルの E1 では約 53%)。
2. **位置バイアス・記号バイアスへの対策 (SAB と記号摂動学習)**
   - 選択肢の並び順で結果が変わる位置バイアスと、「1: 軽微」のような数字の表現に引きずられる記号バイアスへの対策として、置換同変アテンション(SAB)と記号摂動学習を取り入れている。
   - 解消はしていない。Tier 2 でも、順序の入れ替えで確率が変わる (診断用評価で平均約 0.73〜4.1%、最大は条件ごとに約 37〜89%)。上の比較の E2 では、約 18% の問題で予測が変わった。SAB は Tier 1 に無い。記号摂動学習の効果は測っていない。
3. **「わからない」と言える自由エネルギー OOD 安全弁**
   - 判別型のモデルは、選択肢に正解が存在しないドメイン外入力でも、いずれかの選択肢を高い確信度で選びうる。
   - `sokuto` はヘルムホルツ自由エネルギー原理に基づく低温安全弁回路を内蔵し (配布の Tier 2 の設定は $T_{\text{energy}}=0.15$。Tier 1 の配布物には閾値の設定が無く、既定値で判定する)、判定拒否や System 2(LLM)や人間へのエスカレーションを可能にしている。
   - 手作りの 26 件の評価で、OOD 13 件のうち 12 件を検知した (検知率 約 92%)。Tier 2 は ID 13 件のうち 4 件 (約 31%) も棄却した。26 件では推定が不安定で、検知率の 95% 区間は約 67〜99% である。
   - 他の実装の棄権の仕組み (Laya の `min_confidence` など) とは比べていない。
4. **エッジ・CPU でミリ秒駆動する純 Rust ゼロアロケーション基盤**
   - Python の GIL(Global Interpreter Lock)や PyTorch の巨大なランタイムオーバーヘッドを完全に排除。
   - Rust + ONNX Runtime により、GPU を使わず、CPU のみで短い入力の Choice (K=3) 1 問を、Tier 1 は約 13ms、Tier 2 は約 23ms (p50) で処理する。サーバー経由で実際の入力を処理すると、Tier 1 で約 25〜30ms、Tier 2 で約 50〜60ms である。
   - ファイル容量は 278.4 MiB (Tier 1) と 537.5 MiB (Tier 2)。Tier 2 の常駐メモリは macOS で約 0.9〜1.6GB で、長い State では約 2.9〜3.3GB になる。1GB のメモリ制限では動かない可能性がある。

---

## 自己回帰型 LLM との対比

| 評価指標               | 自己回帰型 LLM (GPT-4o, Claude, Llama-3 など) | `sokuto`                                                                             |
| :--------------------- | :-------------------------------------------- | :----------------------------------------------------------------------------------- |
| **推論方式**           | 自己回帰的トークン逐次生成 (Autoregressive)   | **非自己回帰型 単一フォワードパス (Non-autoregressive)**                             |
| **推論レイテンシ**     | 生成するトークン数に応じて増える              | **短い入力の Choice 1 問で約 13〜23ms (Tier 1〜2、p50)。生成長に依存しない**         |
| **生成トークン数**     | 数十 〜 数百トークン (`output_tokens > 0`)    | **0 トークン (`output_tokens = 0`)**                                                 |
| **型・スキーマ保証**   | 確率的 (JSON Mode でも極稀に崩壊)             | **スキーマ制約ヘッドにより、設計上、型の破綻が起きない (全評価で推論の失敗は 0 件)** |
| **確率較正 (ECE)**     | 未較正の場合が多い (過度の確信が起きやすい)   | **較正は不十分 (Adaptive ECE 約 27〜32%、Choice)**                                   |
| **ハードウェア要件**   | 高価なハイエンド GPU (A100 / H100 等)         | **GPU 不要 (CPU で動作。測定は Apple Silicon の Mac のみ)**                          |
| **メモリ**             | モデルの規模に依存する                        | **ファイル容量 278〜538 MiB。常駐メモリは Tier 2 で約 0.9〜1.6GB**                   |
| **オフライン・閉域網** | 外部 API 通信依存 または 巨大環境構築         | **完全自己完結型・エアギャップ配備対応**                                             |

---

## Dual-Tier スペック表

`sokuto` は、用途やリソース制約に応じて選択可能な 2 つの最適化済み Tier を標準提供しています。
バックボーンの重みを INT8 化し、判定ヘッドの MatMul を FP32 に保つハイブリッド動的量子化を採用しています。
代表 10 件のうち、判定がはっきりした入力 (Tier 1 は 9 件、Tier 2 は 10 件) だけを数えると、FP32 と判定が全件一致します。判定が拮抗した入力は数えていません。診断用評価の規模では、判定の一致率は約 93〜100% です。

測定の条件は、[ベンチマーク概要](docs/benchmarks/index.md) と各詳細ドキュメントを参照してください。
遅延は Apple Silicon の Mac で測りました。Linux と x86 での遅延は測っていません。

| 項目                                                               | Tier 1 (130M-INT8)                                                                               | Tier 2 (310M-INT8)                                                     |
| :----------------------------------------------------------------- | :----------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------- |
| **バックボーン**                                                   | `sbintuitions/modernbert-ja-130m`                                                                | `sbintuitions/modernbert-ja-310m`                                      |
| **量子化方式**                                                     | ハイブリッド動的 INT8 (バックボーンのみ INT8)                                                    | ハイブリッド動的 INT8 (バックボーンのみ INT8)                          |
| **判定ヘッドの構成 (配布物)**                                      | 全プリミティブ共通の MLP 1 系統 (SAB なし)                                                       | SAB と Choice のヘッド                                                 |
| **ファイル容量**                                                   | 291,956,556 B (278.4 MiB、FP32 比 44.95% 削減)                                                   | 563,632,511 B (537.5 MiB、FP32 比 55.62% 削減)                         |
| **FP32 との判定一致率**                                            | 代表 10 件のうち、はっきりした 9 件で全件一致。診断用評価では約 93〜100%                         | 代表 10 件で全件一致 (はっきりした入力のみ)。診断用評価では約 93〜100% |
| **CPU 推論遅延 (p50、短い入力・1 問)**                             | **約 13 ms** (Choice、K=3、トークナイズ + forward)                                               | **約 23 ms** (Choice、K=3、トークナイズ + forward)                     |
| **バッチスループットのピーク**                                     | 約 150 dec/s (3 候補の質問を 16 問まとめる。8 問では約 140 dec/s)                                | 約 73 dec/s (同、8 問まとめる)                                         |
| **サーバー経由の 1 問 (K=8)**                                      | 約 25〜30 ms (HTTP と JSON を含む。約 160 トークン)                                              | 約 50〜60 ms (HTTP と JSON を含む。約 160 トークン)                    |
| **常駐メモリ (macOS)**                                             | 物理フットプリントのピークが約 1.4 GiB (回によって 1.0〜1.4 GiB。プール 1、State 2,352 文字まで) | 約 0.9〜1.6 GB (長い State では約 2.9〜3.3 GB)                         |
| **Choice 正解率 (Banking77-ja、K=8、説明文あり)**                  | 約 58%                                                                                           | **約 86%**                                                             |
| **Choice 正解率 (同、説明文なし)**                                 | 約 56%                                                                                           | 約 67%                                                                 |
| **Noul 正解率 (MARC-ja の感情判定、5,000 件、ONNX を直接実行)**    | 約 96% (常に「真」と答えるだけで約 85%)                                                          | 約 97%                                                                 |
| **Score の MAE (JSTS、1,457 件、ONNX を直接実行。小さいほどよい)** | 約 0.45 (常に平均を返すと約 1.26)                                                                | 約 1.17                                                                |
| **Adaptive ECE (Choice、K=8、説明文あり、770 問、サーバー経由)**   | 約 27% (自信過剰)                                                                                | 約 32% (自信不足)                                                      |
| **OOD 検知率 (再現率、手作りの 26 件)**                            | 12/13 件 (約 92%、AUROC 約 98%。閾値 τ=2.5 の場合。配布の設定では 13/13 件)                      | 12/13 件 (約 92%、AUROC 約 80%)                                        |
| **ID の誤棄却率 (同上)**                                           | 2/13 件 (約 15%。閾値 τ=2.5 の場合。配布物に閾値が無く、配布の設定では 12/13 件、約 92%)         | 4/13 件 (約 31%)                                                       |
| **推奨ユースケース**                                               | エッジ・IoT、大量イベントフィルタリング、低遅延ルーター                                          | 複雑な規約判定、法務・金融トリアージ、高精度分類基盤                   |

Noul の値は、感情判定の正解率です。質問を読めているかは測っていません。質問の対照セット (30 組) で、肯定と否定の両方の質問に正しく答えた割合は、Tier 1 が約 20%、Tier 2 が約 13% でした。

---

## 🚀 Quick Start

利用環境に合わせて、
**方法 A: スタンドアロンバイナリ(推奨・最も手軽・Docker/Clone不要)**、
**方法 B: GHCR 事前ビルド済み Docker イメージ(Clone不要)**、
または **方法 C: 本リポジトリを clone して Docker Compose で起動(開発・検証向け)**
のいずれかを選択してください。

---

### 方法 A: スタンドアロンバイナリで起動(推奨・Docker不要・Clone不要)

Docker 環境を使わずに最速で起動する場合に推奨します。[GitHub Releases](https://github.com/MI-1222/sokuto/releases) より、各プラットフォーム向けに ONNX Runtime 共有ライブラリが同梱されたアーカイブを取得・展開して即座に実行できます(本プロジェクトの `git clone` や Docker は不要です)。

- 配布ターゲット:
  - Linux x86_64: `sokuto-*-x86_64-unknown-linux-gnu.tar.gz`
  - Linux aarch64 (ARM64 / AWS Graviton): `sokuto-*-aarch64-unknown-linux-gnu.tar.gz`
  - macOS Apple Silicon (M1/M2/M3/M4): `sokuto-*-aarch64-apple-darwin.tar.gz`

```bash
# 例: macOS Apple Silicon の場合
VERSION="v0.4.0-alpha"
curl -sSL -O "https://github.com/MI-1222/sokuto/releases/download/${VERSION}/sokuto-${VERSION}-aarch64-apple-darwin.tar.gz"
tar -xzf "sokuto-${VERSION}-aarch64-apple-darwin.tar.gz"
cd "sokuto-${VERSION}-aarch64-apple-darwin"

# 1. モデル取得 (Hugging Face Hub)
./download_models.sh tier2

# (macOS でセキュリティ機能 Gatekeeper により未署名バイナリがブロックされる場合)
# xattr -d com.apple.quarantine ./bin/sokuto

# 2. ネイティブバイナリで起動 (ポート 3000)
SOKUTO_ALLOW_CONTRACT_V1=1 ./bin/sokuto serve --model-dir ./models/modernbert-310m-int8 --port 3000
```

> [!NOTE]
> 配布アーカイブには実行バイナリ `bin/sokuto` と ONNX Runtime 共有ライブラリ `lib/`、モデル取得スクリプト `download_models.sh` が同梱されています。
> コンテナビルド用ファイル(`docker/` ディレクトリなど)は含まれていません。
> アーカイブ展開ディレクトリ内では `./bin/sokuto serve` を直接実行してください。
>
> 配布モデルは旧構成(契約 v1)のため、互換フラグの環境変数 `SOKUTO_ALLOW_CONTRACT_V1=1` が必要です。
> 引数 `--allow-contract-v1` は、公開中のリリースのバイナリには無く、指定すると起動に失敗します。環境変数は、どの版のバイナリでも指定できます。
> 詳細は [インストールガイド](docs/getting-started/installation.md) を参照してください。

---

### 方法 B: GHCR 事前ビルド済み Docker イメージで起動(Clone不要)

リポジトリのソースコードを clone せず、Docker コンテナとして単体起動したい場合の手順です。

```bash
# 1. 作業ディレクトリの作成と移動
mkdir -p sokuto && cd sokuto

# 2. モデル成果物をホスト側にダウンロード (実体ファイルとして保存)
hf download MI-1222/sokuto-ja-310m-int8 \
  --local-dir models/modernbert-310m-int8

# 3. GHCR 事前ビルド済みイメージから直接起動 (ポート 3000)
docker run -d \
  --name sokuto \
  -p 3000:3000 \
  -v ./models/modernbert-310m-int8:/models/default:ro \
  -e SOKUTO_MODEL_DIR=/models/default \
  -e SOKUTO_ALLOW_CONTRACT_V1=1 \
  ghcr.io/mi-1222/sokuto:latest
```

---

### 方法 C: 本リポジトリを clone して Docker Compose で起動(開発・検証向け)

本プロジェクトの開発・検証を行う場合や、リポジトリ付属の Dockerfile や Docker Compose 定義を用いてローカルでビルド・起動したい場合の手順です。

```bash
# 1. リポジトリのクローンと移動
git clone https://github.com/MI-1222/sokuto.git
cd sokuto

# 2. モデル成果物の取得 (リポジトリ付属 scripts/ 配下のスクリプトを実行)
./scripts/download_models.sh tier2

# 3. Docker Compose によるコンテナ起動 (ポート 3000)
docker compose up -d sokuto-cpu
```

> [!TIP]
> サーバー起動後、ヘルスチェックエンドポイントで稼働状態を確認できます。
>
> ```bash
> curl -s http://localhost:3000/ready
> # {"status":"ready","model":"modernbert-310m-int8"}
> ```
>
> さらに低遅延な Tier 1 (130M-INT8) を Docker Compose で使用する場合は、`./scripts/download_models.sh tier1` 実行後に `docker compose --profile tier1 up -d sokuto-tier1`(ポート 3001)を実行してください。

### 3. 推論リクエストの送信 (`POST /v1/systemone`)

非構造化テキスト(`state`)と、型付けされた質問群(`questions`)を JSON で送信します。

```bash
curl -X POST http://localhost:3000/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "state": "注文番号 #10492 の商品が未着です。配送ステータスが3日前から更新されておらず、早急に対応を求めます。",
    "questions": {
      "intent": {
        "type": "choice",
        "instructions": "問い合わせ内容の意図を1つ選択してください。",
        "criteria": {
          "delivery_status": "配送状況の確認や遅延の調査",
          "cancellation": "注文のキャンセルや返品の申請",
          "technical_support": "製品の使い方や不具合の問い合わせ",
          "other": "その他の問い合わせ"
        }
      },
      "urgency": {
        "type": "score",
        "instructions": "対応の緊急度を評価してください。",
        "criteria": [
          "低 (通常営業日内に対応)",
          "中 (当日中に確認)",
          "高 (優先的な調査が必要)",
          "緊急 (即時エスカレーション要)"
        ]
      },
      "requires_human": {
        "type": "noul",
        "instructions": "人間オペレーターによる直接介入が必要である。"
      }
    }
  }'
```

### 4. レスポンス例

文章生成トークンは一切含まず、確定した判断と確率値のみが返却されます。

```json
{
  "model": "sokuto",
  "answers": {
    "intent": {
      "type": "choice",
      "choice": "delivery_status",
      "probabilities": {
        "delivery_status": 0.6582546176775596,
        "cancellation": 0.13302314239776405,
        "technical_support": 0.05012881390077335,
        "other": 0.158593426023903
      },
      "confidence": 0.14439466872871431
    },
    "urgency": {
      "type": "score",
      "score": 2.818188185321464,
      "legend": {
        "0": "低 (通常営業日内に対応)",
        "1": "中 (当日中に確認)",
        "2": "高 (優先的な調査が必要)",
        "3": "緊急 (即時エスカレーション要)"
      },
      "probabilities": {
        "0": 0.037560237431054834,
        "1": 0.02542925627019023,
        "2": 0.01827258984499057,
        "3": 0.9187379164537643
      },
      "confidence": 0.811121681845092
    },
    "requires_human": { "type": "noul", "noul": 0.104548343005757 }
  },
  "usage": { "input_tokens": 211, "output_tokens": 0 }
}
```

---

## ドキュメントナビゲーション

詳細なアーキテクチャ解説、数理仕様、学習手順、運用ガイドは `docs/` 配下に整理されています。

| セクション                                              | 主な内容                                                                                                                                                                                                                                                                                                                                            | 想定読者       |
| :------------------------------------------------------ | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------- |
| **[Getting Started](docs/getting-started/overview.md)** | [理念と価値](docs/getting-started/overview.md) / [5分チュートリアル](docs/getting-started/quickstart.md) / [環境構築・インストール](docs/getting-started/installation.md)                                                                                                                                                                           | 全員           |
| **[Architecture](docs/architecture/index.md)**          | [全体設計](docs/architecture/index.md) / [決定プリミティブ数理](docs/architecture/primitives.md) / [SAB 置換同変](docs/architecture/attention-sab.md) / [不確実性 Gating](docs/architecture/gating.md) / [OOD 安全弁](docs/architecture/ood-safety.md) / [Rust ランタイム](docs/architecture/runtime.md)                                            | アーキテクト   |
| **[API Reference](docs/api/index.md)**                  | [API 共通仕様](docs/api/index.md) / [POST /v1/systemone](docs/api/systemone.md) / [ガードレール仕様](docs/api/guardrails.md) / [メトリクス & 監視](docs/api/monitoring.md)                                                                                                                                                                          | アプリ開発者   |
| **[Benchmarks](docs/benchmarks/index.md)**              | [実機検証総括](docs/benchmarks/index.md) / [精度・較正 (ECE)](docs/benchmarks/accuracy-calibration.md) / [レイテンシ・スループット](docs/benchmarks/latency-throughput.md) / [OOD 検知性能](docs/benchmarks/ood-evaluation.md) / [量子化パリティ](docs/benchmarks/quantization-parity.md) / [他の判定モデルとの比較](docs/benchmarks/comparison.md) | モデル評価者   |
| **[Training](docs/training/index.md)**                  | [学習基盤概要](docs/training/index.md) / [データセット作成](docs/training/datasets.md) / [多重タスク SFT](docs/training/sft.md) / [RLCD (Listwise DPO)](docs/training/rlcd.md) / [事後温度較正](docs/training/calibration.md) / [ONNX 量子化](docs/training/quantization.md)                                                                        | ML エンジニア  |
| **[Operations](docs/operations/index.md)**              | [本番運用方針](docs/operations/index.md) / [Docker コンテナ運用](docs/operations/docker.md) / [エアギャップ配備](docs/operations/airgap.md) / [CPU 最適化・並列度](docs/operations/optimization.md) / [CI/CD マトリクス](docs/operations/cicd.md)                                                                                                   | SRE / インフラ |
