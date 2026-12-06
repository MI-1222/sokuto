# 不確実性幾何指標 ($S_{\text{confidence}}$) と適応型 Gating ルーティング

`sokuto` は、単に最も確率の高い候補を返すだけでなく、
「自らの推論がどれほど確かなのか」を幾何学的に測定し、
不確実な境界事例を大型自己回帰 LLM(System 2)へ委ねるための判定と、委託用のプロンプトを返す
**動的 Gating 機構** を備えています(System 2 の呼び出しは、クライアントまたは SDK が行います)。

本ドキュメントでは、
候補数 $K$ の変動に左右されない複合確信度指標 $S_{\text{confidence}}$ の数理、
3 系統ルーティングの判定基準、
および CoT プロンプト自動生成の設計を解説します。

---

## 1. 従来の不確実性指標が抱えていた欠陥

### 1.1 最大確率(Top-1 確率)の罠

ナイーブな信頼度測定として最も一般的に用いられるのは、最大予測確率 $\max_{i} p_i$ です。
しかし、この値は **選択肢数 $K$ の大きさに極めて強く依存する** ため、システム全体で統一した閾値を設定できません。

- **$K = 2$ の場合**: 確率が $p_1 = 0.55, p_2 = 0.45$ のとき、最大確率は $0.55$ です。これはコイン投げに近く、極めて危険な拮抗状態(高不確実性)です。
- **$K = 20$ の場合**: 確率が $p_1 = 0.55$ で残りの 19 候補がそれぞれ約 $0.02$ のとき、最大確率は同じ $0.55$ です。しかしこの場合、第 1 位は他を圧倒しており、極めて確信度の高い判定です。

このように、同じ $\max p_i = 0.55$ であっても、候補数によって意味が正反対になってしまいます。

### 1.2 生のシャノンエントロピーの限界

シャノンエントロピー $H(p) = - \sum_{i=1}^K p_i \ln p_i$ を用いる場合も同様の問題が生じます。
エントロピーの最大値は $\ln K$ であるため、$K$ が変動するとエントロピーの上限が変化し、
単一の閾値で「迷い」を定義することが不可能でした。

---

## 2. 幾何学的不確実性指標の数理仕様

sokuto では、候補数 $K$($1 \le K \le 255$)がいかに動的に変化しても
同一の尺度で解釈可能な 2 つの幾何学的指標と、
それらを統合した**複合確信度スコア** $S_{\text{confidence}}$ を採用しています。

```mermaid
flowchart LR
  P["較正確率分布 p"] --> H["1. 正規化エントロピー<br/>H_norm(p) = H(p) / ln(K)"]
  P --> M["2. トップマージン<br/>M(p) = p_(1) - p_(2)"]
  H --> COMP["複合確信度スコア<br/>S_confidence = (1 - H_norm) * M"]
  M --> COMP
  COMP --> ROUTE{"3 系統ルーティング判定"}
```

### 2.1 正規化エントロピー $\tilde{H}(p)$

エントロピーをその理論的最大値 $\ln K$ で除算し、区間 $[0.0, 1.0]$ に正規化します。

$$\tilde{H}(p) = \frac{H(p)}{\ln K} = - \frac{1}{\ln K} \sum_{i=1}^K p_i \ln p_i$$

- **性質**:
  - 完全な一様分布($p_i = 1/K$、全候補で迷っている状態)のとき、厳密に $\tilde{H}(p) = 1.0$。
  - 決定的一択($p_1 = 1.0, p_{i>1} = 0.0$)のとき、厳密に $\tilde{H}(p) = 0.0$。
  - 単一候補($K=1$)の場合は、ショートサーキットにより $\tilde{H}(p) = 0.0$。

### 2.2 トップマージン $M(p)$

確率値降順ソート列 $p_{(1)} \ge p_{(2)} \ge \dots \ge p_{(K)}$ における、第 1 位と第 2 位の差分(マージン)です。

$$M(p) = p_{(1)} - p_{(2)}$$

- **役割**:
  エントロピー全体が比較的低くても、上位 2 つの候補が $p_{(1)} = 0.49, p_{(2)} = 0.48$ のように競り合っている場合(バイモーダルな迷い)、マージン $M(p) = 0.01$ は極小となります。マージンを見ることで、エントロピーだけでは捉えにくい上位 2 候補の競合を検出します。

### 2.3 複合確信度スコア $S_{\text{confidence}}$

sokuto のコア数理モジュール([`crates/sokuto-core/src/math.rs`](../../crates/sokuto-core/src/math.rs) の `composite_confidence`)では、
分布全体の確信度 $(1 - \tilde{H}(p))$ と首位の優位度 $M(p)$ の積として複合確信度を定義します。

$$S_{\text{confidence}} = \left( 1 - \tilde{H}(p) \right) \cdot M(p) \in [0.0, 1.0]$$

Choice の応答の `confidence` は、この値です。首位の確率そのものではありません。
たとえば、3 候補の確率が (0.877, 0.058, 0.065) のとき、首位の確率は 0.877 ですが、$M(p) = 0.812$、$1 - \tilde{H}(p) = 0.583$ なので、$S_{\text{confidence}} = 0.474$ です。
Score の `confidence` は正規化分散確信度 $C_{\text{var}}$([プリミティブ数理仕様](./primitives.md))、Noul の実効確信度は $|2P(\text{True}) - 1|$ です。

#### 特徴と挙動

1. **候補数非依存性**: $K=3$ でも $K=50$ でも、完全な一様分布では $S_{\text{confidence}} = 0.0$、圧倒的勝利では $1.0$ に漸近します。
2. **二重安全弁**: エントロピーが低くてもマージンが小さければ $S_{\text{confidence}}$ は低下し、逆にマージンが多少あっても全体の裾野が広がっていれば抑制されます。
3. **上限**: $1 - \tilde{H}(p) \le 1$ なので、$S_{\text{confidence}} \le M(p)$ です。$S_{\text{confidence}}$ が大きいことは、マージンが大きいことを含みます。

---

## 3. 3 系統適応型 Gating ルーティング

推論エンジンは、実効確信度、トップマージン $M(p)$、エントロピー、および正規化自由エネルギー $E_{\text{norm}}(x)$ に基づき、
以下の 3 つのルートへ判定を振り分けます。同じ入力(確信度、エントロピー、マージン、自由エネルギー)、閾値、質問の型からは、常に同じルートになります([`crates/sokuto-core/src/gating.rs`](../../crates/sokuto-core/src/gating.rs))。
実効確信度は、Choice では $S_{\text{confidence}}$、Score では $C_{\text{var}}$、Noul では $|2P(\text{True}) - 1|$ です。

```mermaid
flowchart TD
  Ans["Answer 生成"] --> OOD{"Choice のみ：OOD 検査<br/>E_norm > energy_threshold<br/>または 緩和閾値の超過 ＆ 確信度・マージン不足 ?"}
  OOD -->|Yes （定義外）| FB["Fallback<br/>（安全弁フォールバック / 棄却）"]
  OOD -->|No| GUARD{"Choice のみ：二者拮抗の検査<br/>（1 - H_norm） >= 0.70 ＆＆ M < 0.15 ?"}
  GUARD -->|Yes （上位 2 候補が競合）| ESC["ConfirmOrEscalate<br/>（System 2 CoT エスカレーション）"]
  GUARD -->|No| CONF{"実効確信度 >= 0.70 ?"}
  CONF -->|Yes| AUTO["AutoExecute<br/>（自動実行の候補）"]
  CONF -->|No| LOW{"実効確信度 >= 0.35 ?"}
  LOW -->|Yes （境界）| ESC
  LOW -->|No （確信皆無）| FB
```

### 3.1 Energy-based OOD（分布外・未定義カテゴリ）検査

Choice 型の質問では、確率分布の計算とは別に、決定ロジット $z \in \mathbb{R}^K$ と専用温度パラメータ $T$ を用いて正規化ヘルムホルツ自由エネルギー $E_{\text{norm}}(x)$ を算出します([`crates/sokuto-runtime/src/engine/gating.rs`](../../crates/sokuto-runtime/src/engine/gating.rs))。

$$E_{\text{norm}}(x) = - T \ln \sum_{i=1}^K \exp(z_i / T) + T \ln K$$

入力テキストが提示された選択肢のいずれにも該当しない未定義カテゴリ（None of the above / OOD）である場合、ロジット全体が小さくなり、自由エネルギーが大きくなることを想定しています。この想定は常には成り立たず、Tier 2 では、選択肢に該当する入力を棄却することもあります([OOD 検知評価](../benchmarks/ood-evaluation.md))。
OOD の判定は、次の 2 段階です。

1. **ハード遮断**: $E_{\text{norm}}(x) > \tau_{\text{energy}}$ ならば、確信度とマージンによらず `Fallback` にする。
2. **ハイブリッド遮断**: `loose_energy_threshold`、`ood_min_confidence`、`ood_min_margin` の 3 つが指定されているとき、$E_{\text{norm}}(x) > \tau_{\text{loose}}$ かつ(確信度 < `ood_min_confidence` または マージン < `ood_min_margin`)ならば、`Fallback` にする。

閾値は、モデルの `calibration.json` の `gating_thresholds` で決まります。無い場合は、既定値 ($\tau_{\text{energy}} = -1.0$、ハイブリッド遮断は無効)が使われます。
配布モデルの設定は次のとおりです。

| 項目                   | Tier 1 (130M-INT8)                    | Tier 2 (310M-INT8)                                                              |
| :--------------------- | :------------------------------------ | :------------------------------------------------------------------------------ |
| `gating_thresholds`    | 無し (ランタイムの既定値)             | 有り                                                                            |
| $\tau_{\text{energy}}$ | $-1.0$                                | $1.0$                                                                           |
| エネルギーの温度 $T$   | 候補数バケットの温度 (K=3〜5 で 3.31) | $0.15$ (`energy_temperature`)                                                   |
| ハイブリッド遮断       | 無効                                  | $\tau_{\text{loose}} = 0.2$、`ood_min_confidence` = 0.4、`ood_min_margin` = 0.2 |

Tier 1 の設定では、ID の入力の多くも棄却されます(手作りの 13 件のうち 12 件)。実測は [OOD 検知評価](../benchmarks/ood-evaluation.md) を参照してください。

### 3.2 ルーティング判定基準表

| ルーティング種別        | 判定条件                                                                                                                         | 推奨アクション                                                                                                                                                      |
| :---------------------- | :------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **`AutoExecute`**       | OOD でなく、実効確信度 $\ge 0.70$ (Choice は、二者拮抗の検査も通ること)                                                          | **自動実行の候補**。<br>誤りも含まれるため、誤りの影響が大きい処理には確認を挟みます。                                                                              |
| **`ConfirmOrEscalate`** | OOD でなく、$0.35 \le$ 実効確信度 $< 0.70$。または Choice で、$1 - \tilde{H}(p) \ge 0.70$ かつ $M(p) < 0.15$ (上位 2 候補が競合) | **System 2 (大型 LLM) への委託または人手確認**。<br>確信度が低い事例や、候補が競合した事例を、高コストな推論器に渡します。確信度の高い誤りは渡りません。            |
| **`Fallback`**          | 実効確信度 $< 0.35$ (二者拮抗の場合を除く)。または OOD                                                                           | **安全弁フォールバック**。<br>確信度が足りない入力や、OOD と判定した入力に、デフォルトの安全処理を実行します。配布の Tier 2 では、診断用評価の約 74% が該当します。 |

#### 二者拮抗の検査

Choice では $S_{\text{confidence}} \le M(p)$ なので、$S_{\text{confidence}} \ge 0.70$ ならば $M(p) \ge 0.70$ になります。
このため、$S_{\text{confidence}}$ にマージンの条件を重ねても働きません。
そこで、二者拮抗の検査には、エントロピーだけから求めた $1 - \tilde{H}(p)$ を使います。

候補数 $K$ が大きく、確率が上位 2 候補に集中していて互いに近い場合は、$1 - \tilde{H}(p)$ は高く、$M(p)$ は小さくなります。
このとき $S_{\text{confidence}}$ は 0 に近いので、検査が無ければ `Fallback` になりますが、2 候補に絞れているので、`ConfirmOrEscalate` として System 2 に 2 候補の比較を委ねます。

---

## 4. System 2 連携用 CoT プロンプト自動生成機構

### 4.1 インプロセスでの生成

判定が `AutoExecute` 以外(`ConfirmOrEscalate` または `Fallback`)になった場合、
Rust ランタイムは外部の Python スクリプト等を呼び出すことなく、
インプロセスで直ちに **「なぜ迷ったのか、どの候補間で競合しているのか」** を構造化した Chain-of-Thought(CoT)プロンプトを自動構築します([`crates/sokuto-runtime/src/engine/escalation.rs`](../../crates/sokuto-runtime/src/engine/escalation.rs))。

### 4.2 生成プロンプトの構成

自動生成されるプロンプトには、以下の診断メタデータが注入されます。

1. **システムロールとデータの区切り**: System 2 としての客観的検証ロールを付与し、未信頼のデータを `<context>` タグで区切る(タグで区切るだけで、プロンプトインジェクションを防げることは確かめていない)
2. **対象コンテキスト(State)**: 文字数上限(`max_state_chars`)による安全なトランケーションを含む判断材料
3. **質問および評価基準(Criteria)**: 質問指示文および候補ラベル一覧
4. **System 1 診断レポート(Uncertainty Analysis)**: 判定ルーティング、実効確信度スコア、上位候補の確率差(Top-Margin)
5. **思考連鎖(CoT)誘導 & 出力制約**: 競合候補の差異を客観的に比較・検証するステップ誘導

#### レスポンス JSON 例(API `Answer.gating` 抜粋)

API レスポンス([`crates/sokuto-core/src/schema.rs`](../../crates/sokuto-core/src/schema.rs))の各質問回答 `answers.<question_id>` 内の `gating` フィールドに以下の構造で格納されます。
応答全体には、最悪値ルールで集約した `routing` が付きます。
値は、構造を示す一例です(確率から $S_{\text{confidence}}$ などを計算した、整合する値にしています)。`energy` と `is_ood` は、配布の Tier 2 の閾値($\tau_{\text{energy}} = 1.0$、ハイブリッド遮断あり)を想定しています。

```json
{
  "model": "sokuto",
  "answers": {
    "intent_classification": {
      "type": "choice",
      "choice": "technical_support",
      "confidence": 0.54,
      "probabilities": {
        "technical_support": 0.9,
        "billing_inquiry": 0.06,
        "general_inquiry": 0.04
      },
      "gating": {
        "route": "confirm_or_escalate",
        "confidence": 0.54,
        "margin": 0.84,
        "entropy": 0.357,
        "energy": 0.42,
        "is_ood": false,
        "reason": "実効確信度(0.540)が確認要求境界 [0.350, 0.700) 内のため二次検証が必要です。",
        "escalation": {
          "top_candidates": [
            { "candidate": "technical_support", "probability": 0.9 },
            { "candidate": "billing_inquiry", "probability": 0.06 },
            { "candidate": "general_inquiry", "probability": 0.04 }
          ],
          "margin": 0.84,
          "uncertainty_reason": "実効確信度(0.540)が確認要求境界 [0.350, 0.700) 内のため二次検証が必要です。",
          "prompt_template": "You are an advanced analytical reasoning assistant (System 2) collaborating with a high-throughput, low-latency discriminator (System 1).\nYour task is to analyze the provided context, resolve ambiguities where System 1 is uncertain, and make a rigorous, final decision.\n\n【セキュリティ境界に関する厳格な指示】\n...\n### 1. 対象コンテキスト (State)\n<context>\n...\n</context>\n\n### 2. 質問および評価基準 (Criteria)\n- **質問キー**: `intent_classification`\n...\n### 3. System 1 診断レポート (Uncertainty Analysis)\n- **エスカレーション種別**: `confirm_or_escalate`\n- **実効確信度スコア**: 54.0%\n- **上位2候補確率差 (Top-Margin)**: 84.0%\n...\n### 4. 思考連鎖 (Chain-of-Thought) の誘導および回答フォーマット\n質問について、System 1 の判定では候補「technical_support」(確信度 90.0%) と「billing_inquiry」(確信度 6.0%) の間で迷いが生じています (確率差: 84.0%)。\nState の記述を精読し、両候補の定義・前提条件・例外規定の差異をステップ・バイ・ステップで比較・検証して、思考連鎖 (Chain-of-Thought) に基づき最適な決定を行ってください。"
        }
      }
    }
  },
  "routing": {
    "aggregate_route": "confirm_or_escalate",
    "auto_execute_count": 0,
    "confirm_count": 1,
    "fallback_count": 0,
    "escalation_needed": true
  },
  "usage": {
    "input_tokens": 128,
    "output_tokens": 0
  }
}
```

---

## 5. 実測の状況

配布モデルの診断用評価 (Banking77-ja、K=8、説明文あり、770 問、サーバー経由、配布の `calibration.json` の閾値) では、ルートごとの件数は次のとおりでした。
ルートごとの正解率は、記録に残っていません。

| モデル | AutoExecute | ConfirmOrEscalate | Fallback | 全体の正解率 |
| :----- | ----------: | ----------------: | -------: | -----------: |
| Tier 1 |      250 件 |             19 件 |   501 件 |       約 58% |
| Tier 2 |       32 件 |            168 件 |   570 件 |       約 86% |

- Tier 2 は、全体の正解率が約 86% でも、約 74% (570/770 件) が `Fallback` になります
- Tier 1 は、全体の正解率が約 58% でも、約 32% (250/770 件) が `AutoExecute` になります
- `Fallback` には、OOD と判定されたものと、実効確信度が 0.35 未満のものの両方が含まれます。内訳は記録に残っていません
- `AutoExecute` に回った判定の正解率は、測っていません
- 開発者が作った少数の日本語の問題 (2026-12-05、Tier 2) では、伝聞を含む文の Noul と、皮肉を含む文の Score で、確信度の高い誤りが `AutoExecute` になりました。件数が少なく、割合としては扱えません

関連する測定として、次のものがあります。

- **配布モデルの選択的分類 (Banking77-ja、K=8、770 問、サーバー経由)**: 確信度に、$S_{\text{confidence}}$ ではなく首位の確率を使った測定です。選択精度 95% で自動実行できる割合は、Tier 1 と Tier 2 のどちらも約 0.3% でした。首位の確率が高い質問ほど正解率が高いとは限りません。Tier 2 では、首位の確率が上位 4 分の 1 (0.78〜0.93) の質問の正解率は約 71% で、中位 (0.56〜0.78) の約 97〜99.5% より低くなりました ([精度と確率較正](../benchmarks/accuracy-calibration.md))
- **OOD の検知**: 手作りの 26 件で測っています ([OOD 検知評価](../benchmarks/ood-evaluation.md))

ゲーティングの計算と、System 2 向けのプロンプトの生成に要する時間は、単独では測っていません。
