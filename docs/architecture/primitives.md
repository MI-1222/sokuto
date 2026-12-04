# 3大決定プリミティブの数理仕様

`sokuto` は、自然言語テキストの生成を行わず、
業務意思決定に特化した 3 つの型付き確率プリミティブ(**Choice**、**Score**、**Noul**)を単一フォワードパスで直接出力します。

本ドキュメントでは、
各プリミティブの入出力仕様、数理的定式化、損失関数設計、および配布モデルでの実測について詳述します。

---

## 1. 決定プリミティブ一覧

| プリミティブ | 型の目的               | 出力空間                                                                              | 代表的ユースケース                                               | 採用アーキテクチャ / 損失関数 (学習コードの既定)                                                                        |
| :----------- | :--------------------- | :------------------------------------------------------------------------------------ | :--------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------- |
| **`Choice`** | 排他的一括選択         | $K$ 次元確率分布 $\mathbf{p} \in \Delta^{K-1}$<br>($\sum_{i=1}^K p_i = 1$)            | チケットカテゴリ分類、担当部署振り分け、ルーティング             | 置換同変アテンション (SAB) + 2層 MLP<br>Cross-Entropy (ラベル平滑化と Focal は任意)                                     |
| **`Score`**  | 順序関係を持つ段階評価 | 離散順序確率 $\mathbf{p} \in \Delta^{M-1}$<br>連続期待値スコア $\hat{s} \in [0, M-1]$ | 優先度・緊急度評価 (5 段階なら 0〜4)、品質スコアリング、リスク度 | 段階ごとの `[OP]` を Choice と同じ形のヘッドでロジットにし、softmax<br>Ranked Probability Score (RPS) 損失 (EMD は任意) |
| **`Noul`**   | 単一命題の真偽判定     | 真実確率 $P(\text{True}) \in [0, 1]$                                                  | 利用規約違反判定、エスカレーション要否、フラグ判定               | 暗黙 2 候補プロンプト展開 + 差分シグモイド<br>BCE (ASL は任意)                                                          |

SAB は、配布モデルでは Tier 2 だけにあります。Tier 1 は SAB を持たず、候補表現を MLP に直接入力します。
配布モデルは、3 つの型とも Choice 用の 2 層 MLP で候補ごとのロジットを出し、型ごとの確率への変換はランタイムが行います。
損失は、学習コードの現行の既定です。配布モデルの学習の設定とは、一致しない場合があります。

---

## 2. Choice プリミティブ(排他的一括選択)

### 2.1 数理的定式化

入力コンテキスト(State)と指示文、および $K$ 個の選択肢候補 $C = \{c_1, c_2, \dots, c_K\}$ が与えられたとき、
バックボーンエンコーダから各候補の特殊トークン `[OP]` に対応する隠れ状態ベクトル列
$H_{\text{op}} = [h_1, h_2, \dots, h_K] \in \mathbb{R}^{K \times d}$ を抽出します。

抽出されたベクトルは置換同変アテンション(SAB)を経由した後、2層 MLP ヘッドに入力されます(Tier 1 は SAB を通さず、$h_i$ を直接入力します)。

$$z_i = W_2 \cdot \text{GELU}(W_1 h_i^{\text{sab}} + b_1) + b_2 \quad (i = 1, \dots, K)$$

- $z_i \in \mathbb{R}$: 候補 $i$ に対する未正規化の決定ロジット
- $K \in \mathbb{N}$: 提示された選択肢候補の総数 ($1 \le K \le 255$)
- $h_i^{\text{sab}} \in \mathbb{R}^d$: 置換同変アテンション (SAB) ブロックを経由した候補 $i$ の特徴量ベクトル ($d$ はバックボーンの隠れ層次元数)
- $W_1 \in \mathbb{R}^{\frac{d}{2} \times d}$: MLP 第 1 層の重み行列(中間層の次元は、現行の学習コードの既定と配布の Tier 2 では $d/2$、配布の Tier 1 では $d$)
- $b_1 \in \mathbb{R}^{\frac{d}{2}}$: MLP 第 1 層のバイアスベクトル
- $\text{GELU}(x) = x \Phi(x) = x P(X \le x), X \sim \mathcal{N}(0, 1)$: ガウス誤差線形活性化関数 (Gaussian Error Linear Unit)
- $W_2 \in \mathbb{R}^{1 \times \frac{d}{2}}$: MLP 第 2 層のスカラー射影重みベクトル
- $b_2 \in \mathbb{R}$: MLP 第 2 層のバイアス項

推論時は、事前較正された候補数依存の最適温度パラメータ $\tau^*(K)$ を用いて温度付き Softmax を適用し、
正規化確率分布を導出します。

$$p_i = \frac{\exp\left(\frac{z_i - z_{\max}}{\tau^*(K)}\right)}{\sum_{j=1}^K \exp\left(\frac{z_j - z_{\max}}{\tau^*(K)}\right)}, \quad z_{\max} = \max_{1 \le j \le K} z_j$$

- $p_i \in [0, 1]$: 候補 $i$ が採択される予測確率 ($\sum_{i=1}^K p_i = 1$)
- $z_{\max} = \max_{1 \le j \le K} z_j$: 全候補中の最大ロジット (指数関数の浮動小数点オーバーフローを防ぐための最大値減算)
- $\tau^*(K) \in \mathbb{R}^+$: 候補数 $K$ に応じてバケット(`2`、`3-5`、`6-10`、`11+`)で管理された較正温度パラメータ。配布の Tier 2 は 1.0〜1.113 で、ほぼ 1 です

### 2.2 損失関数：既定は Cross-Entropy、任意でラベル平滑化と Focal

学習コードの既定は、標準の Cross-Entropy です(ラベル平滑化 $\epsilon = 0.0$、Focal 変調 $\gamma = 0.0$ で、どちらも無効)。
過度の確信(Overconfidence)を抑えたい場合や、境界付近の学習を促進したい場合は、動的ラベル平滑化と多クラス Focal Loss を組み合わせた複合損失を設定できます。

$$\tilde{y}_k = (1 - \epsilon) \cdot \mathbb{I}(k = y) + \frac{\epsilon}{K}$$

$$\mathcal{L}_{\text{Choice}} = - \sum_{k=1}^K \tilde{y}_k (1 - p_k)^\gamma \ln(p_k)$$

- $\mathcal{L}_{\text{Choice}}$: Choice プリミティブに対する標本あたりの学習損失
- $\tilde{y}_k \in [0, 1]$: 候補 $k$ に対する平滑化正解ターゲット確率
- $y \in \{1, \dots, K\}$: 正解候補のインデックス
- $\mathbb{I}(\text{condition}) \in \{0, 1\}$: 条件が真のとき 1、偽のとき 0 を返す指示関数 (Indicator function)
- $\epsilon \in [0, 1)$: ラベル平滑化係数 (既定: $0.0$)
- $K$: 有効候補数
- $p_k \in [0, 1]$: モデルが出力した候補 $k$ の予測確率
- $\gamma \ge 0$: 容易なサンプルの損失寄与度を減衰させる Focal 変調係数 (既定: $0.0$)
- $(1 - p_k)^\gamma$: Focal 変調項 (確信度が高いサンプルほど勾配寄与を抑制)

### 2.3 配布モデルでの実測

Choice の正解率と確率の較正は、配布モデルでは次のとおりです(診断用評価、Banking77-ja、K=8、説明文あり、770 問、サーバー経由)。

| 評価         | Tier 1 | Tier 2 |
| :----------- | :----: | :----: |
| 正解率       | 約 58% | 約 86% |
| Adaptive ECE | 約 27% | 約 32% |

- 配布モデルの Choice の確率は、較正が不十分です(Tier 1 は自信過剰、Tier 2 は自信不足)
- 候補の提示順序を入れ替えると、Tier 2 でも確率が変わります(変動の平均は約 0.73〜4.1%、最大は 36% 超)
- 配布モデルは、RLCD を通っていません

条件の詳細と、候補数や説明文の有無による変化は [精度と確率較正](../benchmarks/accuracy-calibration.md) を参照してください。

---

## 3. Score プリミティブ(順序尺度・加重平均評価)

### 3.1 Score の確率分布と、順序の扱い

$M$ 段階($2 \le M \le 10$)の Score は、各段階の `[OP]` に対して、Choice と同じ形の MLP がスカラーのロジット $z_k$($k = 0, \dots, M-1$)を出し、
Score 用の較正温度 $\tau$(段階数 2〜5 と 6〜10 のバケット)で softmax を取って、離散確率 $p_k$ にします。

$$p_k = \frac{\exp\left(\frac{z_k - z_{\max}}{\tau}\right)}{\sum_{j=0}^{M-1} \exp\left(\frac{z_j - z_{\max}}{\tau}\right)}$$

- 段階の大小関係は、確率の形には組み込んでいません。隣り合う段階の確率が近くなる保証は、ありません
- 順序の情報は、損失(第 3.3 節の RPS)が、累積分布の距離として学習させます
- 通常の Cross-Entropy で学習すると、5 段階で正解が段階 4 のときに、段階 3 と予測する誤りと段階 0 と予測する誤りを、同じペナルティで扱います。RPS は、離れた段階への予測ほど重く罰します

> [!NOTE]
> 過去の学習コードには、順序回帰の累積リンクモデル CORAL($P(Y > k) = \sigma(w^T h - b_k)$、閾値バイアスの単調性を softplus の増分で保証)で Score を表すヘッドがありました。
> 現行の学習コードに CORAL はありません(`score_loss_type` は `rps` と `emd` で、`"coral"` を指定すると `ValueError` になります)。配布モデルの学習時の損失とヘッドの構成について、確認できる記録は残っていません。配布の ONNX に CORAL のヘッドは入っておらず、推論では Score も上の softmax で解いています。

---

### 3.2 連続期待値スコア $\hat{s}$ と分散確信度

離散確率質量分布 $\mathbf{p} = [p_0, p_1, \dots, p_{M-1}]$ から、
0 始まりの段階インデックス($k \in \{0, \dots, M-1\}$)に基づく
連続値としての期待値スコア $\hat{s}$ および予測分散 $\text{Var}(S)$ を算出します。

$$\hat{s} = \sum_{k=0}^{M-1} k \cdot p_k$$

$$\text{Var}(S) = \sum_{k=0}^{M-1} (k - \hat{s})^2 \cdot p_k$$

- $\hat{s} \in [0, M-1]$: 0 始まりの評価インデックスに対する連続加重平均期待値スコア
- $M$: 評価尺度段階数
- $k \in \{0, \dots, M-1\}$: 0-indexed による評価段階インデックス
- $p_k \in [0, 1]$: 段階 $k$ の予測離散確率質量 ($P(Y=k+1)$ に相当)
- $\text{Var}(S) \ge 0$: 予測分布の事後分散 (予測のばらつき度合い)

#### 順序尺度における分散確信度 $C_{\text{var}}$

Score 型では、通常のシャノンエントロピーを用いると、
「極端な二極化(例: レベル 0 とレベル 4 に 0.5 ずつ分裂するバイモーダル)」と
「隣接段階への迷い(例: レベル 2 とレベル 3 に 0.5 ずつ分裂する低分散)」の深刻度の違いを判別できません。

そのため、sokuto では $M$ 段階における理論上の最大分散
$V_{\max} = \frac{(M-1)^2}{4}$(両極端に 0.5 ずつ配分された二極化状態)に対する比率に基づき、
正規化分散確信度 $C_{\text{var}} \in [0.0, 1.0]$ を算出します。

$$C_{\text{var}} = 1.0 - \frac{\text{Var}(S)}{V_{\max}} = 1.0 - \frac{4 \cdot \text{Var}(S)}{(M-1)^2}$$

- $C_{\text{var}} \in [0.0, 1.0]$: 理論最大分散で正規化した分散確信度 (1.0 は完全確信、0.0 は最大二極化)
- $\text{Var}(S)$: 上記で算出した事後分散
- $V_{\max} = \frac{(M-1)^2}{4}$: $M$ 段階の順序尺度空間において取り得る理論上の最大分散 (両端のインデックス $0$ と $M-1$ にそれぞれ確率 $0.5$ ずつ配分された完全二峰性・意見二極化状態での分散)

### 3.3 損失関数：Ranked Probability Score (RPS)

学習損失の既定は、
予測累積分布 $\hat{C}_k = P(Y \le k)$ と
正解累積分布 $C_k^* = \mathbb{I}(y \le k)$ の差の二乗平均である
**RPS 損失**(`score_loss_type='rps'`)です。
`score_loss_type='emd'` を指定すると、Wasserstein 距離に基づく損失に切り替えられます。

$$\mathcal{L}_{\text{RPS}} = \frac{1}{M-1} \sum_{k=1}^{M-1} \left( \hat{C}_k - C_k^* \right)^2$$

- $\mathcal{L}_{\text{RPS}}$: Ranked Probability Score (RPS) 損失
- $M$: 評価尺度段階数
- $k \in \{1, \dots, M-1\}$: 累積閾値インデックス (最終段階 $M$ の累積値は常に $1.0$ となり差分が $0$ になるため除外)
- $\hat{C}_k = \sum_{j=1}^k P(Y=j)$: モデルの予測累積分布関数 (CDF)
- $C_k^* = \mathbb{I}(y \le k)$: 正解ランク $y \in \{1, \dots, M\}$ に対する正解累積ステップ関数
- $\mathbb{I}(\text{condition}) \in \{0, 1\}$: 指示関数
- $y \in \{1, \dots, M\}$: 正解の評価段階レベル

これにより、正解から離れた予測ほど二乗誤差で厳罰化され、順序関係を的確に捉えた勾配伝播が実現します。

---

## 4. Noul プリミティブ(命題真偽判定)

### 4.1 プロンプトレベルの真偽 2 候補展開と差分シグモイド

Noul は、与えられた文脈(State)に対して特定の命題(Instructions)が成立するか否かを
$0.0 \sim 1.0$ の真実確率として返すプリミティブです。

#### 過去の検討：スカラーロジット直結ヘッドの課題

初期設計では、指示文と文脈から単一のスカラーロジット $z$ を出力し
$\sigma(z)$ を計算する単純な二値分類ヘッドの採用を検討していました。
しかし、Choice や Score とは異なる非対称な出力構造を導入すると、
ONNX エクスポート時の計算グラフが多岐に分岐し、
推論エンジンの出力の扱いを複雑化させる懸念がありました。

#### 改善策：暗黙の真偽 2 候補展開 (`[OP]` 統一アーキテクチャ)

sokuto では、Noul 型の質問をプロンプト整形層において
暗黙の 2 候補 `"[OP] 真 (True) [OP] 偽 (False)"` へと動的に展開します。

これにより、Choice や Score と同一のバックボーンと判定ヘッド(Tier 2 と現行の学習コードでは SAB を含む)を共有し、
真(`true`)と偽(`false`)に対応する 2 つの生ロジット $[z_{\text{true}}, z_{\text{false}}]$ を抽出します。

推論時は、数値安定化された符号分岐シグモイド関数により、
ロジット差分から真実確率 $P(\text{True})$ を直接導出します。

$$P(\text{True}) = \sigma\left(\frac{z_{\text{true}} - z_{\text{false}}}{\tau_{\text{eff}}}\right) = \begin{cases} \frac{1}{1 + \exp\left(-\frac{z_{\text{true}} - z_{\text{false}}}{\tau_{\text{eff}}}\right)} & (z_{\text{true}} \ge z_{\text{false}}) \\ \frac{\exp\left(\frac{z_{\text{true}} - z_{\text{false}}}{\tau_{\text{eff}}}\right)}{1 + \exp\left(\frac{z_{\text{true}} - z_{\text{false}}}{\tau_{\text{eff}}}\right)} & (z_{\text{true}} < z_{\text{false}}) \end{cases}$$

`calibration.json` の `temperature_map.noul_bias`(既定 0)が指定されている場合は、ロジット差から $b$ を引いてから温度で割ります。
$$P(\text{True}) = \sigma\left(\frac{z_{\text{true}} - z_{\text{false}} - b}{\tau_{\text{eff}}}\right)$$

- $z_{\text{true}} \in \mathbb{R}$: 真 (`[OP] 真 (True)`) 候補スロットから出力された生ロジット
- $z_{\text{false}} \in \mathbb{R}$: 偽 (`[OP] 偽 (False)`) 候補スロットから出力された生ロジット
- $z_{\text{true}} - z_{\text{false}}$: 真偽候補間の相対的ロジット差分
- $\sigma(x) = \frac{1}{1 + \exp(-x)}$: 標準ロジスティックシグモイド関数
- $\tau \in \mathbb{R}^+$: 較正温度パラメータ
- $\tau_{\text{eff}} = \max(\tau, 10^{-4})$: ゼロ除算および極小温度による指数オーバーフローを防止する安全下限クランプ付き有効温度
- 符号分岐 ($z_{\text{true}} \ge z_{\text{false}}$ と $z_{\text{true}} < z_{\text{false}}$): 指数関数の引数が常に非正 ($\le 0$) となるよう数理的に同値変形し、浮動小数点演算でのオーバーフロー (`inf` / `NaN`) を完全に排除する数値安定化シグモイド実装

Jev 公式 API 契約に基づき、Noul 型の判定結果(`Answer`)には
`choice` や `score`、`probabilities`、`confidence` は出力せず、
計算された真実確率のみを `noul: Some(P(True))` として格納します(ゲーティングが有効なら、`gating` が付きます)。

### 4.2 損失関数：既定は BCE、任意で Asymmetric Loss (ASL)

学習コードの既定は、真偽 2 候補のロジット差から求めた $p = \sigma(z_{\text{true}} - z_{\text{false}})$ に対する BCE です(2 候補の softmax の Cross-Entropy と同じ)。
ラベル平滑化(`noul_label_smoothing`)は、既定で無効です。

Noul 型タスクは、陰例(Negative / False)が陽例(Positive / True)に対して多く、不均衡になりやすい場合があります。
容易な陰例(Easy Negatives)が勾配の大半を支配して境界が甘くなるのを防ぎたい場合は、
`noul_loss_type='asl'` で、非対称損失(Asymmetric Loss)を選べます。

$$\mathcal{L}_{\text{ASL}} = - y (1 - p)^{\gamma_+} \ln(p + \epsilon) - (1 - y) (p_m)^{\gamma_-} \ln(1 - p_m + \epsilon)$$

- $\mathcal{L}_{\text{ASL}}$: Noul タスク向け非対称損失 (Asymmetric Loss)
- $p = \sigma(z_{\text{true}} - z_{\text{false}}) \in [0, 1]$: モデルが予測した真実確率
- $y \in \{0.0, 1.0\}$: 正解真偽バイナリラベル (True が正解のとき 1.0、False が正解のとき 0.0)
- $p_m = \max(p - m, 0) \in [0, 1]$: 負例マージン閾値 $m$ によりシフト・クランプされた切り捨て確率
- $m \in [0, 1)$: 負例に対するハードカットオフ確率マージン (デフォルト: $0.05$)
- $\gamma_+ \ge 0$: 正例に対する Focal 変調パラメータ (デフォルト: $1.0$)
- $\gamma_- \ge 0$: 負例に対する Focal 変調パラメータ (デフォルト: $4.0$)
- $\epsilon > 0$: 対数計算におけるゼロ除算・発散 ($-\infty$) を防ぐための微小安定化定数 (デフォルト: $10^{-8}$)

$\gamma_- = 4.0 > \gamma_+ = 1.0$ と非対称に設定することで、
確信度の高い陰例からの勾配寄与を小さくし、正例と境界サンプルの学習を重視します。
ASL が BCE より良いかは、現行のヘッドでは測っていません。

---

## 5. Rust ランタイムとの契約整合性

sokuto のアーキテクチャでは、
Python 側の ONNX エクスポート層と Rust ランタイム側の決定解決エンジン([`sokuto-core/src/decision.rs`](../../crates/sokuto-core/src/decision.rs))が、
**単一の統一テンソル契約** に基づいてシームレスに結合されています。

### 5.1 統一 ONNX 計算グラフ

ONNX モデルは、プリミティブ種別に依存しない単一の計算グラフとしてエクスポートされます。

1. **入力テンソル**: `input_ids`, `attention_mask`, `op_indices` の 3 テンソルを受け取ります(配布モデルの契約 v1)。現行の契約 v2 のモデルは、質問の型の番号 `question_type` を加えた 4 テンソルを受け取ります。
2. **中間表現**: `OptionGatherLayer` で各 `[OP]` マーカーの隠れ状態を抽出します。Tier 2 と現行の学習コードのモデルは、`SetAttentionBlock` (SAB) により候補間の置換同変自己注意を適用します。現行の学習コードのモデルは、その前に、質問の型の番号から作る FiLM 変調を候補表現にかけます。
3. **出力テンソル**: 2 層 MLP (`ChoiceHead`) を経由し、各候補スロットのスカラーロジット列 `logits` ($[B, K]$) を一元的に出力します。無効候補スロットには $-10^4$ がマスク代入されます。

### 5.2 ランタイム解決層での型安全ディスパッチ

Rust 側の推論パイプラインは、同一の出力ロジットバッファを受け取り、
質問スキーマ([`QuestionType`](../../crates/sokuto-core/src/schema.rs))に応じて、型ごとに判定結果を解決します。

1. **Choice**: 有効候補スライスに対し、較正温度 $\tau^*(K)$ による Softmax を適用(`softmax_into` は、呼び出し側が渡した出力バッファに書き込む)。最大確率候補のキー、確率分布、および複合確信度 $S_{\text{confidence}} = (1 - H_{\text{norm}}) \times M(p)$ を格納した `Answer::choice` を返却。
2. **Score**: 各段階の `[OP]` ロジットスライスに対し Softmax を適用して離散確率質量分布 $\mathbf{p}$ を復元。加重平均 $\hat{s} = \sum_{k=0}^{M-1} k \cdot p_k$ および正規化分散確信度 $C_{\text{var}}$ を格納した `Answer::score` を返却。
3. **Noul**: 先頭 2 要素のロジット差分 $(z_{\text{true}} - z_{\text{false}})$ から符号分岐シグモイドにより真実確率を算出。Jev 公式契約に従い `noul: Some(P(True))` のみを格納した `Answer::noul` を返却。

型ごとの違いはランタイム側の解決で吸収するため、ONNX のグラフは型によらず 1 つです。
