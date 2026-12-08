# アーキテクチャ全体像とハイブリッド境界設計

`sokuto`(_即答_)は、学習フェーズの柔軟性と、本番推論フェーズの低遅延を狙って、
**「Python 学習・最適化パイプライン」** と **「Rust 推論ランタイム」**
を明確に分離したハイブリッドアーキテクチャを採用しています。
なお既定では、サーバーが State の末尾に分単位の基準時刻を付けるため、同じ State でも処理する時刻によって判定の値が変わります。固定の方法は [ガードレール仕様](../api/guardrails.md) の「基準時刻の設定」を参照してください。

本ドキュメントでは、この境界設計を採用した理由、過去の設計変更の経緯、および両者を繋ぐモデル仕様について詳述します。

---

## 1. 全体アーキテクチャの鳥瞰

sokuto の処理ライフサイクルは、
学習・最適化フェーズ(Python)と、
本番推論フェーズ(Rust)の 2 つの閉じた領域に分離されています。

```mermaid
flowchart TB
  subgraph Python ["Python 学習・最適化パイプライン"]
    direction TB
    D1["JGLUE / 実務コーパス"] --> TR["多重タスク SFT パイプライン<br/>（既定の損失: CE / RPS / BCE）"]
    TR --> RLCD["RLCD 確率較正（任意）<br/>（厳密適格スコア ＆ Listwise DPO）"]
    RLCD --> CALIB["事後温度スケーリング<br/>（候補数バケット別 $\tau^*$ フィッティング）"]
    CALIB --> EXP["ONNX グラフエクスポート<br/>（標準オペレータへの平坦化）"]
    EXP --> QNT["ハイブリッド動的 INT8 量子化<br/>（バックボーンの重みを INT8 / 判定ヘッドの MatMul は FP32）"]
  end

  subgraph Boundary ["アーティファクト境界 （型・数値の契約）"]
    direction LR
    ART1["model.onnx"]
    ART2["calibration.json<br/>（バケット温度 ＆ ゲーティング閾値（任意））"]
    ART3["tokenizer.json<br/>（語彙 ＆ [OP] 特殊トークン）"]
  end

  subgraph Rust ["Rust 本番推論ランタイム （sokuto）"]
    direction TB
    REQ["HTTP リクエスト （JSON）<br/>POST /v1/systemone"] --> GUARD["入力ガードレール<br/>（上限検査 / サニタイズ / 日時の正規化 / Score と Noul の前処理）"]
    GUARD --> TOK["JevTokenizer<br/>（State は 1 回だけトークナイズ）"]
    TOK --> POOL["InferenceEngine セッションプール<br/>（ORT 物理コア基準のスレッド数 / mimalloc）"]
    POOL --> DEC["判定の解決<br/>（温度付き softmax / 期待値 / シグモイド / 正規化自由エネルギー）"]
    DEC --> GATE{"複合確信度 Gating<br/>（$S_{\text{confidence}}$ ＆ Margin）"}
    GATE -->|高確信度| AUTO["AutoExecute （自動実行の候補）"]
    GATE -->|境界事例| ESC["ConfirmOrEscalate （System 2 への委託用プロンプトを生成）"]
    GATE -->|低確信度・定義外| OOD["Fallback （OOD 安全弁による棄却を含む）"]
  end

  QNT --> Boundary
  Boundary --> Rust
```

---

## 2. なぜ Python と Rust を分離したのか

### 2.1 設計の背景：推論エンジンに Python ランタイムを持ち込まない理由

`sokuto` ではプロジェクト最初期から、
学習・モデル最適化フェーズ(Python)と本番推論フェーズ(Rust)を分離する境界設計を採用しています。

機械学習サービスでは Python(FastAPI / Uvicorn + PyTorch / ONNX Runtime)によるサービングが一般的であり、
先行の Jev 対抗オープンソース実装である **[Laya](https://github.com/NandhaKishorM/laya)** も、Python のパッケージ(pip)を中心に構築されています(ONNX Runtime で動く Rust 版も、別のパッケージとして提供されています)。
Laya のようなアプローチは Python エコシステム(Pydantic や LangChain 等)との親和性や迅速なプロトタイピングに優れる一方、
`sokuto` が目指す「閉域網で動く、ミリ秒級・小リソースの System 1 意思決定エンジン」としては、以下の制約を避けたいと考えました。
次の項目は設計上の動機です。Laya との日本語での比較(HTTP 経由の遅延を含む)は [他の判定モデルとの比較](../benchmarks/comparison.md) にありますが、モデルも違うため、ランタイムの違いだけによる性能の差は測っていません。
なお、同じ比較の処理量の測定では、Tier 2 は Python で動く `laya-multilingual` より 1 件あたりの CPU 時間が約 1.6 倍で、メモリのピークは同程度でした(Tier 1 は CPU 時間が少ない)。Rust にしたことで、Python の実装より軽くなったとは言えていません。

1. **マルチプロセス時のメモリ多重化と GIL 競合**:
   Python で並行リクエストを処理する場合、マルチプロセス構成ではモデルの重みがプロセス数分複製されてメモリフットプリントが増えます。一方、マルチスレッド構成では GIL(Global Interpreter Lock)によりマルチコア並列性が制限される場合があります。
2. **ガベージコレクション(GC)によるレイテンシの揺らぎ**:
   Python ランタイムでは、GC により遅延が突発的に増えうる点が、System 1 に求める安定した応答時間の障害になりえます。Rust にはガベージコレクタがなく、GC に起因する揺らぎは構造上ありません。
3. **エッジ・エアギャップ環境への適合**:
   PyTorch や Python の依存関係を含まず、実行バイナリ、ONNX Runtime の共有ライブラリ、モデル成果物だけで起動できます。コンテナイメージのサイズは測っていません。モデルのファイル容量は 278.4 MiB(Tier 1)と 537.5 MiB(Tier 2)で、Tier 2 の常駐メモリの実測は約 0.9〜1.6GB です。
4. **判定の数理と安全弁のインプロセス統合**:
   温度付き softmax、Score の期待値、Noul のシグモイド、複合確信度、正規化自由エネルギーに基づく OOD 安全弁を、Rust の純粋関数として `sokuto-core` に持ちます。置換同変アテンション(SAB)はモデルのグラフの中にあり、配布モデルでは Tier 2 だけが持ちます。

### 2.2 責務分離の設計原則

これらの要求仕様と構造的制約から、sokuto では以下の設計原則を確立し、Python と Rust の役割を分離しました。

| 領域         | 採用技術                          | 主な責務と設計意図                                                                                                                                                                                                                   |
| :----------- | :-------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **学習境界** | Python, PyTorch, Hugging Face, uv | **表現学習と最適化の柔軟性**<br>・GPU クラスタを活用した大規模並列分散学習<br>・損失関数(CE, RPS, BCE を既定。LS, Focal, EMD, ASL などは任意)や RLCD 方策勾配の柔軟な実験<br>・自動微分とハイパーパラメータ探索                      |
| **推論境界** | Rust, ONNX Runtime (C API), Axum  | **低遅延と再現性**<br>・型安全かつメモリ安全な実装<br>・確率の計算関数は、呼び出し側のバッファに書き込む(関数内でヒープ確保しない)<br>・物理コア数に連動したスレッド数の算出<br>・単一バイナリと ONNX Runtime の共有ライブラリで動作 |

---

## 3. アーティファクト境界(契約仕様)

Python 側で学習・量子化されたモデルは、Python のコードに依存せず、次のファイルとして Rust ランタイムへ引き渡されます。
必須なのは `model.onnx` と `tokenizer.json` です。`calibration.json` は、無ければ温度 1.0 などの既定値で動作します。

### 3.1 ディレクトリ配置契約

```text
models/modernbert-310m-int8/   # Tier 2。Tier 1 は models/quantized/
├── model.onnx              # 動的 INT8 量子化済みの ONNX 計算グラフ
├── calibration.json        # 候補数バケット別の温度と、ゲーティング閾値 (任意)
├── tokenizer.json          # Hugging Face Tokenizers 互換のトークナイザー定義
└── config.json             # バックボーンの設定 (ランタイムは読まない)
```

### 3.2 各アーティファクトの役割

1. **`model.onnx`**:
   - バックボーン(ModernBERT)の重みを動的 INT8 量子化し、判定ヘッドの MatMul は FP32 のまま残した計算グラフ。
   - 判定ヘッドの構成は、配布モデルで違う。
     - Tier 2: SAB と、Choice 用の MLP ヘッド (スカラーのロジットを出す)。Score と Noul も、このヘッドで計算する。
     - Tier 1: SAB も、型ごとのヘッドも持たない。全プリミティブ共通の MLP 1 系統である。
   - 入力テンソル仕様: `input_ids`, `attention_mask`, `op_indices`。現行の学習コードで書き出したモデルは、質問の型の番号 `question_type` を加えた 4 テンソルを受け取る (契約 v2)。配布モデルは 3 テンソルで、契約 v1 である。
   - 出力テンソル仕様: `logits`。
2. **`calibration.json`**:
   - 各決定プリミティブの事後較正パラメータ。
   - 温度は、質問ごとの候補数 $K$ のバケット別に持つ。Choice は `2`、`3-5`、`6-10`、`11+`、Score は `2-5`、`6-10`、Noul は 1 つである。
   - `gating_thresholds` (任意): ゲーティングの閾値と、OOD 検知用のエネルギー温度 $T_{\text{energy}}$、自由エネルギー閾値 $\tau_{\text{energy}}$。配布モデルでは Tier 2 だけが持つ ($T_{\text{energy}}=0.15$、$\tau_{\text{energy}}=1.0$)。Tier 1 には無く、ランタイムの既定値 ($\tau_{\text{energy}}=-1.0$) と、バケットの温度が使われる。
3. **`tokenizer.json`**:
   - 追加の特殊トークン `[OP]`(Option marker)を含む語彙定義。配布モデルでは、語彙 102,400 個の後ろの ID 102400 に置く。
   - Rust 側の `tokenizers` クレートで読み込む。

---

## 4. Rust クレート構成とデータフロー

Rust ワークスペースは、責務に応じて以下の階層構造に分割されています。

```text
crates/
├── sokuto-core/      # 純粋なドメインロジック、型定義、決定数理モジュール
├── sokuto-pipeline/  # 推論の前後処理 (トークナイズ、系列長の補正、判定の算出と Gating)。ONNX Runtime に依存しない
├── sokuto-runtime/   # ONNX Runtime セッション管理、バッチ推論、DAG 実行
├── sokuto-server/    # Axum による HTTP API サーバー、入力ガードレール
├── sokuto-cli/       # `sokuto` コマンド (serve、benchmark、quantize、healthcheck、export-openapi)
└── sokuto-wasm/      # ブラウザ向けの前後処理の API (wasm-bindgen)。フォワードパスは含まず、入力ガードレールは持たない
```

### 4.1 推論パイプラインのデータフロー

1. **受信と正規化 ([`sokuto-server`](../../crates/sokuto-server))**:
   - HTTP リクエストを受信後、[`guardrail`](../../crates/sokuto-server/src/guardrails/mod.rs) が、上限の検査、サニタイズ、相対日時の正規化、Score 型の数字プレフィックスの剥離、Noul 型の疑問文の正規化を実行。
2. **トークナイズ ([`sokuto-pipeline`](../../crates/sokuto-pipeline))**:
   - 単一の State に対し複数の質問が含まれる場合、State のトークン列は 1 回だけ作り、各質問の分と連結して、質問ごとに 1 行のバッチテンソルを構築。
   - State を分けてエンコードし、中間特徴量をキャッシュするには、専用のモデル (`state_encoder.onnx` と `query_evaluator.onnx`) が要る。配布モデルには無いため、このキャッシュは働かない。
3. **ONNX セッション実行 ([`sokuto-runtime`](../../crates/sokuto-runtime))**:
   - ORT セッションプールから空いているセッションを取得し、バッチ全体の推論を実行。スレッド数は、指定が無ければ物理コア数とプール数から算出。
4. **プリミティブ解決と Gating 判定 ([`sokuto-core`](../../crates/sokuto-core))**:
   - [`math.rs`](../../crates/sokuto-core/src/math.rs) に定義された純粋関数により、ロジットから較正確率、Score の期待値、正規化自由エネルギー、複合確信度 $S_{\text{confidence}}$ を算出。
   - 3 系統(AutoExecute / ConfirmOrEscalate / Fallback)のルーティングを確定してレスポンスを生成。

---

## 5. 関連ドキュメント

- [プリミティブ数理仕様](./primitives.md): Choice / Score / Noul の数理的定義と損失設計
- [SAB と置換同変性](./attention-sab.md): 特殊トークン `[OP]` と、候補の提示順序の影響
- [不確実性 Gating](./gating.md): 複合確信度 $S_{\text{confidence}}$ と適応型エスカレーション
- [自由エネルギー OOD 安全弁](./ood-safety.md): ヘルムホルツ自由エネルギーと低温弁別温度
- [推論ランタイム設計](./runtime.md): ORT のスレッド数の算出、セッションプール、バッファの再利用、`mimalloc`
