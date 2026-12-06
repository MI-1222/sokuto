# Rust 推論ランタイムの設計

`sokuto` の推論バックエンドは、
低遅延と小さいメモリフットプリントを目指して、
純粋な Rust(`crates/sokuto-runtime`)と ONNX Runtime C API をベースに構築されています。

配布モデルの実測は、短い入力の Choice(K=3)1 問で Tier 1 が約 13ms、Tier 2 が約 23ms(p50、トークナイズ + forward、Apple Silicon の Mac)です。
サーバー経由の Choice 1 問(K=8、約 160 トークン)の中央値は、Tier 1 で約 25〜30ms、Tier 2 で約 50〜60ms です(HTTP と JSON を含む)。
Python で動く `laya-multilingual` との処理量の比較では、Tier 2 は 1 件あたりの CPU 時間が約 1.6 倍で、メモリのピークは同程度でした([他の判定モデルとの比較](../benchmarks/comparison.md))。
メモリは、モデルのファイル容量が 278.4 MiB(Tier 1)と 537.5 MiB(Tier 2)で、Tier 2 の常駐メモリは macOS で約 0.9〜1.6GB です。
測定の条件は [ベンチマーク](../benchmarks/index.md) を参照してください。

本ドキュメントでは、
確率の計算でのバッファの再利用、
物理コア数に基づくスレッド数の算出、
および `mimalloc` によるアロケータの設定を解説します。

---

## 1. ランタイムの設計方針

API サーバーやエッジ推論基盤では、
**リクエストごとの細かな動的メモリ割り当て(Heap Allocation)と解放**、
および **CPU スレッド間のロック競合** が、遅延を増やす要因になりえます。

sokuto では、次の方針をとっています。

1. **確率の計算でのバッファの再利用**:
   ロジットから確率を求める関数(`softmax_into` など)は、呼び出し側が渡したバッファに結果を書き込み、関数の中ではヒープ領域を確保しません。
   一方、トークナイズ、入力テンソルの構築、応答(候補ごとの確率のマップなど)の組み立てでは、ヒープの確保が発生します。推論の経路全体で確保が無いわけではありません。
2. **物理コアを基準にしたスレッド数**:
   見かけの論理コア数ではなく、CPU の物理コア数を基準にスレッド数を算出します。
3. **Python ランタイムを持たない**:
   Python ランタイムや外部インタープリタに依存せず、実行バイナリと ONNX Runtime の共有ライブラリで起動します。

---

## 2. ORT (ONNX Runtime) のスレッド数とセッションプール

### 2.1 物理コアを基準にする理由

ディープラーニングの推論演算(行列積: GEMM や Softmax)は、
CPU のベクトル演算ユニット(AVX-512、AVX2、NEON)とキャッシュを多く使う、
典型的な **Compute-Bound** な処理です。

同時マルチスレッディング(SMT、Intel のハイパースレッディングなど)のある CPU で、論理コア数分のスレッドを起動すると、
同一の物理コア上の 2 つのスレッドが、同じ演算器とキャッシュを取り合います。
このため、sokuto は物理コア数を基準にします。

- SMT による性能の低下の大きさは、本プロジェクトでは測っていません
- Apple Silicon には SMT が無く、物理コア数と論理コア数は同じです(サーバー経由の測定に使った Apple M4 Pro は 12 コア)
- x86 の CPU での遅延は、測っていません

### 2.2 スレッド数の自動算出 (`auto_intra_threads`)

sokuto では、[`crates/sokuto-runtime/src/engine/config.rs`](../../crates/sokuto-runtime/src/engine/config.rs) において、物理コア数(`num_cpus::get_physical()`)とセッションプール数から `intra_threads` を算出します。
`--intra-threads`(環境変数 `SOKUTO_INTRA_THREADS`)を指定しない場合に使われ、上限の $\text{max\_cap}$ は 8 です。

$$\text{intra\_threads} = \max\left(1, \min\left(\text{max\_cap}, \left\lfloor \frac{\text{physical\_cores}}{\text{pool\_size}} \right\rfloor \right)\right)$$

```rust
// 物理コアに基づくスレッド数算出ロジック
pub fn auto_intra_threads(pool_size: usize, max_cap: usize) -> usize {
    let physical = num_cpus::get_physical().max(1);
    let pool = pool_size.max(1);
    let per_session = physical / pool;
    per_session.clamp(1, max_cap)
}
```

例えば 8 物理コア(16 論理コア)の環境で `pool_size = 2` の場合、
セッションごとに 4 スレッドが割り当てられます。

### 2.3 セッションプール

[`InferenceEngine`](../../crates/sokuto-runtime/src/engine/session.rs) は、
複数の ORT セッションを `Vec<Mutex<Session>>` としてプール保持します(既定のプール数は 1)。

セッションを取得するときは、アトミックカウンター(`AtomicUsize`)によるラウンドロビンで開始位置を決め、
空いているセッションを `try_lock` で順に探します。
すべて使用中の場合は、開始位置のセッションが空くまで待ちます。

---

## 3. バッファの再利用と `BatchScratchpad`

### 3.1 確率の計算のバッファ

ロジットのパースや確率分布の算出で、
質問ごとに `Vec::new()` や `vec![]` を呼び出すと、確保と解放が繰り返されます。

sokuto では、
[`BatchScratchpad`](../../crates/sokuto-runtime/src/engine/batch.rs) 構造体に、作業用のバッファをまとめています。

```rust
pub struct BatchScratchpad {
    /// 平坦化生ロジット書き込み用バッファ ([batch_size * num_options])
    pub flat_logits: Vec<f64>,
    /// ソフトマックス確率分布算出用作業バッファ ([max_options_per_q])
    pub probs_buf: Vec<f64>,
}
```

- サーバーは、リクエストごとに新しい `BatchScratchpad` を作り、そのリクエストの中の質問とマイクロバッチの間で使い回します。リクエストをまたいだ再利用は、していません
- 呼び出し側から `BatchScratchpad` を渡すと、リクエストをまたいで使い回せます。`sokuto benchmark` の Scratchpad のシナリオは、この使い方です
- 使い回しによる速度の差は、条件をそろえて測っていません

### 3.2 出力バッファへの Softmax 算出 (`softmax_into`)

確率計算を行う [`crates/sokuto-core/src/math.rs`](../../crates/sokuto-core/src/math.rs) の `softmax_into` は、
ヒープ割り当てを行わず、事前確保されたスライスへ直接結果を書き込みます。

```mermaid
flowchart TD
  In["入力: logits [K], out [K], tau"] --> MaxFind["Pass 1: 最大値 z_max 探索<br/>（NaN / Inf 同時検出）"]
  MaxFind --> ExpSum["Pass 2: 指数計算 ＆ 累積和<br/>exp（（z_i - z_max） / tau_eff）"]
  ExpSum --> Div["Pass 3: 分母除算 & out バッファ直接書き込み<br/>clamp（0.0, 1.0）"]
  Div --> Ret["完了 （関数内のアロケーション 0 回）"]
```

候補数 $K$ は最大 255 で、3 回の走査はどれも短い連続した配列に対するものです。

---

## 4. グローバルアロケータ `mimalloc`

### 4.1 標準アロケータ(glibc / macOS malloc)の課題

標準の C ライブラリが提供するメモリアロケータは、高並行な Web サーバー環境において、次の点が課題になりえます。

1. **マルチスレッドアロケーションでのロック競合**: スレッド間で共有アリーナを保護するためのロック待機が発生しうる。
2. **メモリの断片化(Heap Fragmentation)**: 長時間運用時にメモリが OS へ返却されず、常駐メモリ(RSS)が増え続けうる。

### 4.2 mimalloc の採用

sokuto のサーバー([`sokuto-server`](../../crates/sokuto-server/src/main.rs))および CLI([`sokuto-cli`](../../crates/sokuto-cli/src/main.rs))では、
高並行向けのメモリアロケータ **`mimalloc`** をグローバルアロケータとして登録しています。

```rust
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;
```

標準のアロケータと比べた効果(スループット、長時間運用での RSS の推移)は、測っていません。
