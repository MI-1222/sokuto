# パフォーマンス最適化 & リソースチューニング

本ドキュメントでは、
`sokuto` を CPU 環境で稼働させるときの、スレッド数とセッションプールの設定、
およびメモリの見積もり方を解説します。

---

## 1. CPU コア & スレッド自動最適化

`sokuto` の推論コア (`sokuto-runtime`) は、
ONNX Runtime のスレッド数を、物理コア数とセッションプールの数から自動で決めます。OS のコンテキストスイッチやキャッシュの競合を減らす狙いですが、その効果は測っていません。

### 1.1 `auto_intra_threads` の数理と自動検出ロジック

ONNX Runtime には、演算子内部の並列化を担当する **Intra-op スレッド** と、独立した演算子間の並列化を担当する **Inter-op スレッド** が存在します。
`sokuto` では、単一シーケンス推論において演算子グラフの依存関係が線形（Transformer バックボーンの直列結合）であるため、
Inter-op の並列化の効果は小さいと見込み、`inter_threads = 1` かつ `parallel_execution = false` (Sequential 実行) に固定して、
CPU リソースを Intra-op スレッドに集中させています。Inter-op を有効にした場合との比較は、記録に残っていません。

物理コア数 $C_{\text{phys}}$ とセッションプール数 $P$ (`SOKUTO_POOL_SIZE`) が与えられたとき、
各セッションに割り当てられる Intra-op スレッド数 $T_{\text{intra}}$ は
以下の数理モデルで自動決定されます ([`crates/sokuto-runtime/src/engine/config.rs`](../../crates/sokuto-runtime/src/engine/config.rs))。

$$T_{\text{intra}} = \max\left(1, \min\left(M_{\text{cap}}, \left\lfloor \frac{C_{\text{phys}}}{P} \right\rfloor \right)\right)$$

ここで:

- $C_{\text{phys}}$: `num_cpus::get_physical()` により取得される物理コア数 (ハイパースレッディングによる論理コアではなく実コア)
- $P$: 同時実行可能な推論セッション数 (`SOKUTO_POOL_SIZE`、`sokuto serve` と `sokuto-server` の双方で既定値は `1`。Docker イメージは `2` を明示している)
- $M_{\text{cap}}$: 単一セッションあたりのスレッド上限キャップ値。サーバー (`sokuto serve`、`sokuto-server`) の自動算出では、Tier によらず `8` に固定している (`auto_intra_threads(pool_size, 8)`)。ライブラリとして使う場合の `SessionConfig::for_tier1()` は `4` を使う

```mermaid
flowchart TD
  Detect["物理コア数検出 （num_cpus::get_physical）"] --> Calc["各セッションのスレッド計算<br />floor（C_phys / pool_size）"]
  Calc --> Cap{"上限キャップ M_cap （8） を超えるか?"}
  Cap -- Yes --> SetCap["intra_threads = M_cap"]
  Cap -- No --> Min{"1 未満か?"}
  Min -- Yes --> SetOne["intra_threads = 1"]
  Min -- No --> SetVal["intra_threads = 計算値"]
  SetCap --> Apply["ONNX Runtime SessionOptions へ適用<br />（inter_threads = 1, parallel = false 固定）"]
  SetOne --> Apply
  SetVal --> Apply
```

`SOKUTO_INTRA_THREADS` を指定した場合は、その値をそのまま使い、自動算出と上限 $M_{\text{cap}}$ は適用しません。
Docker イメージ(`Dockerfile.cpu`、`Dockerfile.dist`)は `SOKUTO_INTRA_THREADS=2` を、同梱の Compose は CPU のサービスで `4`(Tier 1 のサービスは `2`)を指定しています(`sokuto-gpu` は指定していません)。コンテナで自動算出を使うには、この環境変数を外してください。

#### 計算例

- **4 物理コア (8 論理コア)、`SOKUTO_POOL_SIZE = 2` の場合**:
  $T_{\text{intra}} = \lfloor 4 / 2 \rfloor = 2$ スレッド / セッション
  合計で 4 物理コアに収まります。コア間の競合を避ける狙いで、その効果は測っていません。
- **8 物理コア (16 論理コア)、`SOKUTO_POOL_SIZE = 2` の場合**:
  $T_{\text{intra}} = \lfloor 8 / 2 \rfloor = 4$ スレッド / セッション
- **2 物理コア、`SOKUTO_POOL_SIZE = 4` の場合**:
  $T_{\text{intra}} = \max(1, \lfloor 2 / 4 \rfloor) = 1$ スレッド / セッション

---

## 2. セッションプール (`SOKUTO_POOL_SIZE`) の設計

ONNX Runtime の推論セッション (`Session`) は内部に実行時アロケータや中間バッファを保持するため、
スレッドセーフではありません。
`sokuto` では、推論エンジン内部でセッションをプール化 (`Vec<Mutex<Session>>`) して並行リクエストを安全に処理します。

```mermaid
flowchart LR
  Req1["リクエスト 1"] --> Pool["InferenceEngine （セッションプール: P=2）"]
  Req2["リクエスト 2"] --> Pool
  Req3["リクエスト 3"] --> Queue["待機キュー （指定セッション Mutex ロック待機）"]

  subgraph Sessions ["セッションプール"]
    S1["Session 1 （Thread=2）"]
    S2["Session 2 （Thread=2）"]
  end

  Pool -->|非ブロッキング try_lock 即時獲得| S1
  Pool -->|非ブロッキング try_lock 即時獲得| S2
```

### セッション獲得アルゴリズム

推論実行時 ([`crates/sokuto-runtime/src/engine/session.rs`](../../crates/sokuto-runtime/src/engine/session.rs)) では、
以下の 2 段階でセッションを獲得します:

1. **非ブロッキング空き探索 (`try_lock`)**:
   ラウンドロビン用カウンター `next_session_idx` を起点に、プール内のセッションを順次 `try_lock()` で走査し、ロックされていない空きセッションがあれば待機時間ゼロで即座に獲得します。
2. **ブロッキング待機へのフォールバック (`lock`)**:
   全セッションが推論中の場合は、起点のセッション Mutex をブロッキング待機し、先行リクエスト完了と同時に実行を開始します。

### プールサイズ選定のトレードオフ

- **プールサイズ大 (例: 4〜8)**:
  並行して処理できるリクエストが増えますが、セッションごとの内部バッファの分だけメモリが増えます。4 スレッドのセッションを 1 つから 2 つにすると、同時の要求に対する処理件数がほぼ 2 倍になり (Tier 2 で毎秒約 11 件から約 22 件)、メモリのピークの中央値が約 430〜600 MiB 増えました (第 3.1 節)。
- **プールサイズ小 (例: 1〜2)**:
  メモリの消費を抑えられます。1 つのリクエストに使えるスレッド数を、多く割り当てられます。

---

## 3. メモリの見積もり

メモリを見積もるときは、モデルの**ファイル容量**と、推論中の**常駐メモリ**を分けて考えてください。常駐メモリは、ファイル容量より大きくなります。

### 3.1 ファイル容量と実測の常駐メモリ

| モデル Tier       | パラメータ数 | モデルファイル (INT8)     | 実測の常駐メモリ                                                                              |
| :---------------- | :----------- | :------------------------ | :-------------------------------------------------------------------------------------------- |
| **Tier 1**        | 130M         | 291,956,556 B (278.4 MiB) | macOS で、ピークが約 1.5 GB (回によって約 1.1〜1.5 GB。プール 1、2,352 文字の State 1 問まで) |
| **Tier 2 (標準)** | 310M         | 563,632,511 B (537.5 MiB) | macOS で約 0.9〜1.6GB。ピークは短い入力で約 1.6GB、長い State で約 2.9〜3.3GB                 |

- 実測は、Apple M4 Pro の macOS で、Tier 2 の INT8 モデルを測った値です(`phys_footprint`)。表の「約 0.9〜1.6GB」は、起動後に推論を行った後の現在値で、周ごとに約 0.9GB と約 1.6GB の 2 つの値を取りました。ピークは、短い入力の後が約 1.6GB、長い State の後が約 2.9〜3.3GB です。長い State は 1,413 トークンまでです。測定の条件は [ベンチマーク](../benchmarks/index.md) を参照してください
- Tier 1 の値と、次のプールの比較は、2026-12-06 に同じ機械で測った物理フットプリントです。入力は短い発話と 2,352 文字の State で、測定の条件は [他の判定モデルとの比較](../benchmarks/comparison.md) の第 4.8 節にあります
- セッションのプールを 1 から 2 にすると (各セッション 4 スレッド)、ピークの中央値が約 430〜600 MiB (約 0.45〜0.63 GB) 増えました。Tier 1 で約 1.5 GB から約 2.0 GB、Tier 2 で約 1.7 GB から約 2.3 GB です。sokuto のピークは回によって分かれ、Tier 2・プール 2 は 6 回のうち 1 回で約 3.0 GB でした。プールを 3 以上にした場合は、測っていません
- 上の値は macOS のものです。Linux のコンテナの値は、次節にあります

### 3.2 Linux コンテナの実測と、長い入力の限界

推論中のメモリは、**State の長さ、1 回の要求の質問数、同時に処理する要求の数** で増えます。
サーバーが受け付ける範囲の入力でも、メモリが足りないとプロセスが強制終了され、処理中の要求はすべて失われます。

| 入力の段階                                 | Tier 1 のピーク | Tier 2 のピーク  |
| :----------------------------------------- | :-------------: | :--------------: |
| 起動直後                                   |   約 1.1 GiB    | 約 1.9〜2.0 GiB  |
| 短い入力 (290 トークンまで)、同時接続 1〜8 |   約 1.1 GiB    |    約 2.0 GiB    |
| 2,352 文字の State に 1 問、同時接続 1〜8  | 約 1.1〜1.4 GiB |    約 2.0 GiB    |
| 2,352 文字の State に 3 問、同時接続 2     |   約 2.1 GiB    |    約 3.0 GiB    |
| 2,352 文字の State に 8 問、同時接続 1〜2  | 約 2.3〜2.7 GiB | 約 4.2〜4.3 GiB  |
| 3,200 文字の State に 8 問、1 件ずつ       | 約 3.1〜3.8 GiB | 約 5.0〜5.1 GiB  |
| 3,200 文字の State に 8 問、同時接続 2     |   約 3.5 GiB    | 強制終了 (6 GiB) |
| 8,000 文字の State に 1 問                 |   約 4.2 GiB    |    約 5.7 GiB    |
| 8,000 文字の State に 3 問、同時接続 2     |    強制終了     |     強制終了     |

- 測定は 2026-12-08 に、Apple M4 Pro の Docker (Linux aarch64) で行いました。プールは 2 で、Tier 1 は 2 スレッドと CPU 2 個、Tier 2 は 4 スレッドと CPU 4 個です。値は cgroup の `memory.peak` (起動からの最大) です。実機の Linux と x86_64 では測っていません
- 長い State は、同じ文章を繰り返して作りました。2,352 文字は、Tier 2 のトークナイザーで 1,059 トークンです
- 最後の段階は、上限を 7 GiB にしても両 Tier が強制終了されました
- 質問は 16 問ずつまとめて計算するため、16 問までは、質問が多いほどメモリが増えます。16 問で長い State を送った場合は測っていません

サーバーの入力の上限 (State は 65,536 文字など) は、メモリ不足を防ぐ値ではありません。配布のサーバーでは、この上限を下げることもできません。
長い入力を扱う場合は、呼び出し側で State の長さ、1 回の質問数、同時に送る要求の数を抑えてください。

### 3.3 Docker におけるメモリ制限設定

コンテナ実行時にハードリミットを設定すると、予期せぬメモリリークや OOM Killer によるホスト全体の不安定化を防げます。
ただし、上限が実際の使用量より小さいと、コンテナが強制終了されます。

同梱の Compose の上限は、**Tier 1 が `4G`、Tier 2 が `6G`** です。前節の表の、3,200 文字の State に 8 問を付けた要求を 1 件ずつ送って耐えた値です。それより長い入力では強制終了される場合があります。Tier 2 は、この要求を 2 件同時に送っただけでも強制終了されます。
短い入力しか送らない環境では下げられ、長い入力を送る環境では引き上げる必要があります。上限は使用量の天井で、確保される量ではありません。

```bash
# Docker 実行時のメモリ上限設定の例 (スワップ無効化)
# Tier 2 の同梱の Compose と同じ上限。扱う入力の長さに合わせて決める
docker run -d \
  --name sokuto-production \
  --memory 6g \
  --memory-swap 6g \
  -p 3000:3000 \
  -e SOKUTO_POOL_SIZE=2 \
  -e SOKUTO_INTRA_THREADS=2 \
  -e SOKUTO_ALLOW_CONTRACT_V1=1 \
  -v $(pwd)/models/modernbert-310m-int8:/models/default:ro \
  sokuto:cpu
```

Kubernetes のマニフェストにおけるリソース定義例(値は例です):

```yaml
resources:
  requests:
    cpu: '2000m'
    memory: '2Gi'
  limits:
    cpu: '4000m'
    memory: '6Gi'
```

---

## 4. 環境別の設定の目安

`SOKUTO_POOL_SIZE` と `SOKUTO_INTRA_THREADS` の積が、物理コア数に収まるように決めます。次の組み合わせは、この規則による目安で、各組み合わせでの遅延とメモリは測っていません。

| vCPU | 用途・ワークロード                   | `SOKUTO_POOL_SIZE` | `SOKUTO_INTRA_THREADS` | モデル Tier の目安 (未測定)                                            |
| :--- | :----------------------------------- | :----------------- | :--------------------- | :--------------------------------------------------------------------- |
| 1    | エッジデバイス、軽量マイクロサービス | `1`                | `1`                    | Tier 1 (130M。正解率は Tier 2 より大きく低い。1 vCPU での動作は未確認) |
| 2    | Sidecar 構成、低遅延優先 API         | `1`                | `2`                    | Tier 2 (310M)                                                          |
| 4    | 標準的なスタンドアロン API           | `2`                | `2`                    | Tier 2 (310M)                                                          |
| 8    | 高スループットバッチ / 集約 API      | `4`                | `2`                    | Tier 2 (310M)                                                          |

メモリは、第 3 節の実測を踏まえて、扱う入力の長さと質問数に合わせて確保し、環境で測ってから確定してください。プールを 3 以上にした場合(8 vCPU の行)のメモリは、測っていません。

---

## 5. モニタリングとトラブルシューティング

### 5.1 メモリ使用状況の確認

```bash
# コンテナのリアルタイムリソース消費量確認
docker stats --no-stream sokuto-production

# ホスト環境でのプロセス RSS 確認
ps -o pid,user,%cpu,%mem,rss,vsz,command -p $(pgrep sokuto)
```

### 5.2 CPU 使用率が 100% に張り付く場合

`SOKUTO_POOL_SIZE` に対して `SOKUTO_INTRA_THREADS` の積が物理コア数を大幅に超過している可能性があります。
`SOKUTO_INTRA_THREADS` を未設定 (自動検出) に戻すか、明示的にコア数に合わせて調整してください。

---

## 6. 関連ドキュメント

- [Docker コンテナ運用ガイド](./docker.md): マルチステージビルドと Multi-Arch 配布イメージ
- [エアギャップ完全閉域網運用ガイド](./airgap.md): 自己完結型パッケージの作成と外部遮断検証
- [CI/CD パイプライン & リリース自動化](./cicd.md): GitHub Actions による自動リリース
