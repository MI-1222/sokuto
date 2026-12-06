# 運用監視と Prometheus メトリクス仕様

`sokuto` は、本番コンテナ環境やマイクロサービス基盤における安定運用のために、
ヘルスチェック(Liveness)、準備状態監視(Readiness)、および Prometheus 形式のパフォーマンスメトリクス出力を標準提供しています。

本ドキュメントでは、各運用監視エンドポイントの仕様、メトリクス項目の一覧、および最小限のインフラ設定例を解説します。

---

## 1. 運用監視エンドポイント一覧

| エンドポイント | メソッド | 用途                                            | 成功時ステータス |
| :------------- | :------: | :---------------------------------------------- | :--------------: |
| `/health`      |  `GET`   | プロセスのヘルスチェック(Liveness Probe)        |     `200 OK`     |
| `/ready`       |  `GET`   | 推論エンジンの準備完了状態監視(Readiness Probe) |     `200 OK`     |
| `/metrics`     |  `GET`   | Prometheus 形式のメトリクスエクスポート         |     `200 OK`     |

---

## 2. ヘルスチェック仕様

### 1. Liveness Probe (`GET /health`)

サーバープロセスが生存し、HTTP イベントループがリクエストを受け付け可能かを即座に返却します。

- **リクエスト**: `GET /health`
- **レスポンス**: `200 OK` (`Content-Type: application/json`)

```bash
curl -i http://localhost:3000/health
```

```json
{
  "status": "ok"
}
```

---

### 2. Readiness Probe (`GET /ready`)

推論セッションのプールとトークナイザーが使える状態にあるかを検証します。

サーバーは、モデルのロードを終えてからポートを開きます。ロード中は、`/ready` が 503 を返すのではなく、接続を受け付けません(接続拒否)。起動の待機には、`sokuto healthcheck` の再試行や、コンテナのヘルスチェックの `start_period` を使ってください。

- **リクエスト**: `GET /ready`
- **ステータスコード**:
  - `200 OK`: 推論セッションのプールが空でなく、トークナイザーの最大系列長が 0 より大きい。推論トラフィックの受付可能。
  - `503 Service Unavailable`: 上の条件を満たさない。

#### 準備完了時 (`200 OK`)

```bash
curl -i http://localhost:3000/ready
```

```json
{
  "status": "ready"
}
```

#### 未準備時 (`503 Service Unavailable`)

```json
{
  "status": "not_ready"
}
```

---

### 3. CLI によるヘルスチェック確認

最小コンテナ環境など `curl` が存在しない環境向けに、スタンドアロン CLI サブコマンド `sokuto healthcheck` が提供されています。内部で軽量な HTTP/1.1 ソケット通信を行い、ステータスコードが 2xx(200〜299)であれば成功とします。

#### コマンド構文とオプション

| オプション                      | 短縮 | 環境変数                 | デフォルト値                  | 説明                                       |
| :------------------------------ | :--: | :----------------------- | :---------------------------- | :----------------------------------------- |
| `--url <URL>`                   | `-u` | `SOKUTO_HEALTHCHECK_URL` | `http://127.0.0.1:3000/ready` | 監視対象 URL (Readiness または Liveness)。 |
| `--timeout-secs <TIMEOUT_SECS>` | `-t` | なし                     | `3`                           | 接続および応答タイムアウト秒数。           |

#### 実行例

```bash
# デフォルト (http://127.0.0.1:3000/ready) を確認
sokuto healthcheck

# Liveness Probe を確認
sokuto healthcheck -u http://127.0.0.1:3000/health

# 別ホストおよびタイムアウトを指定
sokuto healthcheck -u http://10.0.0.5:8080/ready -t 5
```

---

## 3. Prometheus メトリクス仕様 (`GET /metrics`)

`sokuto` は、`metrics-exporter-prometheus` を通じて OpenMetrics / Prometheus 標準テキスト形式で統計情報を公開します。

- **リクエスト**: `GET /metrics`
- **レスポンス**: `200 OK` (`Content-Type: text/plain; version=0.0.4; charset=utf-8`)

### メトリクス名一覧

| メトリクス名                            |  種別   | ラベル               | 説明                                                                                                                                                                                                                                                                                            |
| :-------------------------------------- | :-----: | :------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sokuto_requests_total`                 | Counter | `endpoint`, `status` | HTTP リクエストの処理完了総数。全ルート・全ステータスを記録し、ボディ上限超過(413)や JSON 不正(400/415/422)も含む。未定義パスは `endpoint="unmatched"` に集約する。                                                                                                                             |
| `sokuto_http_duration_seconds`          | Summary | `endpoint`           | HTTP リクエストの受付からレスポンス返却までの所要時間(秒)。400/413 等のエラーも対象。レスポンスのボディの送出完了までは含まない。                                                                                                                                                               |
| `sokuto_inference_duration_seconds`     | Summary | なし                 | `POST /v1/systemone` と `POST /v1/systemone/state-batch` の推論処理の所要時間(秒)。トークナイズ、ONNX の forward、後処理ガードレール、ゲーティングの集約、トークン数の集計を含む。ONNX 単体の時間ではない。前処理ガードレールと JSON のパースは含まない。DAG の実行は別のメトリクスに記録する。 |
| `sokuto_batch_size`                     | Summary | なし                 | 1 リクエストあたりに処理された質問(Question)の件数。                                                                                                                                                                                                                                            |
| `sokuto_question_type_total`            | Counter | `type`               | 質問プリミティブ別(`choice`, `score`, `noul`)の処理回数。前処理ガードレールを通過した質問を、推論の前に数える。                                                                                                                                                                                 |
| `sokuto_confidence_score`               | Summary | なし                 | 回答ごとの実効確信度(0.0 〜 1.0)の分布。Choice は複合確信度、Score は正規化分散確信度、Noul は $\|2P(\text{true}) - 1\|$。                                                                                                                                                                      |
| `sokuto_gating_routes_total`            | Counter | `route`, `type`      | ゲーティング判定ルート(`auto_execute`, `confirm_or_escalate`, `fallback`)と質問の種類(`choice`, `score`, `noul`)別の件数。ゲーティングが有効なときだけ増える。                                                                                                                                  |
| `sokuto_dag_execution_duration_seconds` | Summary | `status`             | `POST /v1/systemone/dag` の DAG 全体の実行時間(秒)。`status` は `completed` または `escalated`。                                                                                                                                                                                                |
| `sokuto_dag_node_duration_seconds`      | Summary | `node_type`          | DAG のノードごとの実行時間(秒)。`node_type` は `inference`, `branch`, `parallel`, `escalate`。                                                                                                                                                                                                  |
| `sokuto_dag_node_executions_total`      | Counter | `node_type`          | DAG のノードの実行回数。`node_type` の値は、`sokuto_dag_node_duration_seconds` と同じ。                                                                                                                                                                                                         |
| `sokuto_hierarchical_soft_beam_total`   | Counter | なし                 | 粗密ルーティングで、Soft-Beam(上位 2 つの大分類のマージによる救済)が発動した回数。階層マッピングを使う構成でだけ増える。                                                                                                                                                                        |
| `sokuto_hierarchical_early_exit_total`  | Counter | なし                 | 粗密ルーティングで、大分類だけで確定する Early-Exit が発動した回数。階層マッピングを使う構成でだけ増える。                                                                                                                                                                                      |

- `dag_id` や `node_id` は、クライアントが任意の文字列を指定できるため、ラベルに使いません。時系列の数が際限なく増えるのを防ぐためです。
- `endpoint` ラベルには、ルートの定義のパターンを使います。未定義パスへのアクセスは `unmatched` にまとめます。
- 起動直後から、`sokuto_requests_total{endpoint="/v1/systemone",status="200"}` と各質問の種類の `sokuto_question_type_total` などは、値 0 で出力します。

---

### Prometheus 出力サンプル

形式を示す例です。数値は、実測ではなく、メトリクスどうしの関係が成り立つように作っています(`sokuto_question_type_total` の合計が `sokuto_batch_size_sum` と `sokuto_confidence_score_count` に等しい、など)。
推論時間(`sokuto_inference_duration_seconds` の p50 の 0.018420 秒など)も作った値で、配布モデルの実測ではありません。配布の Tier 2 の遅延は、[レイテンシ・スループット](../benchmarks/latency-throughput.md) を参照してください。
`sokuto_gating_routes_total` の比率(choice の約 95% が `auto_execute`)も作った値です。配布の Tier 2 の診断用評価(Banking77-ja、K=8、770 問)では、`auto_execute` は 32 件(約 4.2%)でした([Gating](../architecture/gating.md) の「実測の状況」)。ルートの比率は正解率ではなく、`auto_execute` の正解率は測っていません。

```text
# TYPE sokuto_question_type_total counter
sokuto_question_type_total{type="choice"} 1240
sokuto_question_type_total{type="score"} 680
sokuto_question_type_total{type="noul"} 390

# TYPE sokuto_requests_total counter
sokuto_requests_total{endpoint="/v1/systemone",status="200"} 1542

# TYPE sokuto_batch_size summary
sokuto_batch_size{quantile="0"} 1
sokuto_batch_size{quantile="0.5"} 1
sokuto_batch_size{quantile="0.9"} 4
sokuto_batch_size{quantile="0.95"} 8
sokuto_batch_size{quantile="0.99"} 16
sokuto_batch_size{quantile="0.999"} 32
sokuto_batch_size{quantile="1"} 32
sokuto_batch_size_sum 2310
sokuto_batch_size_count 1542

# TYPE sokuto_inference_duration_seconds summary
sokuto_inference_duration_seconds{quantile="0"} 0.012540
sokuto_inference_duration_seconds{quantile="0.5"} 0.018420
sokuto_inference_duration_seconds{quantile="0.9"} 0.024150
sokuto_inference_duration_seconds{quantile="0.95"} 0.028910
sokuto_inference_duration_seconds{quantile="0.99"} 0.035400
sokuto_inference_duration_seconds{quantile="0.999"} 0.048200
sokuto_inference_duration_seconds{quantile="1"} 0.052100
sokuto_inference_duration_seconds_sum 28.403
sokuto_inference_duration_seconds_count 1542

# TYPE sokuto_confidence_score summary
sokuto_confidence_score{quantile="0"} 0.1250
sokuto_confidence_score{quantile="0.5"} 0.8420
sokuto_confidence_score{quantile="0.9"} 0.9650
sokuto_confidence_score{quantile="0.95"} 0.9820
sokuto_confidence_score{quantile="0.99"} 0.9950
sokuto_confidence_score{quantile="0.999"} 0.9990
sokuto_confidence_score{quantile="1"} 1.0000
sokuto_confidence_score_sum 1945.312
sokuto_confidence_score_count 2310

# TYPE sokuto_http_duration_seconds summary
sokuto_http_duration_seconds{endpoint="/v1/systemone",quantile="0"} 0.015210
sokuto_http_duration_seconds{endpoint="/v1/systemone",quantile="0.5"} 0.021850
sokuto_http_duration_seconds{endpoint="/v1/systemone",quantile="0.9"} 0.028520
sokuto_http_duration_seconds{endpoint="/v1/systemone",quantile="0.95"} 0.033400
sokuto_http_duration_seconds{endpoint="/v1/systemone",quantile="0.99"} 0.041800
sokuto_http_duration_seconds{endpoint="/v1/systemone",quantile="0.999"} 0.055100
sokuto_http_duration_seconds{endpoint="/v1/systemone",quantile="1"} 0.061500
sokuto_http_duration_seconds_sum{endpoint="/v1/systemone"} 33.701
sokuto_http_duration_seconds_count{endpoint="/v1/systemone"} 1542

# TYPE sokuto_gating_routes_total counter
sokuto_gating_routes_total{route="auto_execute",type="choice"} 1180
sokuto_gating_routes_total{route="confirm_or_escalate",type="choice"} 45
sokuto_gating_routes_total{route="fallback",type="choice"} 15
sokuto_gating_routes_total{route="auto_execute",type="score"} 560
sokuto_gating_routes_total{route="confirm_or_escalate",type="score"} 90
sokuto_gating_routes_total{route="fallback",type="score"} 30
sokuto_gating_routes_total{route="auto_execute",type="noul"} 350
sokuto_gating_routes_total{route="confirm_or_escalate",type="noul"} 30
sokuto_gating_routes_total{route="fallback",type="noul"} 10
```

DAG と粗密ルーティングのメトリクスは、サンプルから省いています。

---

## 4. 最小限のインフラ設定例

### Kubernetes Pod プローブ設定

Kubernetes で運用する際は、以下の通り Liveness と Readiness を設定します。

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: sokuto-inference
spec:
  containers:
    - name: sokuto
      image: sokuto:latest
      ports:
        - containerPort: 3000
      livenessProbe:
        httpGet:
          path: /health
          port: 3000
        initialDelaySeconds: 2
        periodSeconds: 10
      readinessProbe:
        httpGet:
          path: /ready
          port: 3000
        initialDelaySeconds: 5
        periodSeconds: 5
```

### Docker Compose ヘルスチェック設定

```yaml
services:
  sokuto:
    image: sokuto:latest
    ports:
      - '3000:3000'
    healthcheck:
      test: ['CMD', 'sokuto', 'healthcheck']
      interval: 10s
      timeout: 3s
      retries: 3
      start_period: 5s
```
