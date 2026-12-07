# クイックスタートガイド

このチュートリアルでは、**本リポジトリを clone して Docker Compose を用いて** `sokuto` の推論サーバーを立ち上げ、
3つの決定プリミティブ(Choice, Score, Noul)を一括実行するリクエストを送信して結果を受け取るまでの手順を解説します。

> [!TIP]
> **Docker を使わずに試したい場合**
>
> Docker やソースコードの clone を行わずにネイティブバイナリで即座に動かしたい場合は、[インストールガイド: 方法 1 (スタンドアロンバイナリ)](installation.md#1-方法-1-スタンドアロンバイナリによる導入推奨最も手軽dockerclone不要) をご利用ください。

```mermaid
sequenceDiagram
  autonumber
  actor User as 開発者 (cURL / クライアント)
  participant Docker as sokuto-cpu (ポート 3000)
  participant Engine as ONNX Runtime (CPU)

  User->>Docker: 1. ヘルスチェック (GET /ready)
  Docker-->>User: {"status":"ready"}

  Note over User,Docker: 2. 複合判定リクエスト送信 (POST /v1/systemone)
  User->>Docker: State: 顧客の解約懸念メール<br/>Q1: 部署分類 (Choice)<br/>Q2: 緊急度 (Score)<br/>Q3: 解約リスク (Noul)

  Docker->>Engine: 単一フォワードパス推論（3 問を 1 回のバッチ推論で評価）
  Engine-->>Docker: テンソル出力 ＆ 幾何デシジョン解決

  Docker-->>User: 3. 型安全な JSON 判定結果返却
  Note over User: output_tokens は 0（文章を生成しない）
```

---

## 前提条件

以下の環境がインストールされていることを確認してください。

- **Docker** および **Docker Compose**(Docker Desktop, OrbStack, または Linux Docker Engine)
- **curl**
- インターネット接続(リポジトリとモデルの取得、コンテナイメージのビルドで使用)
  - 初回の `docker compose up` は、イメージをソースからビルドします。ベースイメージ、OS のパッケージ、Rust のツールチェーン、crate、ONNX Runtime などをダウンロードします

---

## ステップ 1: リポジトリのクローンと移動

本リポジトリをローカル環境へクローンし、プロジェクトルートへ移動します。

```bash
git clone https://github.com/MI-1222/sokuto.git
cd sokuto
```

---

## ステップ 2: モデル成果物のダウンロード

リポジトリルートで付属のダウンロードスクリプトを実行し、標準の **Tier 2(310M-INT8)** モデル成果物を取得します。

```bash
# 標準の Tier 2 モデル(合計 約 540 MiB)を自動ダウンロード
./scripts/download_models.sh tier2
```

> [!NOTE]
> スクリプトは Hugging Face Hub(`MI-1222/sokuto-ja-310m-int8`)から `model.onnx`, `tokenizer.json`, `tokenizer_config.json`, `config.json`, `calibration.json`, `quantize_metadata.json` を `models/modernbert-310m-int8/` ディレクトリに自動配置します。
> `hf` または `huggingface-cli` コマンドがある環境では、リポジトリの全ファイルを取得するため、`README.md` なども置かれます。

---

## ステップ 3: Docker Compose による起動

ダウンロードしたモデルをマウントして、推論コンテナをバックグラウンドで起動します。

```bash
# コンテナのビルドと起動(ポート 3000)
docker compose up -d sokuto-cpu
```

> [!NOTE]
> 配布モデルは旧構成(契約 v1)のため、`docker-compose.yml` は互換フラグを環境変数 `SOKUTO_ALLOW_CONTRACT_V1=1` で指定しています。
> 詳細は [インストールガイド](installation.md#配布モデルと互換フラグ) を参照してください。

コンテナログを確認して、モデルのロード完了とサーバー起動を確認します。

```bash
docker compose logs -f sokuto-cpu
```

次のようなログ(抜粋)が出力されれば起動成功です。
配布モデルには、State を分けてエンコードするためのファイルが無いので、`デュアルセッションモデル ... 存在しない` の警告は正常です。

```text
INFO sokuto_cli::commands::serve: sokuto サーバーを起動します (モデル: /models/default, アドレス: 0.0.0.0:3000, セッションプール数: 2)...
WARN sokuto_runtime::engine::session: 互換フラグにより、契約 v1 (旧構成) のモデルを読み込みます。
INFO sokuto_server::bootstrap: 事後較正パラメータを読み込み中: /models/default/calibration.json
WARN sokuto_server::state: デュアルセッションモデル (state_encoder.onnx / query_evaluator.onnx) が '/models/default' に存在しないため、単一モデルフォールバックモードで起動します（State 中間特徴量キャッシュは無効化されます）。
INFO sokuto_server: HTTP サーバーを起動します (アドレス: http://0.0.0.0:3000)...
INFO sokuto_server: Swagger UI: http://0.0.0.0:3000/swagger-ui
INFO sokuto_server: OpenAPI JSON: http://0.0.0.0:3000/api-docs/openapi.json
INFO sokuto_server: メトリクス: http://0.0.0.0:3000/metrics
INFO sokuto_server: ヘルスチェック: http://0.0.0.0:3000/health, http://0.0.0.0:3000/ready
```

---

## ステップ 4: ヘルスチェックの確認

`/ready` エンドポイントを叩き、推論プールがリクエストを受付可能な状態にあるか確認します。

```bash
curl -s http://localhost:3000/ready
```

**期待されるレスポンス**:

```json
{
  "status": "ready"
}
```

---

## ステップ 5: 初めての推論リクエスト送信

カスタマーサポートに届いた 1 件の問い合わせ文章(State)に対して、以下の 3 つの判断を**1 回のバッチ推論で同時に**下すリクエストを送信します。

1. **部署ルーティング(Choice)**: `billing`(請求)、`tech_support`(技術)、`general`(一般)のどこに割り振るべきか？
2. **緊急度評価(Score)**: 5 段階(軽微 〜 最重要・事業停止)のどの深刻度か？ 応答の段階は 0 から数えます(0〜4)。
3. **解約リスク有無(Noul)**: ユーザーはサービス解約を検討しているか？(真偽確率)

> [!NOTE]
> 3 つ目の Noul は、形式を示すための例です。現在の配布モデルの Noul は、質問の向きを十分に読めていません。業務で真偽を判定する場合は、肯定と否定の条件を説明文に書いた 2 択の Choice を推奨します(Noul より向きを区別できると期待していますが、正解率は測っていません)。
> 2 つ目の Score も、配布の Tier 2 では細かい段階の区別が弱く、JSTS の平均絶対誤差は約 1.17 です(常に平均を返すと約 1.26)。

以下の cURL コマンドを実行します(質問種別は `"type"` フィールドで指定します)。

```bash
curl -X POST http://localhost:3000/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "state": "先週からシステムに全くログインできず、月末の締め作業が完全に止まっていて大変困っています。このまま復旧しないなら他社システムへの乗り換えと解約を検討せざるを得ません。早急に調査と返答をお願いします。",
    "questions": {
      "department": {
        "type": "choice",
        "instructions": "問い合わせ内容を担当する最も適切な部署を選択してください。",
        "criteria": {
          "tech_support": "システム障害、ログイン不能、不具合調査",
          "billing": "請求書発行、プラン変更、決済トラブル",
          "general": "一般的な使い方、製品仕様に関する問い合わせ"
        }
      },
      "urgency": {
        "type": "score",
        "instructions": "顧客の業務影響度に基づく緊急度を 1〜5 で評価してください。",
        "criteria": [
          "影響なし・軽微な質問",
          "一部機能の制限・回避策あり",
          "通常業務に支障が出ている",
          "主要業務が停止・期限が迫っている",
          "全社停止・事業継続に関わる致命的障害"
        ]
      },
      "churn_risk": {
        "type": "noul",
        "instructions": "この顧客は、契約の解除や他社への乗り換えを検討している。"
      }
    }
  }'
```

---

## ステップ 6: レスポンスの読み解き

次のような構造化 JSON レスポンスが返却されます。
値は一例で、配布の Tier 2 モデルに、基準時刻を `2026-12-08T00:00:00Z` に固定して送って取得したものです(macOS の Apple Silicon で、ソースからビルドしたサーバー)。モデル、版、実行環境によって変わります。また、既定ではサーバーが State の末尾に基準時刻を付けるため、同じリクエストでも、実行した時刻によって値が変わることがあります([基準時刻の設定](../api/guardrails.md#基準時刻の設定))。

> [!WARNING]
> 下の例の値は、macOS で直接実行して取得したものです。このページの手順のように Docker (Linux のコンテナ) で動かすと、値が大きく違うことがあります。
> Apple Silicon の Docker では、同じリクエストの `churn_risk` の `noul` が約 0.59 (下の例は約 0.08)、`department` の `confidence` が約 0.58 (下の例は約 0.72) でした ([CPU の環境による INT8 の結果の差](../benchmarks/quantization-parity.md#4-cpu-の環境による-int8-の結果の差))。

```json
{
  "model": "sokuto",
  "answers": {
    "department": {
      "type": "choice",
      "choice": "tech_support",
      "probabilities": {
        "tech_support": 0.9478798245152796,
        "billing": 0.02417032458324082,
        "general": 0.027949850901479653
      },
      "confidence": 0.7183774057059652
    },
    "urgency": {
      "type": "score",
      "score": 2.5439952084027206,
      "legend": {
        "0": "影響なし・軽微な質問",
        "1": "一部機能の制限・回避策あり",
        "2": "通常業務に支障が出ている",
        "3": "主要業務が停止・期限が迫っている",
        "4": "全社停止・事業継続に関わる致命的障害"
      },
      "probabilities": {
        "0": 0.06997705480783914,
        "1": 0.07317356098371962,
        "2": 0.4262670354900312,
        "3": 0.10404181843470152,
        "4": 0.3265405302837085
      },
      "confidence": 0.633161266745127
    },
    "churn_risk": {
      "type": "noul",
      "noul": 0.0826408712544694
    }
  },
  "usage": {
    "input_tokens": 244,
    "output_tokens": 0
  }
}
```

### 結果の注目ポイント

- **型の一致**:
  - `department`: `choice` フィールドに決定された文字列キー `tech_support`(確率 94.8%)が格納されます。`confidence`(0.718)は、確率分布の正規化エントロピーとトップマージンから求める複合確信度で、首位の確率(0.948)より小さくなります。
  - `urgency`: `score` フィールドに、段階の添字を 0 から数えた加重平均値 `2.5439952084027206` が格納されます(値域は 0〜4)。`legend` に、評価段階の添字(`"0"`, `"1"`, ...)から各評価基準の説明文への対応が、`probabilities` に同じ添字をキーとした確率分布が返却されます。確率は、添字 2(通常業務に支障が出ている)に 42.6%、添字 4(全社停止・致命的障害)に 32.7% と、2 つの段階に分かれています。`score` は加重平均なので、確率が最大の段階の添字とは一致しないことがあります。
  - `churn_risk`: `noul` フィールドに言明が真である確率 `0.0826408712544694` が直接返却されます。Noul の回答の本体は、`noul` だけです。
    この State は解約の検討を明記していますが、値は約 0.08 で、0.5 を大きく下回っています。この質問は、形式を示すための例です。現在の配布モデルの Noul は質問の向きを十分に読めていないため([プリミティブの数理仕様](../architecture/primitives.md#43-配布モデルでの実測) の「配布モデルでの実測」)、業務で真偽を判定する場合は、2 択の Choice を推奨します。
- **ゲーティングの情報**:
  確信度ゲーティングは既定で有効です。実際の応答では、各回答に `gating`(`route`、`confidence`、`margin`、`entropy`、`energy`、`is_ood`、`reason` など)が付き、応答全体に `routing`(集約)が付きます。上の例では省略しています。詳細は [不確実性 Gating](../architecture/gating.md) を参照してください。
- **ゼロ生成トークン(`output_tokens: 0`)**:
  入力トークン数 `input_tokens: 244` に対し、テキスト生成を行わないため `output_tokens` は 0 であり、文章生成に由来する JSON の構文崩れや Markdown の混入は起きません。
- **遅延**:
  3 つの質問を 1 回のバッチ推論で評価します。遅延は、質問の数と State の長さに応じて増えます。サーバー経由の測定は [レイテンシ・スループット](../benchmarks/latency-throughput.md) を参照してください。
  - ベンチマークの約 23ms(Tier 2)は、短い State に対する 1 問を、サーバーを介さずに測った値で、このリクエストとは条件が異なります。

---

## 発展: All-in-One コンテナによる自己完結起動

モデル成果物を外部ボリュームとしてマウントせず、コンテナイメージ内部にベイクした「単一コンテナ配布型(All-in-One)」として起動することも可能です。

```bash
# モデルをイメージ内に内包してビルド＆起動
docker compose --profile allinone up -d --build sokuto-allinone

# 起動確認 (ポート 3002)
curl -s http://localhost:3002/ready
```

この方式は、外部ファイルストレージへの依存がないため、Kubernetes や AWS ECS などのコンテナ実行基盤へのデプロイに適しています。

---

## 関連ドキュメント(さらに詳しい環境構築や API 仕様)

- **本番インストールとバイナリビルド**: [インストール詳細ガイド](installation.md)
- **API の全スキーマ・エラー定義**: [API リファレンス概要](../api/index.md)
- **OOD 検知と入力ガードレールの仕組み**: [入力ガードレール解説](../api/guardrails.md)
