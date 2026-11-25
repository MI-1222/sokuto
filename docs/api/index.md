# sokuto API 共通仕様

本ドキュメントでは、HTTP API の基本仕様、通信プロトコル、エンドポイント一覧、エラーハンドリング規約、および OpenAPI 定義の取得方法について解説します。

---

## 1. 基本通信仕様

| 項目                     | 仕様                                                                |
| :----------------------- | :------------------------------------------------------------------ |
| **ベース URL**           | `http://<host>:<port>`(デフォルト: `http://localhost:3000`)         |
| **通信プロトコル**       | HTTP/1.1                                                            |
| **データフォーマット**   | JSON (`Content-Type: application/json; charset=utf-8`)              |
| **文字エンコーディング** | UTF-8                                                               |
| **認証方式**             | 認証なし(プライベート VPC またはリバースプロキシ配下での運用を前提) |
| **CORS**                 | 全オリジン許可(Permissive)                                          |
| **リクエスト上限**       | 最大 10MB(`DefaultBodyLimit`)                                       |

---

## 2. Jev 互換性とインターフェース特性

`sokuto` の `POST /v1/systemone` は、TypeSafe AI の Jev (確認時点の最新は `jev-1.14.0`) のクラウド API を参考に、主要なフィールドの名前と意味を揃えています。
完全なスキーマ互換ではないため、Jev 向けに書かれたクライアントをそのまま接続する場合は、次の差分を確認してください。

Cloudflare Workers AI の Clef(`@cf/cloudflare/clef`、`clef-flash`)も同じ System One 形式のスキーマを採っています。
Clef の公開スキーマと比べた結果、次の「互換している点」は Clef とも共通です。Clef との差分は「Clef との差分」にまとめています。
いずれも入出力スキーマの比較であり、Jev や Clef 向けの実際のクライアントでの接続は確認していません。

一般的なチャット補完 API とは異なり、文章生成(テキストトークンの逐次出力)を行わず、
単一のフォワードパスで型付き決定を導出するため、
すべての推論レスポンスにおいて **`usage.output_tokens` は常に 0** となります。

### 互換している点

- 質問の種類 `choice`、`score`、`noul` の名前と意味
- Choice の候補数の上限(255 個)と、Score の段階数の上限(10 段階)
- Score の期待値が 0 起点であること
- レスポンスの `type`、`model`、`usage`(`input_tokens` / `output_tokens`)、`confidence`、`probabilities`、Score の `legend`
- `instructions` と Choice の説明文に、文字列のほかオブジェクトと配列を指定できること
- Choice の説明文を省略(`null` または空文字)できること。省略した候補は識別子だけで解釈されるため、説明文がある場合より精度が下がることがあります
- Choice の説明文どうしの重複を拒否しないこと
- Noul の `criteria` を `true` / `false` をキーとする辞書で渡せること(ただし、下の表のとおり推論には使われません)

### 異なる点

| 項目                           | Jev                                          | sokuto                                                                                                    |
| :----------------------------- | :------------------------------------------- | :-------------------------------------------------------------------------------------------------------- |
| 質問の種類 `box`               | あり                                         | 未対応(`type` の値として拒否される)                                                                       |
| `assets`(画像入力)             | あり                                         | 未対応(指定しても無視される)                                                                              |
| リクエストの `model`           | 必須                                         | 任意。指定しても使わない                                                                                  |
| レスポンスの `model`           | 実際に使ったモデル名                         | `SOKUTO_MODEL_NAME` の値(未設定なら `sokuto`)                                                             |
| `instructions`                 | 省略可                                       | 必須                                                                                                      |
| Score の段階数                 | 1〜10 段階                                   | 2〜10 段階                                                                                                |
| Score の `criteria` の要素     | 文字列、オブジェクト、配列                   | 文字列のみ                                                                                                |
| Noul の `criteria`             | `true` / `false` の説明として使われる        | 受け付けるが、推論には使われない                                                                          |
| 認証                           | `Authorization: Bearer` が必須               | なし(ヘッダーは無視される)                                                                                |
| `TypeSafe-Danger-Zone-*` 等    | ヘッダーと `multipart/form-data` がある      | 未対応(ヘッダーは無視される)                                                                              |
| エラーレスポンスの形式         | `{"detail": ...}`                            | `{"error": {"message", "type", "code"}}`。JSON の型の不整合(Score の説明文にオブジェクトを渡した場合など)は 422 で `invalid_json_schema`(詳細は「5. エラーレスポンス構造」)                               |
| `usage.output_tokens`          | 実際の出力トークン数(0 より大きい)           | 常に 0(文章を生成しないため)                                                                              |
| State の長さ                   | 既定は全体 64k トークン、質問ごと 32k。`TypeSafe-Danger-Zone-Long-Context` で 262k まで | `state` が 65,536 文字、またはリクエスト全体の推定トークン数が 16,384 を超えると 413 で拒否。それ以下でも、モデルへの入力は 8,192 トークンで切り詰める |
| `GET /v1/models`               | あり                                         | あり。配信中の 1 件を返す。`release_date` は `SOKUTO_MODEL_RELEASE_DATE` を指定した場合のみ返す          |

### Clef との差分

Clef のスキーマには、エラーの形式、`GET /v1/models`、認証の記載がありません。記載のある項目のうち、sokuto と異なるものは次のとおりです。

| 項目                       | Clef                                                              | sokuto                                                          |
| :------------------------- | :---------------------------------------------------------------- | :-------------------------------------------------------------- |
| リクエストの `model`       | 必須。`clef` または `clef-flash` のみ                             | 任意。どの値でも受け付けるが使わない                            |
| `images`(画像入力)         | 独自拡張。PNG、JPEG、WebP を最大 4 枚まで、State の前に置く       | 未対応(指定しても無視される)                                    |
| 質問数                     | 1〜64 件                                                          | 1〜128 件(上限は設定で変更でき、超過は 413)                     |
| 質問 ID                    | 英数字と `_`、`.`、`-` のみ、100 文字以内                         | 文字種と長さを検査しない                                        |
| Choice の候補数            | 2〜255 個                                                         | 1〜255 個                                                       |
| Score の `criteria` の要素 | 文字列、オブジェクト、配列                                        | 文字列のみ                                                      |
| 長い State                 | 切り詰める                                                        | 上限(Jev との差分の表を参照)を超えると 413 で拒否する           |

Clef 向けに書かれたリクエストのうち、`images` を使わず、Score の説明文が文字列であれば、`model` を含めてそのまま受け付けます。
Clef の応答のうち sokuto が返さない項目はありません(Noul に `confidence` が無い点も同じです)。

`gating`、`routing` などのレスポンスのフィールドと、`/v1/systemone/dag` は sokuto 独自の拡張であり、Jev にはありません。

---

## 3. エンドポイント一覧

サーバーを起動している場合、
ブラウザから `http://localhost:3000/swagger-ui/` にアクセスすることで、
Web UI 上で全エンドポイントの仕様確認やテストリクエストの送信が可能です。

| メソッド | パス                     | 機能分類   | 概要                                                        |
| :------- | :----------------------- | :--------- | :---------------------------------------------------------- |
| `POST`   | `/v1/systemone`          | 推論       | 非自己回帰型の判断推論を実行する(Jev を参考にした形式)。    |
| `GET`    | `/v1/models`             | 推論       | 配信中のモデルの名前、説明文、公開日を 1 件の一覧で返す。   |
| `GET`    | `/health`                | 運用監視   | サーバープロセスの死活監視(Liveness Probe)。                |
| `GET`    | `/ready`                 | 運用監視   | モデルロード・推論準備状態の確認(Readiness Probe)。         |
| `GET`    | `/metrics`               | 運用監視   | Prometheus 形式のパフォーマンス・運用メトリクスを出力する。 |
| `GET`    | `/swagger-ui`            | 開発ツール | インタラクティブな Swagger UI ドキュメントを表示する。      |
| `GET`    | `/api-docs/openapi.json` | 開発ツール | OpenAPI 3.1 仕様書を JSON 形式で出力する。                  |

---

## 4. HTTP ステータスコード体系

`sokuto` は、RFC 準拠の標準的な HTTP ステータスコードを使用して結果を返却します。

| ステータスコード            | 意味                 | 主な発生要因                                                                            |
| :-------------------------- | :------------------- | :-------------------------------------------------------------------------------------- |
| `200 OK`                    | 成功                 | 推論または状態確認が正常に完了した。                                                    |
| `400 Bad Request`           | リクエスト構文エラー | JSON 構文不正、必須フィールドの欠落、Criteria の形式不一致、段階数の範囲外(2〜10)。     |
| `413 Payload Too Large`     | ペイロード超過       | 質問数が許容上限(デフォルト 128 件)を超過した、またはリクエストサイズが 10MB を超えた。 |
| `500 Internal Server Error` | サーバー内部エラー   | ONNX Runtime の推論実行エラー、トークナイズ処理の異常終了。                             |
| `503 Service Unavailable`   | サービス利用不可     | モデルロード未完了(`/ready`)、またはメトリクスレコーダー未初期化。                      |

---

## 5. エラーレスポンス構造

エラー発生時は、HTTP ステータスコードとともに、以下の JSON ペイロードが返却されます。
この形式は sokuto 独自のものであり、Jev の `{"detail": ...}` とは異なります。エラー時の分岐を本文で行う Jev 向けのクライアントは、`error.code` を読むように改める必要があります。

### エラー JSON スキーマ

```json
{
  "error": {
    "message": "エラー内容の人間向け説明文",
    "type": "invalid_request_error または internal_server_error",
    "code": "固有のエラー識別コード"
  }
}
```

### エラーコード一覧

| エラーコード (`code`)       | `type`                  | 説明                                                                       |
| :-------------------------- | :---------------------- | :------------------------------------------------------------------------- |
| `bad_request`               | `invalid_request_error` | リクエスト JSON のパースに失敗した、または型が不正。                       |
| `invalid_json_schema`       | `invalid_request_error` | JSON の構文は正しいが、型がスキーマに合わない(HTTP 422)。                  |
| `empty_questions`           | `invalid_request_error` | `questions` オブジェクトが空(1 件も質問が含まれていない)。                 |
| `missing_criteria`          | `invalid_request_error` | Choice 型または Score 型で必須の `criteria` フィールドが指定されていない。 |
| `invalid_criteria_type`     | `invalid_request_error` | Choice 型に配列を指定した、または Score 型にオブジェクトを指定した。       |
| `invalid_choice_count`      | `invalid_request_error` | Choice 型の候補数が 0 または 255 を超過している。                          |
| `invalid_score_level_count` | `invalid_request_error` | Score 型の評価段階数が 2 未満または 10 を超過している。                    |
| `empty_criteria_label`      | `invalid_request_error` | Choice 型の候補識別子が空文字または空白のみである。                        |
| `duplicate_criteria_label`  | `invalid_request_error` | Choice 型の候補識別子が、前後の空白を除くと重複している。                  |
| `payload_too_large`         | `invalid_request_error` | 質問数または State 文字列長が安全制限を超過している。                      |
| `inference_engine_error`    | `internal_server_error` | ONNX Runtime の推論実行中にエラーが発生。                                  |
| `internal_server_error`     | `internal_server_error` | サーバー内部の不整合・スレッド異常が発生。                                 |

`internal_server_error` 型(HTTP 500 系)の `message` には、モデルのパスや ONNX Runtime の内部情報が漏れないよう、汎用文言のみを返します。詳細はサーバーログ(`tracing` の `ERROR` レベル)に記録されます。

## 6. OpenAPI 仕様書と Swagger UI

`sokuto` は、`utoipa` クレートを通じて OpenAPI 3.1 仕様書をバイナリコンパイル時に自動生成します。

### ブラウザでの閲覧

サーバー起動後、ブラウザで以下の URL にアクセスすると Swagger UI を利用できます。

```text
http://localhost:3000/swagger-ui
```

### OpenAPI JSON の取得

直接 OpenAPI 3.1 仕様 JSON を取得する場合は以下のエンドポイントにアクセスします。

```bash
curl -s http://localhost:3000/api-docs/openapi.json | jq .
```

### CLI による静的ファイル出力

サーバーを起動せずに CI/CD パイプライン等でスキーマ JSON を生成する場合は、`sokuto export-openapi` サブコマンドを使用します。

```bash
# 標準出力へ出力
sokuto export-openapi

# ファイルへ保存
sokuto export-openapi -o openapi.json
```

---

## 7. クイック導通確認 (cURL)

サーバーが正常に起動しているか確認するための最小限の cURL コマンドです。

```bash
# ヘルスチェック
curl -i http://localhost:3000/health

# レディネスチェック
curl -i http://localhost:3000/ready
```
