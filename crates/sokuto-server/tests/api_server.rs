//! # Axum HTTP API サーバー統合テストスイート
//!
//! `tower::ServiceExt::oneshot` によるソケット非依存のインメモリ高速統合テスト。
//! ヘルスチェック、Readiness、Prometheus メトリクス、Swagger UI、
//! および `POST /v1/systemone` の推論正常系・異常系バリデーションを網羅的に検証する。

mod common;

use common::init_test_app_state;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use indexmap::IndexMap;
use serde_json::Value;
use sokuto_core::schema::{Criteria, Question, SystemOneRequest, SystemOneResponse};
use sokuto_server::CorsConfig;
use sokuto_server::create_router;
use sokuto_server::error::ErrorResponse;
use sokuto_server::metrics::setup_metrics_recorder;
use tower::ServiceExt;

#[tokio::test]
async fn test_health_and_readiness_endpoints() {
    let state = match init_test_app_state(128) {
        Some(s) => s,
        None => return,
    };

    let app = create_router(state, None);

    // 1. GET /health (Liveness)
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .method("GET")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::OK);
    let body_bytes = res.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(json["status"], "ok");

    // 2. GET /ready (Readiness)
    let res = app
        .oneshot(
            Request::builder()
                .uri("/ready")
                .method("GET")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::OK);
    let body_bytes = res.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(json["status"], "ready");
}

#[tokio::test]
async fn test_models_returns_list_of_served_model() {
    let state = match init_test_app_state(128) {
        Some(s) => s,
        None => return,
    };

    // 既定: 名前と固定の説明文を返し、公開日は省略する
    let app = create_router(Arc::clone(&state), None);
    let res = app
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .method("GET")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body_bytes = res.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body_bytes).unwrap();
    let models = json["models"].as_array().unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0]["name"], state.model_name.as_str());
    assert_eq!(models[0]["description"], state.model_description.as_str());
    assert!(models[0].get("release_date").is_none());

    // 指定時: 名前、説明文、公開日がそのまま載る
    let named_state = Arc::new(
        (*state)
            .clone()
            .with_model_name("sokuto-ja-310m-int8")
            .with_model_metadata("社内向けの判定モデル。", Some("2026-09-15".to_string())),
    );
    let app = create_router(named_state, None);
    let res = app
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .method("GET")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body_bytes = res.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(
        json["models"][0],
        serde_json::json!({
            "name": "sokuto-ja-310m-int8",
            "description": "社内向けの判定モデル。",
            "release_date": "2026-09-15"
        })
    );
}

/// 指定オリジンから `/health` へ送ったプリフライトの `Access-Control-Allow-Origin` を返す。
async fn health_preflight_allow_origin(app: axum::Router, origin: &str) -> Option<String> {
    let res = app
        .oneshot(
            Request::builder()
                .uri("/health")
                .method("OPTIONS")
                .header("origin", origin)
                .header("access-control-request-method", "GET")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    res.headers()
        .get("access-control-allow-origin")
        .map(|v| v.to_str().unwrap().to_string())
}

#[tokio::test]
async fn test_cors_headers_only_when_allowed_origin_configured() {
    let state = match init_test_app_state(128) {
        Some(s) => s,
        None => return,
    };

    // 既定: どのオリジンにも CORS ヘッダを付与しない
    let app = create_router(Arc::clone(&state), None);
    assert_eq!(
        health_preflight_allow_origin(app, "https://evil.example").await,
        None
    );

    // 許可オリジン指定: 一致するオリジンにのみ付与する
    let cors_state = Arc::new(
        (*state)
            .clone()
            .with_cors_config(CorsConfig::from_csv("https://app.example").unwrap()),
    );
    let app = create_router(Arc::clone(&cors_state), None);
    assert_eq!(
        health_preflight_allow_origin(app, "https://app.example").await,
        Some("https://app.example".to_string())
    );
    let app = create_router(cors_state, None);
    assert_eq!(
        health_preflight_allow_origin(app, "https://evil.example").await,
        None
    );
}

#[tokio::test]
async fn test_metrics_and_openapi_endpoints() {
    let state = match init_test_app_state(128) {
        Some(s) => s,
        None => return,
    };

    let prometheus_handle = setup_metrics_recorder().ok();
    let app = create_router(state, prometheus_handle);

    // 1. GET /metrics
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .method("GET")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::OK);
    let metrics_bytes = res.into_body().collect().await.unwrap().to_bytes();
    let metrics_text = String::from_utf8_lossy(&metrics_bytes);
    assert!(
        metrics_text.contains("sokuto_requests_total"),
        "初期メトリクス sokuto_requests_total が露出していること。"
    );
    assert!(
        metrics_text.contains("sokuto_question_type_total"),
        "初期メトリクス sokuto_question_type_total が露出していること。"
    );
    assert!(
        metrics_text.contains("sokuto_gating_routes_total"),
        "初期メトリクス sokuto_gating_routes_total が露出していること。"
    );

    // 2. GET /api-docs/openapi.json
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api-docs/openapi.json")
                .method("GET")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::OK);
    let body_bytes = res.into_body().collect().await.unwrap().to_bytes();
    let spec: Value = serde_json::from_slice(&body_bytes).unwrap();
    assert!(spec["paths"]["/v1/systemone"].is_object());

    // 3. GET /swagger-ui/
    #[cfg(feature = "swagger")]
    {
        let res = app
            .oneshot(
                Request::builder()
                    .uri("/swagger-ui/")
                    .method("GET")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(res.status(), StatusCode::OK);
    }
}

#[tokio::test]
async fn test_systemone_inference_mixed_primitives() {
    let state = match init_test_app_state(128) {
        Some(s) => s,
        None => return,
    };

    let app = create_router(state, None);

    // 質問群の構築 (Choice, Score, Noul 混載)
    let mut questions = IndexMap::new();

    let mut choice_criteria = IndexMap::new();
    choice_criteria.insert(
        "banking".to_string(),
        "銀行振込・口座関連の問い合わせ".to_string(),
    );
    choice_criteria.insert(
        "card_issue".to_string(),
        "クレジットカード発行・紛失".to_string(),
    );
    choice_criteria.insert(
        "other".to_string(),
        "その他の一般的な問い合わせ".to_string(),
    );

    questions.insert(
        "q_category".to_string(),
        Question::new_choice("問い合わせカテゴリを選択してください。", choice_criteria),
    );

    questions.insert(
        "q_urgency".to_string(),
        Question::new_score(
            "対応の緊急度を1〜5で評価してください。",
            vec![
                "極めて低い".to_string(),
                "低い".to_string(),
                "普通".to_string(),
                "高い".to_string(),
                "至急対応が必要".to_string(),
            ],
        ),
    );

    questions.insert(
        "q_fraud".to_string(),
        Question::new_noul("この問い合わせには不正利用の疑いがある。"),
    );

    let request_payload = SystemOneRequest::new(
        "急ぎでクレジットカードの利用を停止してください！財布を紛失してしまいました。",
        questions,
    );

    let req_body = serde_json::to_vec(&request_payload).unwrap();

    let res = app
        .oneshot(
            Request::builder()
                .uri("/v1/systemone")
                .method("POST")
                .header("content-type", "application/json")
                .body(Body::from(req_body))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::OK);

    let body_bytes = res.into_body().collect().await.unwrap().to_bytes();
    let response: SystemOneResponse = serde_json::from_slice(&body_bytes)
        .expect("SystemOneResponse のデシリアライズに成功すること。");

    // 全質問の結果が返却されていること
    assert_eq!(response.answers.len(), 3);

    // 1. Choice 質問の検証
    let ans_choice = response.answers.get("q_category").unwrap();
    assert!(ans_choice.is_choice());
    assert!(ans_choice.probabilities().is_some());
    assert!(ans_choice.confidence().is_some());
    let probs = ans_choice.probabilities().unwrap();
    assert_eq!(probs.len(), 3);

    // 2. Score 質問の検証
    let ans_score = response.answers.get("q_urgency").unwrap();
    assert!(ans_score.is_score());
    let score_val = ans_score.as_score().unwrap();
    assert!((1.0..=5.0).contains(&score_val));
    assert!(ans_score.confidence().is_some());

    // 3. Noul 質問の検証
    let ans_noul = response.answers.get("q_fraud").unwrap();
    assert!(ans_noul.is_noul());
    let noul_prob = ans_noul.as_noul().unwrap();
    assert!((0.0..=1.0).contains(&noul_prob));

    // 4. トークン使用量の検証
    assert!(response.usage.input_tokens > 0);
    assert_eq!(response.usage.output_tokens, 0);

    // 5. モデル名の検証 (未指定時は既定の名前を返す)
    assert_eq!(response.model, sokuto_server::state::DEFAULT_MODEL_NAME);
}

#[tokio::test]
async fn test_systemone_validation_errors() {
    let state = match init_test_app_state(128) {
        Some(s) => s,
        None => return,
    };

    let app = create_router(state, None);

    // 1. 空の questions リクエスト (400 Bad Request)
    let empty_payload = SystemOneRequest::new("テスト", IndexMap::new());
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/systemone")
                .method("POST")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&empty_payload).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    let body_bytes = res.into_body().collect().await.unwrap().to_bytes();
    let err_resp: ErrorResponse = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(err_resp.error.error_type, "invalid_request_error");
    assert_eq!(err_resp.error.code, "empty_questions");

    // 2. Choice 型で候補数が 0 (400 Bad Request)
    let mut questions = IndexMap::new();
    questions.insert(
        "q_bad".to_string(),
        Question {
            question_type: sokuto_core::schema::QuestionType::Choice,
            instructions: "指示文".to_string(),
            criteria: Some(Criteria::Map(IndexMap::new())),
        },
    );

    let bad_choice_payload = SystemOneRequest::new("テスト", questions);
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/systemone")
                .method("POST")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&bad_choice_payload).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    let body_bytes = res.into_body().collect().await.unwrap().to_bytes();
    let err_resp: ErrorResponse = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(err_resp.error.code, "invalid_choice_count");
}

/// JSON 不正なリクエストが、推論系 2 エンドポイントでも API 共通のエラー契約で返ることを検証する。
#[tokio::test]
async fn test_inference_endpoints_invalid_json_returns_api_error_contract() {
    let state = match init_test_app_state(128) {
        Some(s) => s,
        None => return,
    };
    let app = create_router(state, None);

    // (URI, ボディ, Content-Type, 期待ステータス, 期待エラーコード)
    let cases = [
        (
            "/v1/systemone",
            r#"{"state": "#,
            "application/json",
            StatusCode::BAD_REQUEST,
            "invalid_json_syntax",
        ),
        (
            "/v1/systemone",
            r#"{"state": "テスト"}"#,
            "application/json",
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid_json_schema",
        ),
        (
            "/v1/systemone",
            r#"{}"#,
            "text/plain",
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "missing_json_content_type",
        ),
        (
            "/v1/systemone/state-batch",
            r#"{"state": "#,
            "application/json",
            StatusCode::BAD_REQUEST,
            "invalid_json_syntax",
        ),
        (
            "/v1/systemone/state-batch",
            r#"{"state": "テスト"}"#,
            "application/json",
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid_json_schema",
        ),
        (
            "/v1/systemone/state-batch",
            r#"{}"#,
            "text/plain",
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "missing_json_content_type",
        ),
    ];

    for (uri, body, content_type, expected_status, expected_code) in cases {
        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(uri)
                    .method("POST")
                    .header("content-type", content_type)
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(res.status(), expected_status, "uri: {uri}, body: {body}");
        let body_bytes = res.into_body().collect().await.unwrap().to_bytes();
        let err_resp: ErrorResponse = serde_json::from_slice(&body_bytes).unwrap_or_else(|e| {
            panic!("エラー応答が ErrorResponse として解釈できません。uri: {uri}, error: {e}")
        });
        assert_eq!(err_resp.error.error_type, "invalid_request_error");
        assert_eq!(err_resp.error.code, expected_code, "uri: {uri}");
    }
}

#[tokio::test]
async fn test_systemone_max_questions_payload_too_large() {
    // 最大質問数を 2 に制限した AppState
    let state = match init_test_app_state(2) {
        Some(s) => s,
        None => return,
    };

    let app = create_router(state, None);

    // 3 個の質問を含むリクエスト
    let mut questions = IndexMap::new();
    questions.insert("q1".to_string(), Question::new_noul("質問 1"));
    questions.insert("q2".to_string(), Question::new_noul("質問 2"));
    questions.insert("q3".to_string(), Question::new_noul("質問 3"));

    let payload = SystemOneRequest::new("テスト", questions);
    let res = app
        .oneshot(
            Request::builder()
                .uri("/v1/systemone")
                .method("POST")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&payload).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::PAYLOAD_TOO_LARGE);
    let body_bytes = res.into_body().collect().await.unwrap().to_bytes();
    let err_resp: ErrorResponse = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(err_resp.error.code, "payload_too_large");
}

/// ログの出力先をメモリに差し替えるための書き込み先。
#[derive(Clone, Default)]
struct LogBuffer(Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for LogBuffer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// 重複する Score の段階は、どの推論経路でも受け付けて警告する。
#[tokio::test]
async fn test_duplicated_score_levels_are_accepted_and_warned_on_every_inference_path() {
    let state = match init_test_app_state(128) {
        Some(s) => s,
        None => {
            eprintln!("スキップ: モデルファイルが存在しません。");
            return;
        }
    };
    let app = create_router(state, None);

    let buffer = LogBuffer::default();
    let writer = buffer.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    // `tokio::test` は単一スレッドで実行するため、ハンドラのログもこの出力先に届く。
    let _guard = tracing::subscriber::set_default(subscriber);

    // 段階は、補った添字と利用者の数字が一致する組にする。
    let question = |id: &str| {
        format!(
            r#"{{"{id}":{{"type":"score","instructions":"評価せよ。","criteria":["1",null]}}}}"#
        )
    };
    let cases = [
        (
            "/v1/systemone",
            "single_question",
            format!(
                r#"{{"state":"本文。","questions":{}}}"#,
                question("single_question")
            ),
        ),
        (
            "/v1/systemone/state-batch",
            "batch_question",
            format!(
                r#"{{"state":"本文。","questions":{}}}"#,
                question("batch_question")
            ),
        ),
        (
            "/v1/systemone/dag",
            "dag_node",
            r#"{"state":"本文。","timeout_ms":5000,"dag":{"dag_id":"d","entry_node":"dag_node",
                "nodes":{"dag_node":{"node_type":"inference","question":
                {"type":"score","instructions":"評価せよ。","criteria":["1",null]}}}}}"#
                .to_string(),
        ),
    ];

    for (path, question_id, body) in cases {
        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(path)
                    .method("POST")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK, "{path}");

        let log = String::from_utf8(buffer.0.lock().unwrap().clone()).unwrap();
        let warnings: Vec<_> = log
            .lines()
            .filter(|line| line.contains("Score の説明文が重複する段階があります"))
            .filter(|line| line.contains(&format!("question_id={question_id} count=2")))
            .collect();
        assert_eq!(warnings.len(), 1, "{path}: {log}");
    }
}
