//! # HTTP メトリクスミドルウェア統合テストスイート
//!
//! `http_metrics_middleware` が成功・エラー・未定義パスを問わず全レスポンスを計装することを検証する。
//! モデルファイルに依存しないよう、最小構成のルーターへミドルウェアを組み込んで検証する。
//! Prometheus レコーダーはプロセス全体で 1 つのため、検証は単一テスト関数に集約する。

use axum::Json;
use axum::Router;
use axum::body::Body;
use axum::extract::DefaultBodyLimit;
use axum::http::{Request, StatusCode};
use axum::middleware::from_fn;
use axum::routing::post;
use serde_json::Value;
use sokuto_server::metrics::{http_metrics_middleware, setup_metrics_recorder};
use tower::ServiceExt;

const BODY_LIMIT_BYTES: usize = 64;

/// 指定したメソッド・パス・ボディでリクエストを送り、ステータスコードを返す。
async fn send(app: &Router, path: &str, body: String) -> StatusCode {
    let request = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body))
        .expect("リクエストの構築に失敗しました。");
    app.clone().oneshot(request).await.unwrap().status()
}

/// レンダリング結果から、指定ラベルを持つカウンターの値を取得する。
fn counter_value(rendered: &str, endpoint: &str, status: u16) -> Option<u64> {
    let prefix = format!(r#"sokuto_requests_total{{endpoint="{endpoint}",status="{status}"}} "#);
    rendered
        .lines()
        .find_map(|line| line.strip_prefix(&prefix))
        .and_then(|value| value.trim().parse().ok())
}

#[tokio::test]
async fn test_http_metrics_middleware_records_all_responses() {
    let handle = setup_metrics_recorder().expect("Prometheus レコーダーの初期化に成功。");

    let app = Router::new()
        .route("/ok", post(|Json(_): Json<Value>| async { "ok" }))
        .route(
            "/fail",
            post(|| async { StatusCode::INTERNAL_SERVER_ERROR }),
        )
        .layer(from_fn(http_metrics_middleware))
        .layer(DefaultBodyLimit::max(BODY_LIMIT_BYTES));

    // 200: ハンドラ成功。
    assert_eq!(send(&app, "/ok", "{}".into()).await, StatusCode::OK);
    // 500: ハンドラが返すエラーステータス。
    assert_eq!(
        send(&app, "/fail", "{}".into()).await,
        StatusCode::INTERNAL_SERVER_ERROR
    );
    // 400 以上: ハンドラ到達前の JSON 抽出失敗。
    let invalid_json_status = send(&app, "/ok", "{broken".into()).await;
    assert!(invalid_json_status.is_client_error());
    // 413: ハンドラ到達前のボディ上限超過。
    let oversized = format!(r#"{{"k":"{}"}}"#, "x".repeat(BODY_LIMIT_BYTES * 2));
    assert_eq!(
        send(&app, "/ok", oversized).await,
        StatusCode::PAYLOAD_TOO_LARGE
    );
    // 404: 未定義パス。
    assert_eq!(
        send(&app, "/no-such-route/abc", "{}".into()).await,
        StatusCode::NOT_FOUND
    );

    let rendered = handle.render();

    assert_eq!(
        counter_value(&rendered, "/ok", 200),
        Some(1),
        "成功レスポンスの計上に失敗。\n{rendered}"
    );
    assert_eq!(
        counter_value(&rendered, "/fail", 500),
        Some(1),
        "500 レスポンスの計上に失敗。\n{rendered}"
    );
    assert_eq!(
        counter_value(&rendered, "/ok", invalid_json_status.as_u16()),
        Some(1),
        "JSON 不正レスポンスの計上に失敗。\n{rendered}"
    );
    assert_eq!(
        counter_value(&rendered, "/ok", 413),
        Some(1),
        "413 レスポンスの計上に失敗。\n{rendered}"
    );
    assert_eq!(
        counter_value(&rendered, "unmatched", 404),
        Some(1),
        "未定義パスが固定ラベルで計上されていません。\n{rendered}"
    );
    assert!(
        !rendered.contains("no-such-route"),
        "未定義パスの生値がラベルに含まれています。\n{rendered}"
    );
    assert!(
        rendered.contains(r#"sokuto_http_duration_seconds_count{endpoint="/ok"}"#)
            || rendered.contains(r#"sokuto_http_duration_seconds{endpoint="/ok""#),
        "レイテンシヒストグラムが記録されていません。\n{rendered}"
    );
}
