//! # 一括バッチ質問エンドポイントモジュール
//!
//! 単一の長文 `State` に対して複数の異種質問 (`Choice`/`Score`/`Noul`) を一括投入し、
//! `State` エンコードを 1 度きりに抑えてミリ秒級で並列判定結果を返却する。

use std::sync::Arc;

use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::IntoResponse;
use sokuto_core::schema::{StateBatchRequest, StateBatchResponse};

use super::common::validate_and_infer;
use crate::error::{ErrorResponse, ServerError};
use crate::extract::ApiJson;
use crate::state::AppState;

/// 単一 `State` に対する一括バッチ質問推論エンドポイント。
///
/// 共通 `State` を 1 回のみエンコード (またはキャッシュ取得) し、
/// 全質問をプレフィックス共有バッチ化して一括評価する。
#[utoipa::path(
    post,
    path = "/v1/systemone/state-batch",
    tag = "Inference",
    request_body = StateBatchRequest,
    responses(
        (status = 200, description = "バッチ推論および決定解決成功", body = StateBatchResponse),
        (status = 400, description = "スキーマまたはパラメータ検証違反", body = ErrorResponse),
        (status = 413, description = "質問数またはペイロード上限超過", body = ErrorResponse),
        (status = 415, description = "`Content-Type` が `application/json` ではない", body = ErrorResponse),
        (status = 422, description = "リクエストボディの型不整合 (必須フィールドの欠落、型の不一致)", body = ErrorResponse),
        (status = 500, description = "推論エンジンまたはサーバー内部障害", body = ErrorResponse)
    )
)]
pub async fn state_batch_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    ApiJson(req): ApiJson<StateBatchRequest>,
) -> Result<impl IntoResponse, ServerError> {
    let model_name = state.model_name.clone();
    let (resp_headers, output) = validate_and_infer(state, &headers, req).await?;
    let hex_key_opt = output.state_key.map(|k| k.to_string());

    let mut response =
        StateBatchResponse::new(model_name, output.answers, output.usage, output.cache_hit);
    if let Some(summary) = output.routing_summary {
        response = response.with_routing(summary);
    }
    if let Some(ref hex_key) = hex_key_opt {
        response = response.with_state_hash(hex_key);
    }

    Ok((resp_headers, axum::Json(response)))
}
