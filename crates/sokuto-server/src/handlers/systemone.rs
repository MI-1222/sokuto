//! # 推論エンドポイントモジュール
//!
//! `POST /v1/systemone` に対するリクエスト検証、推論サービス呼び出し、
//! および型付き判定結果のシリアライズを提供する。

use std::sync::Arc;

use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::IntoResponse;
use sokuto_core::schema::{SystemOneRequest, SystemOneResponse};

use super::common::validate_and_infer;
use crate::error::{ErrorResponse, ServerError};
use crate::extract::ApiJson;
use crate::state::AppState;

/// TypeSafe AI の Jev を参考にした形式の、非自己回帰型判断推論エンドポイント。
///
/// 共通 State と複数質問群を受け取り、単一フォワードパスおよび
/// 決定プリミティブ数理に基づく型付き確率決定を一括返却する。
#[utoipa::path(
    post,
    path = "/v1/systemone",
    tag = "Inference",
    request_body = SystemOneRequest,
    responses(
        (status = 200, description = "推論および決定解決成功", body = SystemOneResponse),
        (status = 400, description = "スキーマまたはパラメータ検証違反", body = ErrorResponse),
        (status = 413, description = "質問数またはペイロード上限超過", body = ErrorResponse),
        (status = 415, description = "`Content-Type` が `application/json` ではない", body = ErrorResponse),
        (status = 422, description = "リクエストボディの型不整合 (必須フィールドの欠落、型の不一致)", body = ErrorResponse),
        (status = 500, description = "推論エンジンまたはサーバー内部障害", body = ErrorResponse)
    )
)]
pub async fn system_one_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    ApiJson(req): ApiJson<SystemOneRequest>,
) -> Result<impl IntoResponse, ServerError> {
    let model_name = state.model_name.clone();
    let (resp_headers, output) = validate_and_infer(state, &headers, req).await?;

    let mut response = SystemOneResponse::new(model_name, output.answers, output.usage);
    if let Some(summary) = output.routing_summary {
        response = response.with_routing(summary);
    }

    Ok((resp_headers, axum::Json(response)))
}
