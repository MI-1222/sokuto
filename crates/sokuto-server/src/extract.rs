//! # リクエスト抽出子モジュール
//!
//! axum 標準の `Json` 抽出子は、デシリアライズ失敗時に `text/plain` の拒否応答を返す。
//! 本モジュールの [`ApiJson`] はその拒否を [`ServerError`] へ変換し、
//! 他のエラーと同じ JSON エラーペイロード(`{"error": {...}}`)で返却する。

use axum::extract::rejection::JsonRejection;
use axum::extract::{FromRequest, Request};
use serde::de::DeserializeOwned;

use crate::error::ServerError;

/// JSON ボディ抽出子。拒否時は [`ServerError::InvalidJson`] を返す。
///
/// ステータスコードは axum 標準の `Json` と同一
/// (構文エラー: 400、型不整合: 422、`Content-Type` 不備: 415、ボディ超過: 413)で、
/// 応答本文のみ `ErrorResponse` 形式となる。
#[derive(Debug, Clone, Copy, Default)]
pub struct ApiJson<T>(pub T);

impl<S, T> FromRequest<S> for ApiJson<T>
where
    S: Send + Sync,
    T: DeserializeOwned,
{
    type Rejection = ServerError;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        axum::Json::<T>::from_request(req, state)
            .await
            .map(|axum::Json(value)| Self(value))
            .map_err(ServerError::InvalidJson)
    }
}

/// `JsonRejection` を固有のエラーコードへ分類する。
pub(crate) fn json_rejection_code(rejection: &JsonRejection) -> &'static str {
    match rejection {
        JsonRejection::JsonDataError(_) => "invalid_json_schema",
        JsonRejection::JsonSyntaxError(_) => "invalid_json_syntax",
        JsonRejection::MissingJsonContentType(_) => "missing_json_content_type",
        _ => "invalid_request_body",
    }
}
