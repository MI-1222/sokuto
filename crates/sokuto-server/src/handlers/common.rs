//! # 推論ハンドラ共通処理モジュール
//!
//! `POST /v1/systemone` と `POST /v1/systemone/state-batch` は同一のリクエスト型を受け取り、
//! 検証、`X-State-Hash` ヘッダーの解釈、推論サービス呼び出し、共通レスポンスヘッダー生成が共通となる。
//! 本モジュールはそれらを一箇所に集約し、各ハンドラはレスポンス本文の組み立てのみを担う。

use std::sync::Arc;

use axum::http::HeaderMap;
use sokuto_core::schema::SystemOneRequest;

use crate::error::ServerError;
use crate::service::{InferenceOutput, InferenceService};
use crate::state::AppState;

/// クライアントが指定した `State` ハッシュ (キャッシュキー) を解決する。
///
/// `X-State-Hash` ヘッダーを優先し、ヘッダーが無い (または文字列化できない) 場合は
/// リクエスト本文の `state_hash` へフォールバックする。
/// ヘッダー名の照合は大文字小文字を区別しない。
fn resolve_client_state_hash(headers: &HeaderMap, req: &SystemOneRequest) -> Option<String> {
    headers
        .get("x-state-hash")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
        .or_else(|| req.state_hash.clone())
}

/// リクエストを検証して推論を実行し、共通レスポンスヘッダーと推論結果を返却する。
///
/// # 引数
/// - `state`: アプリケーション共有状態。
/// - `headers`: リクエストヘッダー (`X-State-Hash` の抽出元)。
/// - `req`: デシリアライズ済みのリクエストペイロード。
///
/// # 戻り値
/// 成功時は `(レスポンスヘッダー, 推論結果)`。
/// 検証違反および推論失敗時は [`ServerError`]。
pub(crate) async fn validate_and_infer(
    state: Arc<AppState>,
    headers: &HeaderMap,
    req: SystemOneRequest,
) -> Result<(HeaderMap, InferenceOutput), ServerError> {
    req.validate()?;
    let client_hash = resolve_client_state_hash(headers, &req);
    let output = InferenceService::new(state)
        .execute(req, client_hash)
        .await?;
    Ok((output.to_headers(), output))
}
