//! # エラーハンドリングモジュール
//!
//! HTTP レスポンスへのマッピングおよび JSON エラーペイロードを定義する。
//!
//! 本文の形式は sokuto 独自の `{"error": {"message", "type", "code"}}` であり、
//! Jev の `{"detail": ...}` とは異なる。クライアントは `code` で分岐できる。

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use sokuto_core::error::CoreError;
use sokuto_runtime::error::{PipelineError, RuntimeError};
use utoipa::ToSchema;

/// エラー詳細情報。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
pub struct ErrorDetail {
    /// エラー内容の人間向け説明文。
    pub message: String,
    /// エラーの種別分類(`invalid_request_error`, `internal_server_error` 等)。
    #[serde(rename = "type")]
    pub error_type: String,
    /// 固有のエラー識別コード。
    pub code: String,
}

/// エラーレスポンス構造体。
///
/// Jev の `{"detail": ...}` とは異なる、sokuto 独自の形式である。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
pub struct ErrorResponse {
    /// エラー詳細ペイロード。
    pub error: ErrorDetail,
}

impl ErrorResponse {
    /// 新規エラーレスポンスを生成する。
    pub fn new(
        message: impl Into<String>,
        error_type: impl Into<String>,
        code: impl Into<String>,
    ) -> Self {
        Self {
            error: ErrorDetail {
                message: message.into(),
                error_type: error_type.into(),
                code: code.into(),
            },
        }
    }
}

/// 推論エンジン障害時にクライアントへ返す汎用文言。
const MESSAGE_INFERENCE_ENGINE: &str =
    "推論エンジンでエラーが発生しました。詳細はサーバーログを参照してください。";
/// DAG の推論エンジン障害時にクライアントへ返す汎用文言。
const MESSAGE_DAG_INFERENCE_ENGINE: &str =
    "DAG 推論エンジンでエラーが発生しました。詳細はサーバーログを参照してください。";
/// DAG の実行失敗時にクライアントへ返す汎用文言。
const MESSAGE_DAG_EXECUTION_FAILED: &str =
    "DAG の実行に失敗しました。詳細はサーバーログを参照してください。";
/// サーバー設定不正時にクライアントへ返す汎用文言。
const MESSAGE_INVALID_CONFIG: &str =
    "サーバー設定が不正です。詳細はサーバーログを参照してください。";
/// サーバー内部エラー時にクライアントへ返す汎用文言。
const MESSAGE_INTERNAL: &str =
    "サーバー内部でエラーが発生しました。詳細はサーバーログを参照してください。";

/// サーバー内部で発生する各種エラーの統括型。
///
/// 500 系に対応するバリアント(`Runtime`、`Dag` の実行系、`InvalidConfig`、`Internal`)は、
/// モデルのパスや ONNX Runtime の内部情報を含みうるため、HTTP レスポンスには汎用文言のみを返す。
/// 詳細は `tracing::error!` でサーバーログへ記録する。
#[derive(Debug, thiserror::Error)]
pub enum ServerError {
    /// 不正なリクエスト構文またはパラメータ。
    #[error("不正なリクエスト: {0}")]
    BadRequest(String),

    /// Core スキーマの整合性検証エラー。
    #[error("スキーマ検証エラー: {0}")]
    ValidationError(#[from] CoreError),

    /// 質問数またはペイロードサイズの上限超過。
    #[error("リソース上限超過: {0}")]
    PayloadTooLarge(String),

    /// ランタイム推論エンジン障害。
    #[error("推論エンジン障害: {0}")]
    Runtime(#[from] RuntimeError),

    /// DAG 実行エラー。
    #[error("DAG 実行エラー: {0}")]
    Dag(#[from] sokuto_runtime::dag::DagError),

    /// ガードレール違反 (プロンプトインジェクション、禁止語、ハルシネーション等)。
    #[error("ガードレール違反: {0}")]
    GuardrailViolation(String),

    /// State キャッシュミス (State-Offloading で State が空だがキャッシュが存在しない)。
    #[error("State キャッシュミス: {0}")]
    StateCacheMiss(String),

    /// JSON ボディの抽出失敗 (構文エラー、型不整合、`Content-Type` 不備など)。
    ///
    /// ステータスコードは `JsonRejection` のものをそのまま用いる。
    #[error("JSON ボディの抽出に失敗: {0}")]
    InvalidJson(#[from] axum::extract::rejection::JsonRejection),

    /// 起動時に与えられたサーバー設定の不正 (ガードレール設定の値域違反など)。
    #[error("サーバー設定が不正です: {0}")]
    InvalidConfig(String),

    /// サーバー内部の不整合・障害。
    #[error("サーバー内部エラー: {0}")]
    Internal(String),
}

impl From<PipelineError> for ServerError {
    fn from(err: PipelineError) -> Self {
        Self::Runtime(err.into())
    }
}

impl IntoResponse for ServerError {
    fn into_response(self) -> Response {
        let (status, error_type, code, message) = match self {
            ServerError::BadRequest(msg) => (
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "bad_request",
                msg,
            ),
            ServerError::StateCacheMiss(msg) => (
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "state_cache_miss",
                msg,
            ),
            ServerError::ValidationError(core_err) => {
                let code = match &core_err {
                    CoreError::EmptyQuestions => "empty_questions",
                    CoreError::MissingCriteria { .. } => "missing_criteria",
                    CoreError::InvalidCriteriaType { .. } => "invalid_criteria_type",
                    CoreError::InvalidChoiceCount { .. } => "invalid_choice_count",
                    CoreError::InvalidScoreLevelCount { .. } => "invalid_score_level_count",
                    CoreError::EmptyCriteriaLabel { .. } => "empty_criteria_label",
                    CoreError::DuplicateCriteriaLabel { .. } => "duplicate_criteria_label",
                    CoreError::InvalidGatingConfig { .. } => "invalid_gating_config",
                    CoreError::InvalidCalibrationConfig { .. } => "invalid_calibration_config",
                    CoreError::InvalidBatchSize { .. } => "invalid_batch_size",
                    CoreError::InvalidSequenceLength { .. } => "invalid_sequence_length",
                    CoreError::InvalidOptionCount { .. } => "invalid_option_count",
                    CoreError::InvalidTensorShape { .. } => "invalid_tensor_shape",
                    CoreError::DimensionMismatch { .. } => "dimension_mismatch",
                    _ => "schema_validation_error",
                };
                (
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    code,
                    core_err.to_string(),
                )
            }
            ServerError::PayloadTooLarge(msg) => (
                StatusCode::PAYLOAD_TOO_LARGE,
                "invalid_request_error",
                "payload_too_large",
                msg,
            ),
            ServerError::Runtime(runtime_err) => {
                tracing::error!("ランタイム推論エラーが発生しました: {:?}", runtime_err);
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "internal_server_error",
                    "inference_engine_error",
                    MESSAGE_INFERENCE_ENGINE.to_string(),
                )
            }
            ServerError::Dag(dag_err) => {
                use sokuto_runtime::dag::DagError;
                match dag_err {
                    DagError::Validation(v) => (
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "dag_validation_error",
                        v.to_string(),
                    ),
                    DagError::Timeout(ms) => (
                        StatusCode::GATEWAY_TIMEOUT,
                        "gateway_timeout",
                        "dag_timeout",
                        format!("DAG 実行がタイムアウトしました ({ms}ms)。"),
                    ),
                    DagError::StepLimitExceeded(max) => (
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "step_limit_exceeded",
                        format!("DAG 実行ステップ数が上限 ({max}) を超過しました。"),
                    ),
                    DagError::NodeNotFound(node) => (
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "node_not_found",
                        format!("ノード '{node}' が見つかりません。"),
                    ),
                    DagError::Runtime(r) => {
                        tracing::error!("DAG 推論ランタイムエラー: {:?}", r);
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "internal_server_error",
                            "inference_engine_error",
                            MESSAGE_DAG_INFERENCE_ENGINE.to_string(),
                        )
                    }
                    DagError::ExecutionFailed(msg) => {
                        tracing::error!("DAG 実行失敗: {}", msg);
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "internal_server_error",
                            "dag_execution_failed",
                            MESSAGE_DAG_EXECUTION_FAILED.to_string(),
                        )
                    }
                }
            }
            ServerError::GuardrailViolation(msg) => {
                tracing::warn!("ガードレール違反によりリクエストを遮断しました: {}", msg);
                (
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "guardrail_violation",
                    msg,
                )
            }
            ServerError::InvalidJson(rejection) => (
                rejection.status(),
                "invalid_request_error",
                crate::extract::json_rejection_code(&rejection),
                rejection.body_text(),
            ),
            ServerError::InvalidConfig(msg) => {
                tracing::error!("サーバー設定が不正です: {}", msg);
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "internal_server_error",
                    "invalid_server_config",
                    MESSAGE_INVALID_CONFIG.to_string(),
                )
            }
            ServerError::Internal(msg) => {
                tracing::error!("サーバー内部エラーが発生しました: {}", msg);
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "internal_server_error",
                    "internal_server_error",
                    MESSAGE_INTERNAL.to_string(),
                )
            }
        };

        let body = ErrorResponse::new(message, error_type, code);
        (status, axum::Json(body)).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sokuto_runtime::dag::DagError;

    /// エラーを `IntoResponse` に通し、ステータスコードと `ErrorResponse` を取り出す。
    async fn render(error: ServerError) -> (StatusCode, ErrorResponse) {
        let response = error.into_response();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("本文の読み出しに失敗。");
        let body = serde_json::from_slice(&bytes).expect("ErrorResponse の解釈に失敗。");
        (status, body)
    }

    /// 内部情報として漏れてはならない秘匿文字列。
    const SECRET: &str = "/secret/models/internal-path.onnx";

    #[tokio::test]
    async fn runtime_error_hides_internal_detail() {
        let (status, body) = render(ServerError::Runtime(RuntimeError::OrtConfig(
            SECRET.to_string(),
        )))
        .await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body.error.code, "inference_engine_error");
        assert_eq!(body.error.message, MESSAGE_INFERENCE_ENGINE);
        assert!(!body.error.message.contains(SECRET));
    }

    /// 前後処理のエラーも `Runtime` として扱い、内部の情報を応答に含めない。
    #[tokio::test]
    async fn pipeline_error_hides_internal_detail() {
        let error = ServerError::from(PipelineError::TokenizerLoadError(SECRET.to_string()));
        assert!(matches!(
            error,
            ServerError::Runtime(RuntimeError::Pipeline(_))
        ));
        let (status, body) = render(error).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body.error.code, "inference_engine_error");
        assert_eq!(body.error.message, MESSAGE_INFERENCE_ENGINE);
        assert!(!body.error.message.contains(SECRET));
    }

    #[tokio::test]
    async fn dag_runtime_error_hides_internal_detail() {
        let runtime_err = RuntimeError::OrtConfig(SECRET.to_string());
        let (status, body) = render(ServerError::Dag(DagError::Runtime(runtime_err))).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body.error.code, "inference_engine_error");
        assert_eq!(body.error.message, MESSAGE_DAG_INFERENCE_ENGINE);
        assert!(!body.error.message.contains(SECRET));
    }

    #[tokio::test]
    async fn dag_execution_failed_hides_internal_detail() {
        let (status, body) = render(ServerError::Dag(DagError::ExecutionFailed(
            SECRET.to_string(),
        )))
        .await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body.error.code, "dag_execution_failed");
        assert_eq!(body.error.message, MESSAGE_DAG_EXECUTION_FAILED);
        assert!(!body.error.message.contains(SECRET));
    }

    #[tokio::test]
    async fn invalid_config_hides_internal_detail() {
        let (status, body) = render(ServerError::InvalidConfig(SECRET.to_string())).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body.error.code, "invalid_server_config");
        assert_eq!(body.error.message, MESSAGE_INVALID_CONFIG);
        assert!(!body.error.message.contains(SECRET));
    }

    #[tokio::test]
    async fn internal_error_hides_internal_detail() {
        let (status, body) = render(ServerError::Internal(SECRET.to_string())).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body.error.code, "internal_server_error");
        assert_eq!(body.error.message, MESSAGE_INTERNAL);
        assert!(!body.error.message.contains(SECRET));
    }

    #[tokio::test]
    async fn client_errors_keep_detail() {
        let (status, body) = render(ServerError::BadRequest("詳細メッセージ。".to_string())).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body.error.message, "詳細メッセージ。");
    }
}
