//! # DAG 実行エンドポイントモジュール
//!
//! `POST /v1/systemone/dag` に対する宣言的 DAG リクエスト検証、
//! インプロセスオーケストレーション実行、および実行経路・決定結果の返却を提供する。

use std::sync::Arc;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use sokuto_runtime::dag::schema::{DagDefinition, DagNodeType};

use super::common::warn_duplicate_score_levels;
use crate::error::{ErrorResponse, ServerError};
use crate::extract::ApiJson;
use crate::metrics::{record_dag_execution, record_dag_node_execution};
use crate::schema::dag::{DagExecutionStatus, DagRequest, DagResponse};
use crate::state::AppState;
use crate::state_text::StateValueExt;

/// DAG 実行タイムアウトのサーバー側ハード上限 (ミリ秒)。
///
/// クライアントからの過大なタイムアウト指定によるセッションプールの長期占有や
/// リソース枯渇 (DoS 脆弱性) を防止する。上限は 5,000ms (5秒)。
/// リクエストと DAG 定義のどちらで指定した値も、この値に切り詰める。
/// 指定が無い場合の DAG 定義の既定値は 100ms である。
pub const MAX_DAG_TIMEOUT_MS: u64 = 5000;

/// 宣言的マイクロ決定グラフ (DAG) 推論実行エンドポイント。
///
/// 反事実ルールや多段階の条件付き決定グラフを非自己回帰型モデルで順次実行し、
/// 辿った実行経路、各ステップの所要時間、および最終決定結果を一括返却する。
/// エスカレーションノードに到達した場合は `status: "escalated"` として正常終了 (200 OK) する。
#[utoipa::path(
    post,
    path = "/v1/systemone/dag",
    tag = "Inference",
    request_body = DagRequest,
    responses(
        (status = 200, description = "DAG 実行成功 (完了またはエスカレーション)", body = DagResponse),
        (status = 400, description = "DAG 定義の整合性検証違反 (未定義ノード参照、循環など)", body = ErrorResponse),
        (status = 422, description = "ノード定義の型不整合 (種別に合わないフィールド、必須フィールドの欠落、未知の `node_type`)", body = ErrorResponse),
        (status = 504, description = "DAG 実行タイムアウト", body = ErrorResponse),
        (status = 503, description = "セッションプール枯渇", body = ErrorResponse),
        (status = 500, description = "推論エンジンまたはサーバー内部障害", body = ErrorResponse)
    )
)]
pub async fn dag_handler(
    State(state): State<Arc<AppState>>,
    ApiJson(mut req): ApiJson<DagRequest>,
) -> Result<impl IntoResponse, ServerError> {
    // 1. DagDefinition DTO からランタイム型への変換 (ハードタイムアウト上限クランプ適用)。
    //    ノード定義の型整合性はデシリアライズ時点で保証済みのため変換は失敗しない。
    let mut dag_def: DagDefinition = req.dag.into();
    let requested_timeout = req.timeout_ms.unwrap_or(dag_def.timeout_ms);
    dag_def.timeout_ms = requested_timeout.min(MAX_DAG_TIMEOUT_MS);

    // ガードレールが書き換える前の、クライアントが指定した段階の説明文を調べる。
    warn_duplicate_score_levels(
        dag_def
            .nodes
            .iter()
            .filter_map(|(node_id, node)| Some((node_id, node.question()?))),
    );

    // 2. ガードレールパイプラインの適用 (OOM 防壁、禁止語 Fast-Fail、特殊トークン無害化、State 線形化)
    //    前処理はノードの質問を書き換えるため、Score 型のラベル復元に必要な元の質問を先に退避する。
    let original_questions = state.guardrail_pipeline.snapshot_score_questions(&dag_def);
    state
        .guardrail_pipeline
        .process_dag(&mut req.state, &mut dag_def, None)?;

    // 3. サニタイズ・線形化済み State テキストの抽出
    //    文字列 State は複製せず借用のまま DAG 実行器へ渡す。
    let state_text = req.state.as_state_text();

    let dag_id = dag_def.dag_id.clone();

    // 4. インプロセス DAG 実行器の呼び出し
    let mut result = state
        .dag_executor
        .execute(&state_text, &dag_def)
        .await
        .map_err(ServerError::Dag)?;

    // 前処理で剥離された Score 型の選択肢ラベルを、クライアントが送信した元のラベルへ復元する。
    state
        .guardrail_pipeline
        .restore_dag_score_labels(&mut result, &original_questions);

    // 5. DAG 固有メトリクス記録 (HTTP メトリクスは `http_metrics_middleware` が計装)
    let status = DagExecutionStatus::from_escalated(result.escalated);
    record_dag_execution(status, result.total_duration_ms / 1000.0);
    tracing::info!(
        dag_id = %dag_id,
        status = status.as_str(),
        duration_ms = result.total_duration_ms,
        "DAG 実行が完了。"
    );

    for (node_id, step) in &result.steps {
        let node_type_str = match step.node_type {
            DagNodeType::Inference => "inference",
            DagNodeType::Branch => "branch",
            DagNodeType::Parallel => "parallel",
            DagNodeType::Escalate => "escalate",
        };
        record_dag_node_execution(node_type_str, step.duration_ms / 1000.0);
        tracing::debug!(
            dag_id = %dag_id,
            node_id = %node_id,
            node_type = node_type_str,
            duration_ms = step.duration_ms,
            "DAG ノードの実行が完了。"
        );
    }

    // 6. レスポンス構築
    let response: DagResponse = result.into();
    Ok((StatusCode::OK, axum::Json(response)))
}
