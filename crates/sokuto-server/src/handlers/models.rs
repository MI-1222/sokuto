//! # モデル一覧エンドポイントモジュール
//!
//! `GET /v1/models` を提供する。
//! sokuto は 1 つのサーバーで 1 つのモデルを配信するため、一覧は常に 1 件である。

use std::sync::Arc;

use axum::extract::State;
use axum::response::IntoResponse;
use serde::Serialize;
use utoipa::ToSchema;

use crate::state::AppState;

/// 利用可能なモデル 1 件のメタデータ。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, ToSchema)]
pub struct ModelMetadata {
    /// 推論リクエストの `model` に指定できるモデル名。
    #[schema(example = "sokuto-ja-310m-int8")]
    pub name: String,
    /// モデルの説明文。
    pub description: String,
    /// モデルの公開日(`YYYY-MM-DD`)。起動時に指定されなかった場合は省略される。
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(example = "2026-09-15")]
    pub release_date: Option<String>,
}

/// 利用可能なモデルの一覧。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, ToSchema)]
pub struct ModelMetadataList {
    /// 利用可能なモデル。
    pub models: Vec<ModelMetadata>,
}

impl ModelMetadataList {
    /// アプリケーション状態から、配信中のモデル 1 件の一覧を構築する。
    ///
    /// # 引数
    /// - `state`: アプリケーション共有状態。
    pub fn from_state(state: &AppState) -> Self {
        Self {
            models: vec![ModelMetadata {
                name: state.model_name.clone(),
                description: state.model_description.clone(),
                release_date: state.model_release_date.clone(),
            }],
        }
    }
}

/// 配信中のモデルの一覧を返すエンドポイント。
///
/// 応答の `name` は、推論応答の `model` と同じ値である。
#[utoipa::path(
    get,
    path = "/v1/models",
    tag = "Inference",
    responses(
        (status = 200, description = "配信中のモデルの一覧", body = ModelMetadataList)
    )
)]
pub async fn models_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    axum::Json(ModelMetadataList::from_state(&state))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_list_with_release_date_serializes() {
        let list = ModelMetadataList {
            models: vec![ModelMetadata {
                name: "sokuto-ja-310m-int8".to_string(),
                description: "説明文。".to_string(),
                release_date: Some("2026-09-15".to_string()),
            }],
        };
        let json = serde_json::to_value(&list).unwrap();
        assert_eq!(
            json,
            serde_json::json!({
                "models": [{
                    "name": "sokuto-ja-310m-int8",
                    "description": "説明文。",
                    "release_date": "2026-09-15"
                }]
            })
        );
    }

    #[test]
    fn test_release_date_is_omitted_when_absent() {
        let list = ModelMetadataList {
            models: vec![ModelMetadata {
                name: "sokuto".to_string(),
                description: "説明文。".to_string(),
                release_date: None,
            }],
        };
        let json = serde_json::to_value(&list).unwrap();
        assert!(json["models"][0].get("release_date").is_none());
    }
}
