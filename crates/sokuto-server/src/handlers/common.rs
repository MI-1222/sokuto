//! # 推論ハンドラ共通処理モジュール
//!
//! `POST /v1/systemone` と `POST /v1/systemone/state-batch` は同一のリクエスト型を受け取り、
//! 検証、`X-State-Hash` ヘッダーの解釈、推論サービス呼び出し、共通レスポンスヘッダー生成が共通となる。
//! 本モジュールはそれらを一箇所に集約し、各ハンドラはレスポンス本文の組み立てのみを担う。

use std::sync::Arc;

use axum::http::HeaderMap;
use sokuto_core::schema::{Criteria, DecisionRequest, Question, QuestionType, SystemOneRequest};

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

/// 候補識別子が記号的で、意味を読み取れないかを判定する。
///
/// ASCII のみで構成され、かつ 2 文字以下または英字を含まない識別子 (`A`、`q1`、`1`、`10` など) を
/// 記号的とみなす。日本語の識別子と、3 文字以上の英字を含む識別子は、意味を持つとみなす。
fn is_symbolic_identifier(identifier: &str) -> bool {
    let trimmed = identifier.trim();
    trimmed.is_ascii()
        && (trimmed.chars().count() <= 2 || !trimmed.chars().any(|c| c.is_ascii_alphabetic()))
}

/// 説明文が空で、候補識別子も記号的な Choice の候補数を数える。
///
/// このような候補は、入力から意味を読み取る手がかりが無いため、判定が偶然の水準になる。
fn count_uninterpretable_choices(question: &Question) -> usize {
    if question.question_type != QuestionType::Choice {
        return 0;
    }
    let Some(Criteria::Map(map)) = &question.criteria else {
        return 0;
    };
    map.iter()
        .filter(|(key, description)| description.trim().is_empty() && is_symbolic_identifier(key))
        .count()
}

/// 意味を読み取れない候補を持つ Choice 質問を警告ログに出力する。
///
/// 候補の内容は出力せず、質問識別子と該当数のみを記録する。
fn warn_uninterpretable_choices(req: &SystemOneRequest) {
    for (question_id, question) in req.questions() {
        let count = count_uninterpretable_choices(question);
        if count > 0 {
            tracing::warn!(
                question_id = %question_id,
                count,
                "説明文が空で、識別子も記号的な候補があります。入力から意味を読み取れず、判定の精度が下がる可能性があります。"
            );
        }
    }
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
    warn_uninterpretable_choices(&req);
    let client_hash = resolve_client_state_hash(headers, &req);
    let output = InferenceService::new(state)
        .execute(req, client_hash)
        .await?;
    Ok((output.to_headers(), output))
}

#[cfg(test)]
mod tests {
    use super::*;
    use indexmap::IndexMap;

    #[test]
    fn test_is_symbolic_identifier_classifies_identifiers() {
        for symbolic in ["A", "b", "q1", "1", "10", "123", "-", " A "] {
            assert!(is_symbolic_identifier(symbolic), "{symbolic}");
        }
        for meaningful in [
            "activate_my_card",
            "tech_support",
            "yes",
            "高",
            "解約",
            "緊急度1",
        ] {
            assert!(!is_symbolic_identifier(meaningful), "{meaningful}");
        }
    }

    #[test]
    fn test_count_uninterpretable_choices_counts_matching_candidates() {
        let criteria = IndexMap::from([
            ("A".to_string(), String::new()),
            ("B".to_string(), "  ".to_string()),
            ("C".to_string(), "説明あり".to_string()),
            ("activate_my_card".to_string(), String::new()),
        ]);
        let choice = Question::new_choice("分類せよ。", criteria);
        assert_eq!(count_uninterpretable_choices(&choice), 2);

        let noul = Question::new_noul("真偽を判定せよ。");
        assert_eq!(count_uninterpretable_choices(&noul), 0);

        let score = Question::new_score("評価せよ。", vec!["低".to_string(), "高".to_string()]);
        assert_eq!(count_uninterpretable_choices(&score), 0);
    }
}
