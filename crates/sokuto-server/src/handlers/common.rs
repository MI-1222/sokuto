//! # 推論ハンドラ共通処理モジュール
//!
//! `POST /v1/systemone` と `POST /v1/systemone/state-batch` は同一のリクエスト型を受け取り、
//! 検証、`X-State-Hash` ヘッダーの解釈、推論サービス呼び出し、共通レスポンスヘッダー生成が共通となる。
//! 本モジュールはそれらを一箇所に集約し、各ハンドラはレスポンス本文の組み立てのみを担う。

use std::sync::Arc;

use axum::http::HeaderMap;
use sokuto_core::identifier::is_symbolic_identifier;
use sokuto_core::schema::{
    Criteria, DecisionRequest, Question, QuestionType, SystemOneRequest, is_duplicated_level,
};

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

/// 説明文がほかの段階と重複する Score の段階数を数える。
///
/// Score 型以外の質問と、段階数が仕様の範囲外の質問は 0 とする。
fn count_duplicate_score_levels(question: &Question) -> usize {
    if question.question_type != QuestionType::Score {
        return 0;
    }
    let Ok(levels) = question.validate_score_list(None) else {
        return 0;
    };
    levels
        .iter()
        .filter(|level| is_duplicated_level(levels.iter().map(String::as_str), level))
        .count()
}

/// 説明文の重複する段階を持つ Score 質問を警告ログに出力する。
///
/// 説明文の内容は出力せず、質問識別子 (DAG ではノード ID) と該当数のみを記録する。
pub(crate) fn warn_duplicate_score_levels<'a>(
    questions: impl IntoIterator<Item = (&'a String, &'a Question)>,
) {
    for (question_id, question) in questions {
        let count = count_duplicate_score_levels(question);
        if count > 0 {
            tracing::warn!(
                question_id = %question_id,
                count,
                "Score の説明文が重複する段階があります。説明文で段階を区別できず、判定の精度が下がる可能性があります。"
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
    warn_duplicate_score_levels(req.questions());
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

    fn score_question(levels: &[&str]) -> Question {
        Question::new_score("評価せよ。", levels.iter().map(|s| s.to_string()).collect())
    }

    #[test]
    fn test_count_duplicate_score_levels_counts_every_duplicated_level() {
        let cases: [(&str, &[&str], usize); 6] = [
            ("重複なし", &["低", "中", "高"], 0),
            ("1 組", &["低", "高", "高"], 2),
            ("3 段階が同じ", &["高", "高", "高"], 3),
            ("2 組", &["低", "高", "低", "高"], 4),
            ("前後の空白の違い", &["高", " 高 "], 2),
            // 段階数が範囲外の質問は、後の検証で拒否される。
            (
                "段階数が上限を超える",
                &["a", "a", "a", "a", "a", "a", "a", "a", "a", "a", "a"],
                0,
            ),
        ];
        for (name, levels, expected) in cases {
            assert_eq!(
                count_duplicate_score_levels(&score_question(levels)),
                expected,
                "{name}"
            );
        }

        // Choice の説明文の重複は数えない。
        let choice = Question::new_choice(
            "分類せよ。",
            IndexMap::from([
                ("a".to_string(), "同じ".to_string()),
                ("b".to_string(), "同じ".to_string()),
            ]),
        );
        assert_eq!(count_duplicate_score_levels(&choice), 0);

        // 型と合わない `criteria` を持つ Noul は数えない。
        let mut noul = score_question(&["高", "高"]);
        noul.question_type = QuestionType::Noul;
        assert_eq!(count_duplicate_score_levels(&noul), 0);
    }

    /// JSON の読み込みで同じ文字列になる段階も、重複として数える。
    #[test]
    fn test_count_duplicate_score_levels_counts_levels_merged_by_deserialization() {
        let cases: [(&str, serde_json::Value); 3] = [
            ("補った添字と利用者の数字", serde_json::json!(["1", null])),
            (
                "キーの順序だけが違うオブジェクト",
                serde_json::json!([{"a": 1, "b": 2}, {"b": 2, "a": 1}]),
            ),
            (
                "配列と同じ内容の文字列",
                serde_json::json!([["x"], "[\"x\"]"]),
            ),
        ];
        for (name, criteria) in cases {
            // キーの順序を保つため、値ではなく JSON の文字列から読み込む。
            let json = format!(
                r#"{{"type": "score", "instructions": "評価せよ。", "criteria": {criteria}}}"#
            );
            let question: Question =
                serde_json::from_str(&json).unwrap_or_else(|err| panic!("{name}: {err}"));
            assert_eq!(count_duplicate_score_levels(&question), 2, "{name}");
        }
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

    #[test]
    fn test_warn_duplicate_score_levels_logs_id_and_count_only() {
        let buffer = LogBuffer::default();
        let writer = buffer.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish();
        let questions = IndexMap::from([
            ("distinct".to_string(), score_question(&["低", "高"])),
            (
                "duplicated".to_string(),
                score_question(&["秘密の説明", "秘密の説明"]),
            ),
        ]);

        tracing::subscriber::with_default(subscriber, || warn_duplicate_score_levels(&questions));

        let log = String::from_utf8(buffer.0.lock().unwrap().clone()).unwrap();
        assert_eq!(log.lines().count(), 1, "{log}");
        assert!(log.contains("WARN"), "{log}");
        assert!(log.contains("question_id=duplicated"), "{log}");
        assert!(log.contains("count=2"), "{log}");
        assert!(!log.contains("秘密の説明"), "{log}");
    }
}
