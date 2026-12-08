//! # プロンプト書式化モジュール
//!
//! Jev を参考にした形式の質問仕様 (`Question`) から、Python 学習パイプラインと
//! 完全一致するプロンプトパーツおよび候補キー列を構築する。

use sokuto_core::contract::model_spec::{
    MAX_NUM_OPTIONS, MAX_SCORE_LEVELS, MIN_NUM_OPTIONS, MIN_SCORE_LEVELS, TOKEN_OPTION_MARKER,
};
use sokuto_core::identifier::resolve_choice_criteria;
use sokuto_core::schema::{Criteria, Question, QuestionType};

use crate::error::{PipelineError, Result};

/// 固定プレフィックス文字列。
pub const PREFIX_STATE: &str = "State: ";

/// フォーマット済みのプロンプトパーツ構造体。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormattedPrompt {
    /// プレフィックス文字列 (`"State: "`)。
    pub prefix: &'static str,
    /// サフィックス文字列 (`"\nInstructions: ...\nCriteria: [OP] ..."` 等)。
    pub suffix: String,
    /// プロンプト出現順に整列した候補識別子リスト。
    pub option_keys: Vec<String>,
}

/// 質問仕様からフォーマット済みプロンプトパーツを生成する。
///
/// # 挙動仕様
/// - **Choice 型**: `Criteria::Map` の要素順序を保持し、各記述の先頭に `[OP]` を付与して半角スペースで結合する。説明文が空の候補は、候補識別子を記述として用いる。ASCII の記号的でない識別子は語に区切る (規則と衝突の扱いは `sokuto_core::identifier`)。候補キーは元の識別子のまま保持する。
/// - **Score 型**: `Criteria::List` の段階順序を保持し、各段階の先頭に `[OP]` を付与して半角スペースで結合する。候補キーは `"0"`, `"1"`, ... とする。
/// - **Noul 型**: 暗黙の真偽2候補 `"[OP] 真 (True) [OP] 偽 (False)"` を展開し、候補キーは `["true", "false"]` とする。
///
/// # エラー
/// 質問の整合性検証(候補数範囲、対応する Criteria 形式)に違反した場合は `PipelineError` を返却する。
pub fn format_prompt(question: &Question) -> Result<FormattedPrompt> {
    match question.question_type {
        QuestionType::Choice => {
            let criteria = question.criteria.as_ref().ok_or_else(|| {
                PipelineError::InvalidQuestion(
                    "Choice 型には Criteria::Map が必須です。".to_string(),
                )
            })?;

            let map = match criteria {
                Criteria::Map(map) => map,
                _ => {
                    return Err(PipelineError::InvalidQuestion(
                        "Choice 型には Criteria::Map が指定される必要があります。".to_string(),
                    ));
                }
            };

            let count = map.len();
            if !(MIN_NUM_OPTIONS..=MAX_NUM_OPTIONS).contains(&count) {
                return Err(PipelineError::InvalidQuestion(format!(
                    "Choice 型の候補数は {MIN_NUM_OPTIONS}〜{MAX_NUM_OPTIONS} 件である必要がありますが、{count} 件指定されました。"
                )));
            }

            let mut option_keys = Vec::with_capacity(count);
            let mut criteria_parts = Vec::with_capacity(count);

            for (key, input) in map.keys().zip(resolve_choice_criteria(map)) {
                option_keys.push(key.clone());
                criteria_parts.push(format!("{TOKEN_OPTION_MARKER} {input}"));
            }

            let criteria_text = criteria_parts.join(" ");
            let suffix = format!(
                "\nInstructions: {}\nCriteria: {}",
                question.instructions, criteria_text
            );

            Ok(FormattedPrompt {
                prefix: PREFIX_STATE,
                suffix,
                option_keys,
            })
        }
        QuestionType::Score => {
            let criteria = question.criteria.as_ref().ok_or_else(|| {
                PipelineError::InvalidQuestion(
                    "Score 型には Criteria::List が必須です。".to_string(),
                )
            })?;

            let list = match criteria {
                Criteria::List(list) => list,
                _ => {
                    return Err(PipelineError::InvalidQuestion(
                        "Score 型には Criteria::List が指定される必要があります。".to_string(),
                    ));
                }
            };

            let count = list.len();
            if !(MIN_SCORE_LEVELS..=MAX_SCORE_LEVELS).contains(&count) {
                return Err(PipelineError::InvalidQuestion(format!(
                    "Score 型の段階数は {MIN_SCORE_LEVELS}〜{MAX_SCORE_LEVELS} 段階である必要がありますが、{count} 段階指定されました。"
                )));
            }

            let mut option_keys = Vec::with_capacity(count);
            let mut criteria_parts = Vec::with_capacity(count);

            for (i, desc) in list.iter().enumerate() {
                option_keys.push(i.to_string());
                criteria_parts.push(format!("{TOKEN_OPTION_MARKER} {desc}"));
            }

            let criteria_text = criteria_parts.join(" ");
            let suffix = format!(
                "\nInstructions: {}\nCriteria: {}",
                question.instructions, criteria_text
            );

            Ok(FormattedPrompt {
                prefix: PREFIX_STATE,
                suffix,
                option_keys,
            })
        }
        QuestionType::Noul => {
            let option_keys = vec!["true".to_string(), "false".to_string()];
            let criteria_text =
                format!("{TOKEN_OPTION_MARKER} 真 (True) {TOKEN_OPTION_MARKER} 偽 (False)");
            let suffix = format!(
                "\nInstructions: {}\nCriteria: {}",
                question.instructions, criteria_text
            );

            Ok(FormattedPrompt {
                prefix: PREFIX_STATE,
                suffix,
                option_keys,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use indexmap::IndexMap;

    #[test]
    fn test_format_prompt_choice() {
        let mut criteria = IndexMap::new();
        criteria.insert("activate".to_string(), "カードの有効化".to_string());
        criteria.insert("status".to_string(), "配送状況の確認".to_string());

        let question = Question::new_choice("意図を分類せよ。", criteria);
        let formatted = format_prompt(&question).unwrap();

        assert_eq!(formatted.prefix, "State: ");
        assert_eq!(formatted.option_keys, vec!["activate", "status"]);
        assert!(formatted.suffix.contains("Instructions: 意図を分類せよ。"));
        assert!(
            formatted
                .suffix
                .contains("Criteria: [OP] カードの有効化 [OP] 配送状況の確認")
        );
    }

    #[test]
    fn test_format_prompt_choice_uses_key_for_empty_description() {
        let mut criteria = IndexMap::new();
        criteria.insert("activate".to_string(), "カードの有効化".to_string());
        criteria.insert("status".to_string(), String::new());
        criteria.insert("other".to_string(), "  ".to_string());

        let question = Question::new_choice("意図を分類せよ。", criteria);
        let formatted = format_prompt(&question).unwrap();

        assert_eq!(formatted.option_keys, vec!["activate", "status", "other"]);
        assert!(
            formatted
                .suffix
                .contains("Criteria: [OP] カードの有効化 [OP] status [OP] other")
        );
    }

    #[test]
    fn test_format_prompt_choice_splits_identifier_for_empty_description() {
        let criteria = IndexMap::from([
            ("activate_my_card".to_string(), String::new()),
            ("lostOrStolen".to_string(), "  ".to_string()),
            ("card_fee".to_string(), "手数料の確認".to_string()),
            ("解約".to_string(), String::new()),
            ("A".to_string(), String::new()),
        ]);

        let question = Question::new_choice("意図を分類せよ。", criteria);
        let formatted = format_prompt(&question).unwrap();

        assert_eq!(
            formatted.suffix,
            "\nInstructions: 意図を分類せよ。\nCriteria: [OP] activate my card [OP] lost or stolen [OP] 手数料の確認 [OP] 解約 [OP] A"
        );
        // 応答のキーになる候補識別子は、区切らない。
        assert_eq!(
            formatted.option_keys,
            vec!["activate_my_card", "lostOrStolen", "card_fee", "解約", "A"]
        );
    }

    #[test]
    fn test_format_prompt_choice_keeps_identifiers_on_collision() {
        let criteria = IndexMap::from([
            ("card_lost".to_string(), String::new()),
            ("cardLost".to_string(), String::new()),
            ("top_up".to_string(), String::new()),
        ]);

        let question = Question::new_choice("意図を分類せよ。", criteria);
        let formatted = format_prompt(&question).unwrap();

        assert_eq!(
            formatted.suffix,
            "\nInstructions: 意図を分類せよ。\nCriteria: [OP] card_lost [OP] cardLost [OP] top up"
        );
        assert_eq!(
            formatted.option_keys,
            vec!["card_lost", "cardLost", "top_up"]
        );
    }

    #[test]
    fn test_format_prompt_score() {
        let criteria = vec![
            "極めて不満".to_string(),
            "不満".to_string(),
            "満足".to_string(),
            "大変満足".to_string(),
        ];
        let question = Question::new_score("顧客満足度を評価せよ。", criteria);
        let formatted = format_prompt(&question).unwrap();

        assert_eq!(formatted.prefix, "State: ");
        assert_eq!(formatted.option_keys, vec!["0", "1", "2", "3"]);
        assert!(
            formatted
                .suffix
                .contains("Instructions: 顧客満足度を評価せよ。")
        );
        assert!(
            formatted
                .suffix
                .contains("Criteria: [OP] 極めて不満 [OP] 不満 [OP] 満足 [OP] 大変満足")
        );
    }

    #[test]
    fn test_format_prompt_noul() {
        let question = Question::new_noul("この言明は妥当であるか判定せよ。");
        let formatted = format_prompt(&question).unwrap();

        assert_eq!(formatted.prefix, "State: ");
        assert_eq!(formatted.option_keys, vec!["true", "false"]);
        assert!(
            formatted
                .suffix
                .contains("Instructions: この言明は妥当であるか判定せよ。")
        );
        assert!(
            formatted
                .suffix
                .contains("Criteria: [OP] 真 (True) [OP] 偽 (False)")
        );
    }

    #[test]
    fn test_format_prompt_invalid_choice_empty() {
        let question = Question::new_choice("空の候補", IndexMap::new());
        assert!(format_prompt(&question).is_err());
    }

    #[test]
    fn test_format_prompt_invalid_score_count() {
        let question = Question::new_score("1段階のみ", vec!["評価".to_string()]);
        assert!(format_prompt(&question).is_err());
    }
}
