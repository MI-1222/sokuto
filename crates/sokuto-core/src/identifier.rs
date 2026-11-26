//! # Choice 候補の入力解決モジュール
//!
//! ## 概要
//! Choice の各候補について、モデルの入力で `[OP]` の後に置く文字列を決める。
//! 説明文の無い英語の識別子 (`activate_my_card`) は、空白区切りの小文字の語の並び
//! (`activate my card`) に直して、説明文の代わりに使う。
//! 学習側の `train/data/identifier.py` と同じ規則であり、変更する場合は両方を合わせる。
//!
//! ## 区切りの対象
//! 次の条件をすべて満たす候補の識別子だけを区切る。
//!
//! - 説明文が空か、空白のみ。
//! - 識別子が ASCII だけからなる。
//! - 識別子が記号的でない ([`is_symbolic_identifier`] が偽)。
//!
//! ## 区切る位置
//! - `_`、`-`、`.`、空白 (区切りの文字は結果に残らない)。
//! - 小文字から大文字への境目 (`lostOrStolen` → `lost or stolen`)。
//! - 大文字の連続の終わり (`ATMCard` → `atm card`)。複数形の略語も同じ規則で区切る (`ATMs` → `at ms`)。
//! - 英字と数字の境目 (`cat01` → `cat 01`、`3ds` → `3 ds`)。
//!
//! ## 衝突の扱い
//! 区切った結果が、同じ質問の別の候補の入力と完全に一致する場合は、区切らずに元の識別子を使う
//! ([`resolve_choice_criteria`])。

use std::borrow::Cow;
use std::collections::HashMap;

use indexmap::IndexMap;

/// 英字を含んでいても記号的とみなす、識別子の最大の文字数。
const SYMBOLIC_MAX_LENGTH: usize = 2;

/// 候補識別子が記号的で、意味を読み取れないかを判定する。
///
/// 前後の空白を除いた識別子が ASCII のみで、かつ 2 文字以下か英字を含まない場合に、
/// 記号的とみなす (`A`、`q1`、`1`、`10` など)。
/// 日本語の識別子と、3 文字以上で英字を含む識別子は、意味を持つとみなす。
///
/// # 引数
/// - `identifier`: 候補識別子。
///
/// # 戻り値
/// 記号的なら `true`。前後の空白を除いた後に ASCII 以外の文字が残る識別子は `false`。
pub fn is_symbolic_identifier(identifier: &str) -> bool {
    let trimmed = identifier.trim();
    trimmed.is_ascii()
        && (trimmed.chars().count() <= SYMBOLIC_MAX_LENGTH
            || !trimmed.chars().any(|c| c.is_ascii_alphabetic()))
}

/// 説明文の無い候補で、識別子を区切る対象かを判定する。
///
/// ASCII かどうかは、前後の空白を除かずに調べる。
fn is_split_target(identifier: &str, description: &str) -> bool {
    description.trim().is_empty() && identifier.is_ascii() && !is_symbolic_identifier(identifier)
}

/// `previous` と `current` の間が、区切りの文字を挟まない語の境目かを判定する。
fn is_word_boundary(previous: char, current: char, next: Option<char>) -> bool {
    let lower_to_upper = previous.is_ascii_lowercase() && current.is_ascii_uppercase();
    // `ATMCard` の `M` と `C` の間のように、次の語の頭文字の手前で区切る。
    let acronym_end = previous.is_ascii_uppercase()
        && current.is_ascii_uppercase()
        && next.is_some_and(|c| c.is_ascii_lowercase());
    let letter_to_digit = previous.is_ascii_alphabetic() && current.is_ascii_digit();
    let digit_to_letter = previous.is_ascii_digit() && current.is_ascii_alphabetic();
    lower_to_upper || acronym_end || letter_to_digit || digit_to_letter
}

/// ASCII の識別子を語に区切り、小文字にする。
///
/// 結果は半角空白 1 つで区切り、前後に空白を含まない。
/// 区切りの文字と語の境目のほかの記号は、そのまま残す。
fn split_identifier(identifier: &str) -> String {
    let mut words = String::with_capacity(identifier.len());
    let mut previous = None;
    let mut needs_space = false;
    let mut chars = identifier.chars().peekable();

    while let Some(current) = chars.next() {
        if matches!(current, '_' | '-' | '.') || current.is_whitespace() {
            needs_space = true;
        } else {
            if previous.is_some_and(|p| is_word_boundary(p, current, chars.peek().copied())) {
                needs_space = true;
            }
            if needs_space && !words.is_empty() {
                words.push(' ');
            }
            needs_space = false;
            // 境目の判定は元の大小文字で行うため、小文字化は出力の時点で行う。
            words.push(current.to_ascii_lowercase());
        }
        previous = Some(current);
    }

    words
}

/// 候補を単独で見て、モデルの入力にする文字列を決める。
///
/// 同じ質問の他の候補との衝突は調べないため、質問の入力を組み立てる場合は
/// [`resolve_choice_criteria`] を使う。
///
/// # 引数
/// - `identifier`: 候補識別子。
/// - `description`: 候補の説明文。省略は空文字で表す。
///
/// # 戻り値
/// 説明文が空白以外の文字を含めば、説明文をそのまま返す。
/// 空で、識別子が区切りの対象なら、区切った識別子を返す。
/// それ以外は、識別子をそのまま返す。
pub fn resolve_choice_description<'a>(identifier: &'a str, description: &'a str) -> Cow<'a, str> {
    if is_split_target(identifier, description) {
        Cow::Owned(split_identifier(identifier))
    } else if description.trim().is_empty() {
        Cow::Borrowed(identifier)
    } else {
        Cow::Borrowed(description)
    }
}

/// 質問の全候補を見て、候補ごとのモデルの入力にする文字列を決める。
///
/// [`resolve_choice_description`] の結果を基にする。
/// 区切った識別子が、別の候補の入力 (区切った識別子、説明文、区切らない識別子) と
/// 完全に一致する場合は、区切られる側を元の識別子に戻す。
/// 区切りの対象でない候補の入力は変えないため、元から同じ入力の候補は重なったままになる。
///
/// # 引数
/// - `criteria`: 候補識別子と説明文の順序付きマップ。
///
/// # 戻り値
/// `criteria` と同じ順序の、候補ごとの入力文字列。
pub fn resolve_choice_criteria(criteria: &IndexMap<String, String>) -> Vec<Cow<'_, str>> {
    let inputs: Vec<Cow<'_, str>> = criteria
        .iter()
        .map(|(identifier, description)| resolve_choice_description(identifier, description))
        .collect();

    let mut occurrences: HashMap<&str, usize> = HashMap::with_capacity(inputs.len());
    for input in &inputs {
        *occurrences.entry(input.as_ref()).or_default() += 1;
    }

    // 戻した識別子が、別の区切った結果と新たに衝突することは無い。
    // 一致する場合、その識別子は区切っても変わらない形であり、最初の集計で衝突に含まれる。
    criteria
        .iter()
        .zip(&inputs)
        .map(|((identifier, description), input)| {
            if is_split_target(identifier, description) && occurrences[input.as_ref()] > 1 {
                Cow::Borrowed(identifier.as_str())
            } else {
                input.clone()
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(識別子と説明文の組, 期待する入力の列)` の形の衝突ケース。
    type CollisionCase = (
        &'static str,
        &'static [(&'static str, &'static str)],
        &'static [&'static str],
    );

    fn assert_criteria_cases(cases: &[CollisionCase]) {
        for (name, entries, expected) in cases {
            let criteria: IndexMap<String, String> = entries
                .iter()
                .map(|(key, description)| (key.to_string(), description.to_string()))
                .collect();
            let actual = resolve_choice_criteria(&criteria);
            assert_eq!(actual, *expected, "ケース '{name}' の入力の解決に失敗。");
        }
    }

    #[test]
    fn test_is_symbolic_identifier_accepts_symbolic() {
        for identifier in [
            "A",
            "b",
            "q1",
            "1",
            "10",
            "123",
            "-",
            "",
            "___",
            "1_000",
            " A ",
            "\u{3000}A\u{3000}",
            "\tab\n",
        ] {
            assert!(
                is_symbolic_identifier(identifier),
                "{identifier:?} の記号判定に失敗。"
            );
        }
    }

    #[test]
    fn test_is_symbolic_identifier_rejects_meaningful() {
        for identifier in [
            "activate_my_card",
            "tech_support",
            "yes",
            "abc",
            "a_b",
            "高",
            "解約",
            "緊急度1",
            "é",
            "\u{1c}ab",
        ] {
            assert!(
                !is_symbolic_identifier(identifier),
                "{identifier:?} の意味のある識別子の判定に失敗。"
            );
        }
    }

    #[test]
    fn test_resolve_choice_description_splits_blank_ascii_identifier() {
        let cases = [
            ("activate_my_card", "activate my card"),
            ("lost-or-stolen-card", "lost or stolen card"),
            ("billing.refund_request", "billing refund request"),
            ("Card Arrival", "card arrival"),
            (
                "card\tlost\nor\u{b}stolen\u{c}phone\rnow",
                "card lost or stolen phone now",
            ),
            ("card__-. lost", "card lost"),
            ("_card_lost_", "card lost"),
            (" card_lost ", "card lost"),
            ("lostOrStolen", "lost or stolen"),
            ("LostCard", "lost card"),
            ("getACard", "get a card"),
            ("ATMCard", "atm card"),
            ("getATMCard", "get atm card"),
            ("cardPIN", "card pin"),
            ("ATMs", "at ms"),
            ("PIN_BLOCKED", "pin blocked"),
            ("REFUND", "refund"),
            ("cat01", "cat 01"),
            ("3dsAuth", "3 ds auth"),
            ("OAuth2Token", "o auth 2 token"),
            ("v2API", "v 2 api"),
            ("refund", "refund"),
            ("card/lost", "card/lost"),
            ("Fee(ATM)", "fee(atm)"),
            ("card\u{1c}lost", "card\u{1c}lost"),
            ("a_b", "a b"),
            ("q10", "q 10"),
            ("aBc", "a bc"),
            ("ABc", "a bc"),
        ];
        for (identifier, expected) in cases {
            assert_eq!(
                resolve_choice_description(identifier, ""),
                expected,
                "{identifier:?} の分割に失敗。"
            );
        }
    }

    #[test]
    fn test_resolve_choice_description_treats_unicode_whitespace_as_blank() {
        for description in ["", "  \t\n", "\u{3000}", "\u{a0}\u{85}"] {
            assert_eq!(
                resolve_choice_description("activate_my_card", description),
                "activate my card",
                "説明文 {description:?} の空欄判定に失敗。"
            );
        }
    }

    #[test]
    fn test_resolve_choice_description_keeps_non_blank_description() {
        for description in ["カードを有効化したい", "  説明  ", "newCard_v2", "\u{1c}"]
        {
            assert_eq!(
                resolve_choice_description("activate_my_card", description),
                description,
                "説明文 {description:?} の保持に失敗。"
            );
        }
    }

    #[test]
    fn test_resolve_choice_description_keeps_untargeted_identifier() {
        for identifier in [
            "A",
            "q1",
            "AB",
            "1_000",
            "___",
            "",
            " A ",
            "解約",
            "緊急度1",
            "PIN_ロック",
            "ＡＴＭ_Card",
            "\u{3000}card_lost",
            "café_menu",
        ] {
            assert_eq!(
                resolve_choice_description(identifier, ""),
                identifier,
                "{identifier:?} の保持に失敗。"
            );
        }
    }

    #[test]
    fn test_resolve_choice_criteria_splits_candidates_without_collision() {
        assert_criteria_cases(&[
            ("空のマップ", &[], &[]),
            ("候補が 1 件", &[("card_lost", "")], &["card lost"]),
            (
                "衝突の無い複数候補は順序を保って区切る",
                &[
                    ("lostCard", ""),
                    ("activate_my_card", ""),
                    ("fee", "手数料の確認"),
                    ("A", ""),
                    ("解約", ""),
                ],
                &["lost card", "activate my card", "手数料の確認", "A", "解約"],
            ),
            (
                "説明文が識別子と同じでも、区切った結果と違えば区切る",
                &[("other", "card_lost"), ("card_lost", "")],
                &["card_lost", "card lost"],
            ),
            (
                "大小文字だけが違う説明文は衝突しない",
                &[("other", "Card lost"), ("card_lost", "")],
                &["Card lost", "card lost"],
            ),
            (
                "前後の空白だけが違う説明文は衝突しない",
                &[("other", "card lost "), ("card_lost", "")],
                &["card lost ", "card lost"],
            ),
            (
                "説明文のある候補の識別子は、衝突の比較に使わない",
                &[("card_lost", "紛失の届け出"), ("cardLost", "")],
                &["紛失の届け出", "card lost"],
            ),
            (
                "説明文のある記号的な識別子は、衝突の比較に使わない",
                &[("a", "別の説明"), ("a__", "")],
                &["別の説明", "a"],
            ),
            (
                "区切りの対象でない候補どうしの重複は、ほかの候補に影響しない",
                &[("x", "同じ説明"), ("y", "同じ説明"), ("card_lost", "")],
                &["同じ説明", "同じ説明", "card lost"],
            ),
        ]);
    }

    #[test]
    fn test_resolve_choice_criteria_reverts_collided_candidates() {
        assert_criteria_cases(&[
            (
                "区切った結果が同じ 2 候補は両方を戻し、ほかは区切る",
                &[
                    ("card_lost", ""),
                    ("activate_my_card", ""),
                    ("cardLost", ""),
                ],
                &["card_lost", "activate my card", "cardLost"],
            ),
            (
                "入力の順序を入れ替えても同じ結果になる",
                &[
                    ("cardLost", ""),
                    ("activate_my_card", ""),
                    ("card_lost", ""),
                ],
                &["cardLost", "activate my card", "card_lost"],
            ),
            (
                "3 候補の衝突はすべて戻す",
                &[("card_lost", ""), ("card-lost", ""), ("CardLost", "")],
                &["card_lost", "card-lost", "CardLost"],
            ),
            (
                "複数の衝突の組を、それぞれ戻す",
                &[
                    ("card_lost", ""),
                    ("pin_block", ""),
                    ("cardLost", ""),
                    ("pinBlock", ""),
                    ("top_up", ""),
                ],
                &["card_lost", "pin_block", "cardLost", "pinBlock", "top up"],
            ),
            (
                "区切った結果と同じ形の識別子を持つ候補とも衝突する",
                &[("card lost", ""), ("card_lost", "")],
                &["card lost", "card_lost"],
            ),
            (
                "説明文と一致する場合は、区切られる側を戻す",
                &[("other", "card lost"), ("card_lost", "")],
                &["card lost", "card_lost"],
            ),
            (
                "記号的な識別子と一致する場合は、区切られる側を戻す",
                &[("a", ""), ("a__", "")],
                &["a", "a__"],
            ),
            (
                "元の識別子が相手の入力と同じ場合は、重なったままになる",
                &[("activate", ""), ("other", "activate")],
                &["activate", "activate"],
            ),
            (
                "区切った候補どうしの衝突で戻した識別子が、説明文と同じ場合も重なったままになる",
                &[("card_lost", ""), ("cardLost", ""), ("other", "card_lost")],
                &["card_lost", "cardLost", "card_lost"],
            ),
        ]);
    }
}
