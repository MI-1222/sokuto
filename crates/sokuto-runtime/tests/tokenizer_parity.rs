//! # Python-Rust トークンパリティ統合テスト
//!
//! Python 側の学習・前処理パイプライン (`train/data/formatter.py`) と
//! Rust 側のランタイムトークナイザー (`sokuto-runtime::JevTokenizer`) において、
//! 同一プロンプトに対する `input_ids` および `op_indices` が 1 トークン単位で
//! 完全に一致することを検証する。
//!
//! 説明文の無い候補の識別子を語に区切る規則は、Python のテストと同じ対応表
//! (`train/data/identifier_split_cases.json`、`identifier_collision_cases.json`) を読み、
//! 両言語が同じ文字列を作ることを確かめる。
//! `criteria` のオブジェクトと配列を JSON 文字列に直す規則も、同じ方法で
//! `train/data/criteria_json_cases.json` と照合する。対応表の検証にはトークナイザーを使わない。

use indexmap::IndexMap;
use serde::Deserialize;
use sokuto_core::identifier::{resolve_choice_criteria, resolve_choice_description};
use sokuto_core::schema::{Criteria, Question};
use sokuto_runtime::JevTokenizer;
use std::path::PathBuf;

/// 候補を単独で見て入力文字列を決める場合の対応表。
const SPLIT_CASES_JSON: &str = include_str!("../../../train/data/identifier_split_cases.json");

/// 質問の全候補を見て入力文字列を決める場合の対応表。
const COLLISION_CASES_JSON: &str =
    include_str!("../../../train/data/identifier_collision_cases.json");

/// 候補ごとの対応表の 1 ケース。
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SplitCase {
    name: String,
    identifier: String,
    /// `null` は説明文の省略を表し、Rust では空文字として扱う。
    description: Option<String>,
    expected: String,
}

/// 衝突の対応表の 1 ケース。
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CollisionCase {
    name: String,
    candidates: Vec<CollisionCandidate>,
}

/// 衝突の対応表の 1 候補。
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CollisionCandidate {
    identifier: String,
    /// `null` は説明文の省略を表し、Rust では空文字として扱う。
    description: Option<String>,
    expected: String,
}

/// `criteria` のオブジェクトと配列を JSON 文字列に直す場合の対応表。
const CRITERIA_JSON_CASES_JSON: &str = include_str!("../../../train/data/criteria_json_cases.json");

/// JSON 文字列化の対応表の 1 ケース。
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CriteriaJsonCase {
    name: String,
    /// リクエストに書くオブジェクトまたは配列の JSON テキスト。
    input_json: String,
    expected: String,
}

/// Score の段階と Choice の説明文が、対応表と同じ JSON 文字列になることを確かめる。
#[test]
fn test_python_parity_criteria_json_case_table() {
    let cases: Vec<CriteriaJsonCase> = serde_json::from_str(CRITERIA_JSON_CASES_JSON)
        .expect("JSON 文字列化の対応表の読み込みに成功すること。");
    assert!(!cases.is_empty(), "対応表が空です。");

    for case in cases {
        // 入力の書式とキーの順序を保つため、JSON テキストのまま埋め込んで読み込む。
        let score: Criteria = serde_json::from_str(&format!("[{}]", case.input_json))
            .unwrap_or_else(|err| panic!("Score の読み込みに失敗しました: {}: {err}", case.name));
        assert_eq!(
            score.as_list().expect("List 形式であること。"),
            std::slice::from_ref(&case.expected),
            "Score のケース: {}",
            case.name
        );

        let choice: Criteria = serde_json::from_str(&format!(r#"{{"a": {}}}"#, case.input_json))
            .unwrap_or_else(|err| panic!("Choice の読み込みに失敗しました: {}: {err}", case.name));
        assert_eq!(
            choice.as_map().expect("Map 形式であること。")["a"],
            case.expected,
            "Choice のケース: {}",
            case.name
        );
    }
}

/// ワークスペース内の default tokenizer.json のパスを取得する。
fn default_tokenizer_path() -> Option<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("models")
        .join("default")
        .join("tokenizer.json");

    if !path.exists() {
        if std::env::var("CI").is_ok() {
            panic!(
                "CI 環境で必須トークナイザーファイルが見つかりません: {:?}",
                path
            );
        }
        eprintln!("スキップ: tokenizer.json が存在しません: {:?}", path);
        return None;
    }

    Some(path)
}

#[test]
fn test_python_parity_choice_question() {
    let Some(path) = default_tokenizer_path() else {
        return;
    };

    let tokenizer = JevTokenizer::from_file(&path).unwrap();

    let mut criteria = IndexMap::new();
    criteria.insert(
        "hardware_defect".to_string(),
        "製品初期不良・無償交換対応".to_string(),
    );
    criteria.insert(
        "pairing_guide".to_string(),
        "ペアリング・接続設定手順の案内".to_string(),
    );
    criteria.insert(
        "driver_update".to_string(),
        "ファームウェア・ドライバ更新の案内".to_string(),
    );

    let question = Question::new_choice(
        "ユーザーの問い合わせ内容から最も適切なサポート対応カテゴリを選択せよ。",
        criteria,
    );
    let state = "昨日届いたキーボードのBluetoothが途切れて全く接続できません。";

    let tokenized = tokenizer.encode_question(state, &question).unwrap();

    // Python 側 (train/data/formatter.py) で実測された期待値。
    let expected_input_ids: Vec<i64> = vec![
        6, 1765, 287, 271, 5347, 21395, 11085, 291, 473, 10200, 83961, 573, 4383, 4697, 6839, 278,
        25, 26996, 496, 287, 271, 18675, 12514, 1864, 362, 4560, 8938, 2321, 1185, 9393, 12615,
        24835, 278, 25, 39806, 287, 271, 102400, 271, 2546, 76509, 312, 33362, 2611, 1185, 271,
        102400, 271, 47071, 312, 4697, 2049, 9451, 34379, 271, 102400, 271, 61605, 312, 32974,
        2802, 34379, 4,
    ];
    let expected_op_indices: Vec<i64> = vec![37, 46, 55];

    assert_eq!(tokenized.input_ids, expected_input_ids);
    assert_eq!(tokenized.op_indices, expected_op_indices);
    assert_eq!(
        tokenized.option_keys,
        vec!["hardware_defect", "pairing_guide", "driver_update"]
    );
}

#[test]
fn test_python_parity_noul_question() {
    let Some(path) = default_tokenizer_path() else {
        return;
    };

    let tokenizer = JevTokenizer::from_file(&path).unwrap();
    let question = Question::new_noul("言明「注文は正常に処理されている」の真偽を判定せよ。");
    let state = "本注文は決済が正常に完了しており、出荷準備段階に移行しています。";

    let tokenized = tokenizer.encode_question(state, &question).unwrap();

    // Python 側で実測された期待値。
    let expected_input_ids: Vec<i64> = vec![
        6, 1765, 287, 271, 686, 4772, 302, 6765, 75669, 7618, 3831, 275, 9362, 3823, 8162, 36512,
        835, 278, 25, 26996, 496, 287, 271, 7116, 2428, 313, 4772, 302, 45520, 3182, 1576, 316,
        291, 87485, 315, 12919, 24835, 278, 25, 39806, 287, 271, 102400, 271, 2023, 310, 3855, 293,
        271, 102400, 271, 19456, 310, 7752, 293, 4,
    ];
    let expected_op_indices: Vec<i64> = vec![42, 49];

    assert_eq!(tokenized.input_ids, expected_input_ids);
    assert_eq!(tokenized.op_indices, expected_op_indices);
    assert_eq!(tokenized.option_keys, vec!["true", "false"]);
}

#[test]
fn test_python_parity_state_priority_truncation() {
    let Some(path) = default_tokenizer_path() else {
        return;
    };

    let tokenizer = JevTokenizer::from_file(&path).unwrap();

    let mut criteria = IndexMap::new();
    criteria.insert("opt_a".to_string(), "第1候補の説明".to_string());
    criteria.insert("opt_b".to_string(), "第2候補の説明".to_string());
    criteria.insert("opt_c".to_string(), "第3候補の説明".to_string());
    criteria.insert("opt_d".to_string(), "第4候補の説明".to_string());

    let question = Question::new_choice("カテゴリを選択せよ。", criteria);
    let long_state = "非常に長いシステムログログログ。".repeat(30);

    let max_len = 96;
    let tokenized = tokenizer
        .encode_question_with_max_len(&long_state, &question, max_len)
        .unwrap();

    // Python 側で実測された期待値。
    let expected_input_ids: Vec<i64> = vec![
        6, 1765, 287, 271, 3000, 5782, 1665, 12169, 12169, 12169, 278, 3000, 5782, 1665, 12169,
        12169, 12169, 278, 3000, 5782, 1665, 12169, 12169, 12169, 278, 3000, 5782, 1665, 12169,
        12169, 12169, 278, 3000, 5782, 1665, 12169, 12169, 12169, 278, 3000, 5782, 1665, 12169,
        12169, 12169, 278, 3000, 5782, 1665, 12169, 12169, 12169, 278, 3000, 5782, 25, 26996, 496,
        287, 271, 9393, 12615, 24835, 278, 25, 39806, 287, 271, 102400, 271, 614, 277, 9904, 11056,
        271, 102400, 271, 614, 279, 9904, 11056, 271, 102400, 271, 614, 289, 9904, 11056, 271,
        102400, 271, 614, 294, 9904, 11056, 4,
    ];
    let expected_op_indices: Vec<i64> = vec![68, 75, 82, 89];

    assert_eq!(tokenized.input_ids, expected_input_ids);
    assert_eq!(tokenized.op_indices, expected_op_indices);
    assert_eq!(tokenized.input_ids.len(), max_len);
    assert_eq!(
        tokenized.option_keys,
        vec!["opt_a", "opt_b", "opt_c", "opt_d"]
    );
}

#[test]
fn test_python_parity_identifier_split_case_table() {
    let cases: Vec<SplitCase> = serde_json::from_str(SPLIT_CASES_JSON).unwrap();
    assert!(!cases.is_empty(), "候補ごとの対応表の読み込みに失敗。");

    for case in cases {
        let description = case.description.unwrap_or_default();
        assert_eq!(
            resolve_choice_description(&case.identifier, &description),
            case.expected,
            "ケース '{}' の入力の解決に失敗。",
            case.name
        );
    }
}

#[test]
fn test_python_parity_identifier_collision_case_table() {
    let cases: Vec<CollisionCase> = serde_json::from_str(COLLISION_CASES_JSON).unwrap();
    assert!(!cases.is_empty(), "衝突の対応表の読み込みに失敗。");

    for case in cases {
        let mut criteria = IndexMap::new();
        let mut expected = Vec::with_capacity(case.candidates.len());
        for candidate in case.candidates {
            let previous = criteria.insert(
                candidate.identifier,
                candidate.description.unwrap_or_default(),
            );
            assert!(
                previous.is_none(),
                "ケース '{}' の識別子の重複が原因で失敗しました。",
                case.name
            );
            expected.push(candidate.expected);
        }

        assert_eq!(
            resolve_choice_criteria(&criteria),
            expected,
            "ケース '{}' の入力の解決に失敗。",
            case.name
        );
    }
}

#[test]
fn test_python_parity_choice_split_identifiers() {
    let Some(path) = default_tokenizer_path() else {
        return;
    };

    let tokenizer = JevTokenizer::from_file(&path).unwrap();

    // 区切る識別子と、区切らない候補 (説明文あり、日本語、記号的) の混在。
    let criteria = IndexMap::from([
        ("activate_my_card".to_string(), String::new()),
        ("lostOrStolen".to_string(), "  ".to_string()),
        ("ATMCard".to_string(), String::new()),
        ("billing.refund-request".to_string(), String::new()),
        ("cat01".to_string(), String::new()),
        ("card_fee".to_string(), "手数料の確認".to_string()),
        ("解約".to_string(), String::new()),
        ("A".to_string(), String::new()),
    ]);
    let question = Question::new_choice("問い合わせの意図を選択せよ。", criteria);
    let state = "カードを紛失したので、利用を止めてください。";

    let tokenized = tokenizer.encode_question(state, &question).unwrap();

    // Python 側 (train/data/formatter.py) で実測された期待値。
    let expected_input_ids: Vec<i64> = vec![
        6, 1765, 287, 271, 20520, 23791, 12824, 275, 1689, 49928, 1051, 278, 25, 26996, 496, 287,
        271, 12514, 69703, 12615, 24835, 278, 25, 39806, 287, 271, 102400, 271, 17596, 434, 3094,
        271, 102400, 2495, 348, 20817, 271, 102400, 340, 381, 3094, 271, 102400, 38082, 18891,
        1412, 271, 102400, 5111, 271, 274, 277, 271, 102400, 271, 8086, 10274, 271, 102400, 271,
        10277, 271, 102400, 419, 4,
    ];
    let expected_op_indices: Vec<i64> = vec![26, 32, 37, 42, 47, 53, 58, 62];

    assert_eq!(tokenized.input_ids, expected_input_ids);
    assert_eq!(tokenized.op_indices, expected_op_indices);
    assert_eq!(
        tokenized.option_keys,
        vec![
            "activate_my_card",
            "lostOrStolen",
            "ATMCard",
            "billing.refund-request",
            "cat01",
            "card_fee",
            "解約",
            "A"
        ]
    );
}

#[test]
fn test_python_parity_choice_collided_identifiers() {
    let Some(path) = default_tokenizer_path() else {
        return;
    };

    let tokenizer = JevTokenizer::from_file(&path).unwrap();

    // 区切った結果どうしの衝突と、説明文との衝突は、元の識別子に戻る。
    let criteria = IndexMap::from([
        ("card_lost".to_string(), String::new()),
        ("activate_my_card".to_string(), String::new()),
        ("cardLost".to_string(), String::new()),
        ("other".to_string(), "pin block".to_string()),
        ("pin_block".to_string(), String::new()),
    ]);
    let question = Question::new_choice("問い合わせの意図を選択せよ。", criteria);
    let state = "カードを紛失したので、利用を止めてください。";

    let tokenized = tokenizer.encode_question(state, &question).unwrap();

    // Python 側 (train/data/formatter.py) で実測された期待値。
    let expected_input_ids: Vec<i64> = vec![
        6, 1765, 287, 271, 20520, 23791, 12824, 275, 1689, 49928, 1051, 278, 25, 26996, 496, 287,
        271, 12514, 69703, 12615, 24835, 278, 25, 39806, 287, 271, 102400, 3094, 290, 42204, 271,
        102400, 271, 17596, 434, 3094, 271, 102400, 3094, 44758, 271, 102400, 16693, 2629, 271,
        102400, 16693, 290, 3003, 4,
    ];
    let expected_op_indices: Vec<i64> = vec![26, 31, 37, 41, 45];

    assert_eq!(tokenized.input_ids, expected_input_ids);
    assert_eq!(tokenized.op_indices, expected_op_indices);
    assert_eq!(
        tokenized.option_keys,
        vec![
            "card_lost",
            "activate_my_card",
            "cardLost",
            "other",
            "pin_block"
        ]
    );
}
