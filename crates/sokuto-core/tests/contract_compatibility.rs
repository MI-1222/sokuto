//! # 成果物引き渡し契約の整合性テスト
//!
//! Python 側で出力される典型的な `calibration.json` と、ONNX テンソル仕様、
//! 契約の版の判定が正しく解決・検証できることをテストする。

use serde_json::json;
use sokuto_core::{
    CalibrationConfig, ContractVersion, CoreError, METADATA_KEY_CONTRACT_VERSION,
    ModelInputDimensions, QuestionType, TENSOR_ATTENTION_MASK, TENSOR_INPUT_IDS, TENSOR_LOGITS,
    TENSOR_OP_INDICES, TENSOR_QUESTION_TYPE, TOKEN_OPTION_MARKER, question_type_id,
};

/// 旧構成の単一モデルが持つ入力テンソル名。
const V1_INPUTS: [&str; 3] = ["input_ids", "attention_mask", "op_indices"];

/// 質問の型の入力を持つ単一モデルの入力テンソル名。
const V2_INPUTS: [&str; 4] = ["input_ids", "attention_mask", "op_indices", "question_type"];

/// 分離構成の質問側モデルのうち、質問の型の入力を持たないものの入力テンソル名。
const V1_QUERY_INPUTS: [&str; 5] = [
    "state_hidden_states",
    "state_mask",
    "query_ids",
    "query_mask",
    "op_indices",
];

/// 分離構成の質問側モデルのうち、質問の型の入力を持つものの入力テンソル名。
const V2_QUERY_INPUTS: [&str; 6] = [
    "state_hidden_states",
    "state_mask",
    "query_ids",
    "query_mask",
    "op_indices",
    "question_type",
];

/// 版を判定し、続けて読み込みの可否を確かめる。
///
/// 推論エンジンがモデルを読み込むときと同じ順で、公開 API を呼ぶ。
fn judge_contract(
    input_names: &[&str],
    declared_version: Option<&str>,
    allow_contract_v1: bool,
) -> Result<ContractVersion, CoreError> {
    let version = ContractVersion::detect(input_names, declared_version)?;
    version.ensure_loadable(allow_contract_v1)?;
    Ok(version)
}

/// Python の CalibrationConfig が出力する JSON 形式との互換性テスト。
#[test]
fn test_python_calibration_json_compatibility() {
    let raw_json = json!({
        "version": "1.0",
        "default_temperature": 1.0,
        "temperature_map": {
            "choice": {
                "2": 1.05,
                "3-5": 1.12,
                "6-10": 1.20,
                "11+": 1.35
            },
            "score": {
                "2-5": 1.00,
                "6-10": 1.08
            },
            "noul": 0.95
        }
    });

    let json_str = serde_json::to_string_pretty(&raw_json).unwrap();
    let config = CalibrationConfig::from_json_str(&json_str).unwrap();

    assert_eq!(config.version, "1.0");
    assert_eq!(config.default_temperature, 1.0);

    // バケット解決のテスト
    assert_eq!(config.get_temperature(QuestionType::Choice, 2), 1.05);
    assert_eq!(config.get_temperature(QuestionType::Choice, 3), 1.12);
    assert_eq!(config.get_temperature(QuestionType::Choice, 5), 1.12);
    assert_eq!(config.get_temperature(QuestionType::Choice, 7), 1.20);
    assert_eq!(config.get_temperature(QuestionType::Choice, 100), 1.35);

    assert_eq!(config.get_temperature(QuestionType::Score, 2), 1.00);
    assert_eq!(config.get_temperature(QuestionType::Score, 5), 1.00);
    assert_eq!(config.get_temperature(QuestionType::Score, 8), 1.08);

    assert_eq!(config.get_temperature(QuestionType::Noul, 1), 0.95);

    // 定義外の候補数に対するフォールバック
    assert_eq!(config.get_temperature(QuestionType::Score, 1), 1.0);
}

/// 質問の型の入力テンソル名と、型の番号が学習側の定義と一致することのテスト。
#[test]
fn test_question_type_tensor_contract() {
    assert_eq!(TENSOR_QUESTION_TYPE, "question_type");

    let cases = [
        (QuestionType::Choice, 0),
        (QuestionType::Score, 1),
        (QuestionType::Noul, 2),
    ];
    for (question_type, expected) in cases {
        assert_eq!(
            question_type_id(question_type),
            expected,
            "型 {question_type} の番号が不一致。"
        );
    }
}

/// テンソル仕様定数と形状バリデーションのテスト。
#[test]
fn test_model_tensor_spec_constants_and_shapes() {
    assert_eq!(TENSOR_INPUT_IDS, "input_ids");
    assert_eq!(TENSOR_ATTENTION_MASK, "attention_mask");
    assert_eq!(TENSOR_OP_INDICES, "op_indices");
    assert_eq!(TENSOR_LOGITS, "logits");
    assert_eq!(TOKEN_OPTION_MARKER, "[OP]");

    // バッチ 4、系列長 512、候補数 16 の形状検証
    let input_ids = [4, 512];
    let attention_mask = [4, 512];
    let op_indices = [4, 16];

    let dims =
        ModelInputDimensions::validate_tensor_shapes(&input_ids, &attention_mask, &op_indices)
            .unwrap();

    assert_eq!(dims.batch_size, 4);
    assert_eq!(dims.sequence_length, 512);
    assert_eq!(dims.num_options, 16);

    // 出力 logits 形状の照合
    assert!(dims.validate_output_shape(&[4, 16]).is_ok());
    assert!(dims.validate_output_shape(&[4, 15]).is_err());
}

/// 旧構成 (v1) のモデルは既定で拒否し、互換フラグを指定した場合だけ読み込む。
#[test]
fn test_contract_judgement_rejects_v1_model_unless_allowed() {
    for inputs in [&V1_INPUTS[..], &V1_QUERY_INPUTS[..]] {
        assert_eq!(
            judge_contract(inputs, None, false),
            Err(CoreError::ContractV1NotAllowed),
            "入力 {inputs:?} の既定の拒否に失敗。"
        );
        assert_eq!(
            judge_contract(inputs, None, true),
            Ok(ContractVersion::V1),
            "入力 {inputs:?} の互換フラグでの許可に失敗。"
        );
    }
}

/// 版を宣言するメタデータのキーが、学習側の定義と一致することのテスト。
#[test]
fn test_contract_version_metadata_key() {
    assert_eq!(METADATA_KEY_CONTRACT_VERSION, "sokuto.contract_version");
}

/// 版 2.x のモデルは、互換フラグと入力の並び順によらず読み込む。
#[test]
fn test_contract_judgement_accepts_v2_model_regardless_of_compat_flag() {
    let reordered = ["question_type", "op_indices", "input_ids", "attention_mask"];
    for inputs in [&V2_INPUTS[..], &reordered[..], &V2_QUERY_INPUTS[..]] {
        for declared in ["2.0", "2.1", "2.12"] {
            for allow in [false, true] {
                assert_eq!(
                    judge_contract(inputs, Some(declared), allow),
                    Ok(ContractVersion::V2),
                    "入力 {inputs:?}、版 `{declared}`、互換フラグ {allow} の許可に失敗。"
                );
            }
        }
    }
}

/// 版の宣言と入力の食い違いと、2.x 以外の版は、互換フラグを指定しても拒否する。
#[test]
fn test_contract_judgement_rejects_invalid_contract_even_with_compat_flag() {
    let missing_question_type = |declared: &str| CoreError::ContractMissingQuestionType {
        declared: declared.to_string(),
    };
    let unsupported = |declared: &str| CoreError::UnsupportedContractVersion {
        declared: declared.to_string(),
    };
    let cases = [
        (&V1_INPUTS[..], Some("2.0"), missing_question_type("2.0")),
        (&V1_INPUTS[..], Some("2.1"), missing_question_type("2.1")),
        (
            &V1_QUERY_INPUTS[..],
            Some("2.0"),
            missing_question_type("2.0"),
        ),
        (&V2_INPUTS[..], None, CoreError::ContractMissingVersion),
        (
            &V2_QUERY_INPUTS[..],
            None,
            CoreError::ContractMissingVersion,
        ),
        (&V1_INPUTS[..], Some("1.0"), unsupported("1.0")),
        (&V2_INPUTS[..], Some("1.0"), unsupported("1.0")),
        (&V2_INPUTS[..], Some("3.0"), unsupported("3.0")),
    ];
    for (inputs, declared, expected) in cases {
        for allow in [false, true] {
            assert_eq!(
                judge_contract(inputs, declared, allow).as_ref(),
                Err(&expected),
                "入力 {inputs:?}、版 {declared:?}、互換フラグ {allow} の拒否に失敗。"
            );
        }
    }
}

/// 版の宣言が `2.<数字>` の形式でないモデルは、空文字を含めて拒否する。
#[test]
fn test_contract_judgement_rejects_malformed_declaration() {
    let declarations = ["", "2", "2.", "2.x", "2.0.1", "20.0", " 2.0", "2.0 "];
    for declared in declarations {
        for inputs in [&V1_INPUTS[..], &V2_INPUTS[..]] {
            assert_eq!(
                judge_contract(inputs, Some(declared), true),
                Err(CoreError::UnsupportedContractVersion {
                    declared: declared.to_string(),
                }),
                "入力 {inputs:?}、版 `{declared}` の拒否に失敗。"
            );
        }
    }
}

/// 質問の型の入力は名前の完全一致で判定し、似た名前の入力は数えない。
#[test]
fn test_contract_judgement_requires_exact_question_type_input_name() {
    let similar_names = [
        "question_types",
        "question_type_ids",
        "token_question_type",
        "Question_Type",
        "question-type",
        " question_type",
        "question_type ",
    ];
    for name in similar_names {
        let mut inputs = V1_INPUTS.to_vec();
        inputs.push(name);

        assert_eq!(
            judge_contract(&inputs, None, true),
            Ok(ContractVersion::V1),
            "入力名 `{name}` を旧構成とする判定に失敗。"
        );
        assert_eq!(
            judge_contract(&inputs, Some("2.0"), true),
            Err(CoreError::ContractMissingQuestionType {
                declared: "2.0".to_string(),
            }),
            "入力名 `{name}` を持つ版 2.0 の拒否に失敗。"
        );
    }
}
