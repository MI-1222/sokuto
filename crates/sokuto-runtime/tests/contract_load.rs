//! # モデル読み込み時の契約判定テスト
//!
//! 入出力テンソル名と `metadata_props` だけを変えた最小の ONNX モデルをテスト内で組み立て、
//! 推論エンジンの読み込みが契約の版と出力を確かめることを検証する。実モデルは使わない。

#[path = "support/minimal_onnx.rs"]
mod minimal_onnx;

use std::sync::Arc;

use minimal_onnx::{
    build_model, build_model_with_outputs, build_model_with_raw_version, build_type_scaled_model,
    build_typed_model,
};
use ort::session::Session;
use ort::value::Value;

use sokuto_core::contract::model_spec::{
    ContractVersion, METADATA_KEY_CONTRACT_VERSION, ModelInputDimensions, OP_INDEX_PADDING,
    question_type_id,
};
use sokuto_core::error::CoreError;
use sokuto_core::schema::QuestionType;
use sokuto_runtime::engine::{
    CacheCompressionMode, CachedStateFeatures, DualSessionEngine, ExecutionProvider,
    InferenceEngine, SessionConfig, StateCacheManager,
};
use sokuto_runtime::error::RuntimeError;
use sokuto_runtime::tokenizer::{BatchTokenizedQuestions, TokenizedQuestion};

/// 旧構成の入力テンソル名一覧。
const V1_INPUTS: [&str; 3] = ["input_ids", "attention_mask", "op_indices"];

/// 質問の型の入力を持つ構成の入力テンソル名一覧。
const V2_INPUTS: [&str; 4] = ["input_ids", "attention_mask", "op_indices", "question_type"];

/// 分離構成の質問側モデルが持つ、質問の型を除いた入力テンソル名一覧。
const QUERY_INPUTS: [&str; 5] = [
    "state_hidden_states",
    "state_mask",
    "query_ids",
    "query_mask",
    "op_indices",
];

/// 読み込みの失敗から、コアの契約エラーを取り出す。
fn core_error<T>(result: Result<T, RuntimeError>) -> CoreError {
    match result {
        Ok(_) => panic!("読み込みの拒否に失敗。"),
        Err(RuntimeError::Core(err)) => err,
        Err(other) => panic!("契約以外のエラーで失敗: {other}"),
    }
}

/// `logits` が無いことを理由に読み込みを拒否したかを確かめる。
fn assert_logits_rejected<T>(result: Result<T, RuntimeError>) {
    match result {
        Err(RuntimeError::ModelContractViolation(message)) => {
            assert!(
                message.contains("必須出力テンソル 'logits'"),
                "拒否の理由の記載に失敗: {message}"
            );
        }
        Err(other) => panic!("出力の不足以外のエラーで失敗: {other}"),
        Ok(_) => panic!("読み込みの拒否に失敗。"),
    }
}

/// 長さ 2、次元 4 のゼロ埋めした State 特徴量を作る。
fn dummy_state_features() -> CachedStateFeatures {
    let hidden = Value::from_array(([1usize, 2, 4], vec![0.0f32; 8]))
        .expect("State 特徴量の作成に成功すること。");
    CachedStateFeatures::new_raw(1u64, vec![1, 2, 4], hidden.into_dyn(), 32, Vec::new())
        .expect("キャッシュエントリの作成に成功すること。")
}

/// CPU だけを使うセッション設定を、互換フラグを指定して作る。
fn config(allow_contract_v1: bool) -> SessionConfig {
    SessionConfig::cpu_only().with_allow_contract_v1(allow_contract_v1)
}

#[test]
fn test_session_config_rejects_contract_v1_by_default() {
    assert!(!SessionConfig::default().allow_contract_v1);
    assert!(!SessionConfig::cpu_only().allow_contract_v1);
    assert!(!SessionConfig::auto().allow_contract_v1);
    assert!(!SessionConfig::for_tier1().allow_contract_v1);
    assert!(!SessionConfig::for_tier2().allow_contract_v1);
}

#[test]
fn test_engine_rejects_v1_model_without_compat_flag() {
    let model = build_model(&V1_INPUTS, None);

    assert_eq!(
        core_error(InferenceEngine::from_bytes(&model, config(false))),
        CoreError::ContractV1NotAllowed
    );
}

/// 互換フラグで読み込んだ旧構成のモデルは、`question_type` を渡さずに推論できる。
///
/// モデルに無い入力を渡すと ONNX Runtime がエラーにするため、どの型でも推論が成功すれば、
/// 型のテンソルを渡していないことになる。
#[test]
fn test_engine_loads_v1_model_with_compat_flag_and_runs_without_question_type() {
    let model = build_model(&V1_INPUTS, None);

    let engine = InferenceEngine::from_bytes(&model, config(true))
        .expect("互換フラグでの読み込みに成功すること。");
    assert_eq!(engine.contract_version(), ContractVersion::V1);

    let dims = ModelInputDimensions::new(1, 4, 2).unwrap();
    for question_type in ALL_QUESTION_TYPES {
        let logits = engine
            .forward_raw(
                &[1, 2, 3, 4],
                &[1, 1, 1, 1],
                &[1, 3],
                &[question_type_id(question_type)],
                dims,
            )
            .unwrap_or_else(|e| panic!("{question_type:?} の推論に失敗: {e}"));
        assert_eq!(
            logits,
            vec![vec![1.0, 3.0]],
            "{question_type:?} の出力の確認に失敗。"
        );
    }
}

/// すべての質問の型。
const ALL_QUESTION_TYPES: [QuestionType; 3] = [
    QuestionType::Choice,
    QuestionType::Score,
    QuestionType::Noul,
];

/// 型の入力を持つ v2 のモデルを、互換フラグ無しで読み込む。
fn load_typed_v2_engine() -> InferenceEngine {
    let engine = InferenceEngine::from_bytes(&build_typed_model(Some("2.0")), config(false))
        .expect("v2 のモデルの読み込みに失敗。");
    assert_eq!(engine.contract_version(), ContractVersion::V2);
    engine
}

/// v2 のモデルには、行ごとの型の番号をそのまま `question_type` として渡す。
///
/// 組み立てたモデルの `logits` は `op_indices` にその行の型の番号を足した値になる。
/// パディングの候補 (-1) にも同じ番号が足される。
#[test]
fn test_engine_passes_question_type_of_each_row_to_v2_model() {
    let engine = load_typed_v2_engine();
    let dims = ModelInputDimensions::new(3, 4, 2).unwrap();
    let input_ids = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 0, 0];
    let attention_mask = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0];
    let op_indices = [1, 3, 1, 3, 1, OP_INDEX_PADDING];
    let question_types = [
        question_type_id(QuestionType::Noul),
        question_type_id(QuestionType::Choice),
        question_type_id(QuestionType::Score),
    ];
    let expected = vec![vec![3.0, 5.0], vec![1.0, 3.0], vec![2.0, 0.0]];

    let logits = engine
        .forward_raw(
            &input_ids,
            &attention_mask,
            &op_indices,
            &question_types,
            dims,
        )
        .expect("推論に成功すること。");
    assert_eq!(logits, expected);

    let mut out_logits = [0.0f64; 6];
    engine
        .forward_raw_into(
            &input_ids,
            &attention_mask,
            &op_indices,
            &question_types,
            dims,
            &mut out_logits,
        )
        .expect("バッファへの推論に失敗。");
    assert_eq!(out_logits, [3.0, 5.0, 1.0, 3.0, 2.0, 0.0]);
}

/// 1 問の推論は、トークナイズ結果に記録した型を渡す。
#[test]
fn test_engine_forward_question_passes_tokenized_question_type_to_v2_model() {
    let engine = load_typed_v2_engine();

    for question_type in ALL_QUESTION_TYPES {
        let tokenized = TokenizedQuestion {
            input_ids: vec![1, 2, 3, 4],
            attention_mask: vec![1, 1, 1, 1],
            op_indices: vec![1, 3],
            option_keys: vec!["a".to_string(), "b".to_string()],
            question_type,
        };
        let id = question_type_id(question_type) as f64;

        let logits = engine
            .forward_question(&tokenized)
            .unwrap_or_else(|e| panic!("{question_type:?} の推論に失敗: {e}"));
        assert_eq!(
            logits,
            vec![1.0 + id, 3.0 + id],
            "{question_type:?} の型の受け渡しに失敗。"
        );
    }
}

/// 複数問の推論は、バッチに記録した質問ごとの型の番号を渡す。
#[test]
fn test_engine_forward_batch_tokenized_passes_question_types_to_v2_model() {
    let engine = load_typed_v2_engine();
    let batch = BatchTokenizedQuestions {
        input_ids: vec![1, 2, 3, 4, 1, 2, 3, 0],
        attention_mask: vec![1, 1, 1, 1, 1, 1, 1, 0],
        op_indices: vec![1, 2, 3, 1, 2, OP_INDEX_PADDING],
        question_types: vec![
            question_type_id(QuestionType::Score),
            question_type_id(QuestionType::Noul),
        ],
        dims: ModelInputDimensions::new(2, 4, 3).unwrap(),
        question_keys: vec!["urgency".to_string(), "wants_refund".to_string()],
        candidate_counts: vec![3, 2],
        option_keys_per_q: vec![
            vec!["0".to_string(), "1".to_string(), "2".to_string()],
            vec!["true".to_string(), "false".to_string()],
        ],
    };

    let logits = engine
        .forward_batch_tokenized(&batch)
        .expect("推論に失敗。");
    assert_eq!(logits["urgency"], vec![2.0, 3.0, 4.0]);
    assert_eq!(logits["wants_refund"], vec![3.0, 4.0]);
}

/// 推論のエラーが、入力の検査によるものかを確かめる。
fn assert_invalid_tensor_data(result: Result<Vec<Vec<f64>>, RuntimeError>, case: &str) {
    match result {
        Err(RuntimeError::InvalidTensorData(message)) => assert!(
            message.contains("question_type"),
            "{case}: 拒否の理由の記載に失敗: {message}"
        ),
        Err(other) => panic!("{case}: 入力の検査以外のエラーで失敗: {other}"),
        Ok(logits) => panic!("{case}: 拒否に失敗。出力: {logits:?}"),
    }
}

/// 型の番号の数がバッチサイズと違う入力は、版によらず推論の前に拒否する。
#[test]
fn test_engine_rejects_question_types_whose_length_differs_from_batch_size() {
    let engines = [
        (
            "v1",
            InferenceEngine::from_bytes(&build_model(&V1_INPUTS, None), config(true)).unwrap(),
        ),
        ("v2", load_typed_v2_engine()),
    ];
    let dims = ModelInputDimensions::new(1, 4, 2).unwrap();

    for (version, engine) in &engines {
        for question_types in [&[][..], &[0, 0][..]] {
            let case = format!("{version} で長さ {}", question_types.len());
            assert_invalid_tensor_data(
                engine.forward_raw(&[1, 2, 3, 4], &[1, 1, 1, 1], &[1, 3], question_types, dims),
                &case,
            );
        }
    }
}

/// `question_type_id` が返さない番号は、版によらず推論の前に拒否する。
///
/// グラフは番号の範囲を検査せず、-1 を末尾の型として計算するため、ランタイムで止める。
#[test]
fn test_engine_rejects_unknown_question_type_id() {
    let engines = [
        (
            "v1",
            InferenceEngine::from_bytes(&build_model(&V1_INPUTS, None), config(true)).unwrap(),
        ),
        ("v2", load_typed_v2_engine()),
    ];
    let dims = ModelInputDimensions::new(2, 4, 2).unwrap();
    let input_ids = [1, 2, 3, 4, 1, 2, 3, 4];
    let attention_mask = [1; 8];
    let op_indices = [1, 3, 1, 3];

    for (version, engine) in &engines {
        for invalid in [-1, 3, i64::MIN, i64::MAX] {
            // 正しい番号の前と後のどちらに置いても、拒否されることを確かめる。
            for question_types in [[invalid, 0], [0, invalid]] {
                let case = format!("{version} で番号の列 {question_types:?}");
                assert_invalid_tensor_data(
                    engine.forward_raw(
                        &input_ids,
                        &attention_mask,
                        &op_indices,
                        &question_types,
                        dims,
                    ),
                    &case,
                );
            }
        }
    }
}

/// 版の宣言の有無から、組み立てたモデルに期待する版を返す。
fn expected_version(declared: Option<&str>) -> ContractVersion {
    if declared.is_some() {
        ContractVersion::V2
    } else {
        ContractVersion::V1
    }
}

/// ファイルパスからの読み込み、キャッシュがある再読み込み、出力した最適化済みグラフの読み込みで、
/// 同じ判定になる。
#[test]
fn test_engine_checks_contract_when_loading_from_file_with_graph_cache() {
    let dir = std::env::temp_dir().join(format!("sokuto_contract_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("一時ディレクトリの作成に成功すること。");

    for (name, inputs, declared) in [
        ("v1", &V1_INPUTS[..], None),
        ("v2", &V2_INPUTS[..], Some("2.0")),
    ] {
        let model_path = dir.join(format!("{name}.onnx"));
        let cache_path = dir.join(format!("{name}_optimized.onnx"));
        std::fs::write(&model_path, build_model(inputs, declared))
            .expect("モデルの書き込みに成功すること。");

        for attempt in ["初回", "キャッシュあり"] {
            let cfg = config(true).with_optimized_model_path(&cache_path);
            let engine = InferenceEngine::new(&model_path, cfg)
                .unwrap_or_else(|err| panic!("{name} の{attempt}の読み込みに失敗: {err}"));
            assert_eq!(
                engine.contract_version(),
                expected_version(declared),
                "{name} {attempt}"
            );
        }
        assert!(cache_path.exists(), "最適化済みグラフの出力に失敗。");

        // 再読み込みは元のモデルを読むため、出力されたグラフは直接読み込んで確かめる。
        let optimized = InferenceEngine::new(&cache_path, config(true))
            .unwrap_or_else(|err| panic!("{name} の最適化済みグラフの読み込みに失敗: {err}"));
        assert_eq!(
            optimized.contract_version(),
            expected_version(declared),
            "{name} 最適化済みグラフ"
        );
    }

    let rejected = InferenceEngine::new(dir.join("v1.onnx"), config(false));
    assert_eq!(core_error(rejected), CoreError::ContractV1NotAllowed);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_engine_loads_v2_model_regardless_of_compat_flag() {
    for declared in ["2.0", "2.1"] {
        let model = build_model(&V2_INPUTS, Some(declared));
        for allow in [false, true] {
            let engine = InferenceEngine::from_bytes(&model, config(allow))
                .unwrap_or_else(|err| panic!("版 {declared} の読み込みに失敗: {err}"));
            assert_eq!(engine.contract_version(), ContractVersion::V2);
        }
    }
}

/// 版の宣言と入力の食い違いと未知の版は、互換フラグを指定しても読み込まない。
#[test]
fn test_engine_rejects_invalid_contract_even_with_compat_flag() {
    let cases = [
        (
            build_model(&V1_INPUTS, Some("2.0")),
            CoreError::ContractMissingQuestionType {
                declared: "2.0".to_string(),
            },
        ),
        (
            build_model(&V2_INPUTS, None),
            CoreError::ContractMissingVersion,
        ),
        (
            build_model(&V2_INPUTS, Some("3.0")),
            CoreError::UnsupportedContractVersion {
                declared: "3.0".to_string(),
            },
        ),
    ];
    for (model, expected) in cases {
        for allow in [false, true] {
            assert_eq!(
                core_error(InferenceEngine::from_bytes(&model, config(allow))),
                expected
            );
        }
    }
}

/// 版のキーが空文字の値を持つモデルは、キーが無い旧構成とは区別して拒否する。
#[test]
fn test_engine_rejects_empty_declaration() {
    let model = build_model(&V1_INPUTS, Some(""));

    assert_eq!(
        core_error(InferenceEngine::from_bytes(&model, config(true))),
        CoreError::UnsupportedContractVersion {
            declared: String::new(),
        }
    );
}

/// 版の値を文字列として読み取れないモデルは、別の版とみなさず、読み取りの失敗として拒否する。
#[test]
fn test_engine_rejects_unreadable_declaration() {
    for inputs in [&V1_INPUTS[..], &V2_INPUTS[..]] {
        let model = build_model_with_raw_version(inputs, Some(&[0xff, 0xfe]));

        let result = InferenceEngine::from_bytes(&model, config(true));
        match result {
            Err(RuntimeError::ModelContractViolation(message)) => {
                assert!(
                    message.contains(METADATA_KEY_CONTRACT_VERSION),
                    "キー名の記載に失敗: {message}"
                );
            }
            Err(other) => panic!("読み取りの失敗以外のエラーで失敗: {other}"),
            Ok(_) => panic!("読み込みの拒否に失敗。"),
        }
    }
}

/// 分離構成の読み込みを、State 側と質問側のモデルを指定して試みる。
fn load_dual(
    state_model: &[u8],
    query_model: &[u8],
    allow_contract_v1: bool,
) -> Result<DualSessionEngine, RuntimeError> {
    let cache = Arc::new(StateCacheManager::new(
        1024 * 1024,
        60,
        CacheCompressionMode::None,
    ));
    DualSessionEngine::from_bytes(state_model, query_model, config(allow_contract_v1), cache)
}

/// 分離構成は質問側のモデルで版を判定し、State 側のモデルには版を求めない。
#[test]
fn test_dual_engine_checks_contract_of_query_model_only() {
    let state_model = build_model(&V1_INPUTS, None);
    let query_v1 = build_model(&QUERY_INPUTS, None);
    let mut v2_inputs = QUERY_INPUTS.to_vec();
    v2_inputs.push("question_type");
    let query_v2 = build_model(&v2_inputs, Some("2.0"));

    assert_eq!(
        core_error(load_dual(&state_model, &query_v1, false)),
        CoreError::ContractV1NotAllowed
    );
    assert!(load_dual(&state_model, &query_v1, true).is_ok());
    assert!(load_dual(&state_model, &query_v2, false).is_ok());
    assert_eq!(
        core_error(load_dual(
            &state_model,
            &build_model(&QUERY_INPUTS, Some("2.0")),
            true
        )),
        CoreError::ContractMissingQuestionType {
            declared: "2.0".to_string(),
        }
    );
}

/// 互換フラグで読み込んだ旧構成の分離モデルは、`question_type` を渡さずに質問側の推論を実行できる。
#[test]
fn test_dual_engine_runs_v1_query_without_question_type() {
    let engine = load_dual(
        &build_model(&V1_INPUTS, None),
        &build_model(&QUERY_INPUTS, None),
        true,
    )
    .expect("互換フラグでの読み込みに成功すること。");
    let state = dummy_state_features();

    let dims = ModelInputDimensions::new(1, 4, 2).unwrap();
    for question_type in ALL_QUESTION_TYPES {
        let logits = engine
            .evaluate_query_with_cache(
                &state,
                &[1, 1],
                &[1, 2, 3, 4],
                &[1, 1, 1, 1],
                &[1, 3],
                &[question_type_id(question_type)],
                dims,
            )
            .unwrap_or_else(|e| panic!("{question_type:?} の推論に失敗: {e}"));
        assert_eq!(
            logits,
            vec![vec![1.0, 3.0]],
            "{question_type:?} の出力の確認に失敗。"
        );
    }
}

/// ファイルパスから読み込む分離構成でも、質問側のモデルの版を判定する。
#[test]
fn test_dual_engine_checks_contract_when_loading_from_files() {
    let dir =
        std::env::temp_dir().join(format!("sokuto_dual_contract_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("一時ディレクトリの作成に成功すること。");
    let state_path = dir.join("state_encoder.onnx");
    let query_path = dir.join("query_evaluator.onnx");
    std::fs::write(&state_path, build_model(&V1_INPUTS, None))
        .expect("モデルの書き込みに成功すること。");
    std::fs::write(&query_path, build_model(&QUERY_INPUTS, None))
        .expect("モデルの書き込みに成功すること。");

    let load = |allow| {
        let cache = Arc::new(StateCacheManager::new(
            1024 * 1024,
            60,
            CacheCompressionMode::None,
        ));
        DualSessionEngine::new(&state_path, &query_path, config(allow), cache)
    };
    assert_eq!(core_error(load(false)), CoreError::ContractV1NotAllowed);
    assert!(load(true).is_ok());

    let _ = std::fs::remove_dir_all(&dir);
}

/// 必須の `logits` を持たないモデルは、ほかの出力があっても読み込まない。
#[test]
fn test_engine_rejects_model_without_logits_output() {
    for (inputs, declared) in [(&V1_INPUTS[..], None), (&V2_INPUTS[..], Some(&b"2.1"[..]))] {
        let model = build_model_with_outputs(inputs, declared, &[("ood_logit", "op_indices")]);

        assert_logits_rejected(InferenceEngine::from_bytes(&model, config(true)));
    }
}

/// 任意の出力を持つ版 2.1 のモデルは、ランタイムが知らない出力名を含んでも読み込む。
#[test]
fn test_engine_loads_v2_model_with_auxiliary_outputs() {
    let model = build_model_with_outputs(
        &V2_INPUTS,
        Some(b"2.1"),
        &[
            ("ood_logit", "op_indices"),
            ("logits", "op_indices"),
            ("unknown_output", "input_ids"),
        ],
    );

    for allow in [false, true] {
        let engine = InferenceEngine::from_bytes(&model, config(allow))
            .expect("任意の出力を持つモデルの読み込みに成功すること。");
        assert_eq!(engine.contract_version(), ContractVersion::V2);
        assert_eq!(
            engine.output_names(),
            ["ood_logit", "logits", "unknown_output"]
        );
    }
}

/// 出力の取り出しは旧構成と、版 2.1 の型の入力を持つ構成の両方で確かめる。
#[test]
fn test_engine_reads_logits_by_name_when_auxiliary_output_precedes() {
    let outputs = [("ood_logit", "input_ids"), ("logits", "op_indices")];
    let cases = [
        (
            "v1",
            build_model_with_outputs(&V1_INPUTS, None, &outputs),
            true,
        ),
        (
            "v2",
            build_model_with_outputs(&V2_INPUTS, Some(b"2.1"), &outputs),
            false,
        ),
    ];

    for (version, model, allow) in cases {
        let engine = InferenceEngine::from_bytes(&model, config(allow))
            .expect("任意の出力を持つモデルの読み込みに失敗。");

        let dims = ModelInputDimensions::new(1, 4, 2).unwrap();
        let logits = engine
            .forward_raw(
                &[5, 6, 7, 8],
                &[1, 1, 1, 1],
                &[1, 3],
                &[question_type_id(QuestionType::Score)],
                dims,
            )
            .unwrap_or_else(|e| panic!("{version} の推論に失敗: {e}"));
        assert_eq!(logits, vec![vec![1.0, 3.0]], "{version} の取り出しに失敗。");
    }
}

/// 分離構成も、質問側のモデルに `logits` が無ければ読み込みの時点で拒否する。
#[test]
fn test_dual_engine_rejects_query_model_without_logits_output() {
    let state_model = build_model(&V1_INPUTS, None);
    let query_model = build_model_with_outputs(&QUERY_INPUTS, None, &[("ood_logit", "op_indices")]);

    assert_logits_rejected(load_dual(&state_model, &query_model, true));

    let dir = std::env::temp_dir().join(format!(
        "sokuto_dual_output_contract_test_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("一時ディレクトリの作成に成功すること。");
    let state_path = dir.join("state_encoder.onnx");
    let query_path = dir.join("query_evaluator.onnx");
    std::fs::write(&state_path, &state_model).expect("モデルの書き込みに成功すること。");
    std::fs::write(&query_path, &query_model).expect("モデルの書き込みに成功すること。");
    let cache = Arc::new(StateCacheManager::new(
        1024 * 1024,
        60,
        CacheCompressionMode::None,
    ));

    assert_logits_rejected(DualSessionEngine::new(
        &state_path,
        &query_path,
        config(true),
        cache,
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

/// 分離構成の版 2.1 の質問側モデルは、任意の出力があれば読み込み、`logits` が無ければ拒否する。
#[test]
fn test_dual_engine_checks_outputs_of_v2_query_model() {
    let state_model = build_model(&V1_INPUTS, None);
    let mut query_inputs = QUERY_INPUTS.to_vec();
    query_inputs.push("question_type");
    let with_auxiliary = build_model_with_outputs(
        &query_inputs,
        Some(b"2.1"),
        &[("ood_logit", "op_indices"), ("logits", "op_indices")],
    );
    let without_logits =
        build_model_with_outputs(&query_inputs, Some(b"2.1"), &[("ood_logit", "op_indices")]);

    for allow in [false, true] {
        if let Err(err) = load_dual(&state_model, &with_auxiliary, allow) {
            panic!("任意の出力を持つ版 2.1 のモデルの読み込みに失敗: {err}");
        }
        assert_logits_rejected(load_dual(&state_model, &without_logits, allow));
    }
}

/// 分離構成の出力の取り出しも、旧構成と、版 2.1 の型の入力を持つ構成の両方で確かめる。
#[test]
fn test_dual_engine_reads_logits_by_name_when_auxiliary_output_precedes() {
    let outputs = [("ood_logit", "query_ids"), ("logits", "op_indices")];
    let v2_inputs = query_v2_inputs();
    let cases = [
        (
            "v1",
            build_model_with_outputs(&QUERY_INPUTS, None, &outputs),
            true,
        ),
        (
            "v2",
            build_model_with_outputs(&v2_inputs, Some(b"2.1"), &outputs),
            false,
        ),
    ];

    for (version, query_model, allow) in cases {
        let engine = load_dual(&build_model(&V1_INPUTS, None), &query_model, allow)
            .expect("任意の出力を持つモデルの読み込みに失敗。");
        let state = dummy_state_features();

        let dims = ModelInputDimensions::new(1, 4, 2).unwrap();
        let logits = engine
            .evaluate_query_with_cache(
                &state,
                &[1, 1],
                &[5, 6, 7, 8],
                &[1, 1, 1, 1],
                &[1, 3],
                &[question_type_id(QuestionType::Score)],
                dims,
            )
            .unwrap_or_else(|e| panic!("{version} の推論に失敗: {e}"));
        assert_eq!(logits, vec![vec![1.0, 3.0]], "{version} の取り出しに失敗。");
    }
}

/// 型の入力を持つ、分離構成の質問側モデルの入力テンソル名一覧を返す。
fn query_v2_inputs() -> Vec<&'static str> {
    let mut inputs = QUERY_INPUTS.to_vec();
    inputs.push("question_type");
    inputs
}

/// 型で候補間の差が変わる質問側モデル (版 2.0) を、互換フラグ無しで読み込む。
fn load_typed_v2_dual_engine() -> DualSessionEngine {
    load_dual(
        &build_model(&V1_INPUTS, None),
        &build_type_scaled_model(&query_v2_inputs(), Some("2.0")),
        false,
    )
    .expect("v2 の分離モデルの読み込みに失敗。")
}

/// 3 行のバッチの入力。型は Noul、Choice、Score の順で、末尾の行は候補が 1 つ足りない。
const BATCH_QUERY_IDS: [i64; 12] = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 0, 0];
const BATCH_QUERY_MASK: [i64; 12] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0];
const BATCH_STATE_MASK: [i64; 6] = [1; 6];
const BATCH_OP_INDICES: [i64; 6] = [1, 3, 1, 3, 1, OP_INDEX_PADDING];

/// [`BATCH_OP_INDICES`] の各行の型の番号を返す。
fn batch_question_types() -> [i64; 3] {
    [
        question_type_id(QuestionType::Noul),
        question_type_id(QuestionType::Choice),
        question_type_id(QuestionType::Score),
    ]
}

/// [`build_type_scaled_model`] が [`batch_question_types`] の入力に返すロジット。
fn batch_expected_logits() -> Vec<Vec<f64>> {
    vec![vec![3.0, 9.0], vec![1.0, 3.0], vec![2.0, -2.0]]
}

/// 型の入力を持たない質問側モデルが、[`BATCH_OP_INDICES`] の入力に返すロジット。
fn batch_untyped_logits() -> Vec<Vec<f64>> {
    vec![vec![1.0, 3.0], vec![1.0, 3.0], vec![1.0, -1.0]]
}

/// 3 行のバッチを分離構成で推論する。
fn run_dual_batch(engine: &DualSessionEngine) -> Result<Vec<Vec<f64>>, RuntimeError> {
    engine.evaluate_query_with_cache(
        &dummy_state_features(),
        &BATCH_STATE_MASK,
        &BATCH_QUERY_IDS,
        &BATCH_QUERY_MASK,
        &BATCH_OP_INDICES,
        &batch_question_types(),
        ModelInputDimensions::new(3, 4, 2).unwrap(),
    )
}

/// ファイルパスから読み込んだ分離構成も、判定した版に従って型を渡す。
#[test]
fn test_dual_engine_loaded_from_files_passes_question_type_only_to_v2_query_model() {
    let dir = std::env::temp_dir().join(format!(
        "sokuto_dual_question_type_test_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("一時ディレクトリの作成に失敗。");
    let state_path = dir.join("state_encoder.onnx");
    std::fs::write(&state_path, build_model(&V1_INPUTS, None)).expect("モデルの書き込みに失敗。");

    let cases = [
        (
            "v1",
            build_model(&QUERY_INPUTS, None),
            true,
            batch_untyped_logits(),
        ),
        (
            "v2",
            build_type_scaled_model(&query_v2_inputs(), Some("2.0")),
            false,
            batch_expected_logits(),
        ),
    ];
    for (version, query_model, allow, expected) in cases {
        let query_path = dir.join(format!("query_evaluator_{version}.onnx"));
        std::fs::write(&query_path, query_model).expect("モデルの書き込みに失敗。");
        let cache = Arc::new(StateCacheManager::new(
            1024 * 1024,
            60,
            CacheCompressionMode::None,
        ));
        let engine = DualSessionEngine::new(&state_path, &query_path, config(allow), cache)
            .unwrap_or_else(|e| panic!("{version} の読み込みに失敗: {e}"));

        let logits =
            run_dual_batch(&engine).unwrap_or_else(|e| panic!("{version} の推論に失敗: {e}"));
        assert_eq!(logits, expected, "{version} の出力の確認に失敗。");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// v2 の分離モデルには、行ごとの型の番号をそのまま `question_type` として渡す。
///
/// キャッシュから State を展開する経路と、構築済みの State テンソルを使う経路の両方で確かめる。
#[test]
fn test_dual_engine_passes_question_type_of_each_row_to_v2_query_model() {
    let engine = load_typed_v2_dual_engine();
    let state = dummy_state_features();
    let dims = ModelInputDimensions::new(3, 4, 2).unwrap();

    let logits = engine
        .evaluate_query_with_cache(
            &state,
            &BATCH_STATE_MASK,
            &BATCH_QUERY_IDS,
            &BATCH_QUERY_MASK,
            &BATCH_OP_INDICES,
            &batch_question_types(),
            dims,
        )
        .expect("キャッシュを使う推論に失敗。");
    assert_eq!(logits, batch_expected_logits());

    let state_value = state
        .as_ort_value_for_batch(3)
        .expect("State テンソルの展開に失敗。");
    let logits = engine
        .evaluate_query_with_state_value(
            state_value.as_ref(),
            state.seq_len(),
            &BATCH_STATE_MASK,
            &BATCH_QUERY_IDS,
            &BATCH_QUERY_MASK,
            &BATCH_OP_INDICES,
            &batch_question_types(),
            dims,
        )
        .expect("State テンソルを使う推論に失敗。");
    assert_eq!(logits, batch_expected_logits());
}

/// 非同期の推論も、行ごとの型の番号を渡す。
#[tokio::test]
async fn test_dual_engine_async_query_passes_question_types_to_v2_query_model() {
    let engine = Arc::new(load_typed_v2_dual_engine());

    let logits = DualSessionEngine::evaluate_query_async(
        engine,
        Arc::new(dummy_state_features()),
        BATCH_STATE_MASK.to_vec(),
        BATCH_QUERY_IDS.to_vec(),
        BATCH_QUERY_MASK.to_vec(),
        BATCH_OP_INDICES.to_vec(),
        batch_question_types().to_vec(),
        ModelInputDimensions::new(3, 4, 2).unwrap(),
    )
    .await
    .expect("推論タスクの終了待ちに失敗。")
    .expect("非同期の推論に失敗。");
    assert_eq!(logits, batch_expected_logits());
}

/// 分離構成の 1 問の推論は、トークナイズ結果に記録した型を渡す。
#[test]
fn test_dual_engine_forward_query_raw_passes_tokenized_question_type_to_v2_query_model() {
    let engine = load_typed_v2_dual_engine();
    let state = dummy_state_features();

    for question_type in ALL_QUESTION_TYPES {
        let tokenized = TokenizedQuestion {
            input_ids: vec![1, 2, 3, 4],
            attention_mask: vec![1, 1, 1, 1],
            op_indices: vec![1, 3],
            option_keys: vec!["a".to_string(), "b".to_string()],
            question_type,
        };
        let scale = (question_type_id(question_type) + 1) as f64;

        let logits = engine
            .forward_query_raw(&state, &tokenized)
            .unwrap_or_else(|e| panic!("{question_type:?} の推論に失敗: {e}"));
        assert_eq!(
            logits,
            vec![scale, 3.0 * scale],
            "{question_type:?} の型の受け渡しに失敗。"
        );
    }
}

/// 旧構成と型の入力を持つ構成の分離エンジンを、版の名前を付けて返す。
fn dual_engines_of_both_versions() -> [(&'static str, DualSessionEngine); 2] {
    let v1 = load_dual(
        &build_model(&V1_INPUTS, None),
        &build_model(&QUERY_INPUTS, None),
        true,
    )
    .expect("旧構成の分離モデルの読み込みに失敗。");
    [("v1", v1), ("v2", load_typed_v2_dual_engine())]
}

/// 分離構成でも、型の番号の数がバッチサイズと違う入力は、版によらず推論の前に拒否する。
#[test]
fn test_dual_engine_rejects_question_types_whose_length_differs_from_batch_size() {
    let state = dummy_state_features();
    let dims = ModelInputDimensions::new(1, 4, 2).unwrap();

    for (version, engine) in &dual_engines_of_both_versions() {
        for question_types in [&[][..], &[0, 0][..]] {
            let case = format!("{version} で長さ {}", question_types.len());
            assert_invalid_tensor_data(
                engine.evaluate_query_with_cache(
                    &state,
                    &[1, 1],
                    &[1, 2, 3, 4],
                    &[1, 1, 1, 1],
                    &[1, 3],
                    question_types,
                    dims,
                ),
                &case,
            );
        }
    }
}

/// 分離構成でも、`question_type_id` が返さない番号は、版によらず推論の前に拒否する。
#[test]
fn test_dual_engine_rejects_unknown_question_type_id() {
    let state = dummy_state_features();
    let dims = ModelInputDimensions::new(2, 4, 2).unwrap();

    for (version, engine) in &dual_engines_of_both_versions() {
        for invalid in [-1, 3, i64::MIN, i64::MAX] {
            // 正しい番号の前と後のどちらに置いても、拒否されることを確かめる。
            for question_types in [[invalid, 0], [0, invalid]] {
                let case = format!("{version} で番号の列 {question_types:?}");
                assert_invalid_tensor_data(
                    engine.evaluate_query_with_cache(
                        &state,
                        &[1; 4],
                        &[1, 2, 3, 4, 1, 2, 3, 4],
                        &[1; 8],
                        &[1, 3, 1, 3],
                        &question_types,
                        dims,
                    ),
                    &case,
                );
            }
        }
    }
}

/// モデルのバイト列から、読み込みの検査を通さずに ONNX Runtime のセッションを作る。
fn raw_session(model: &[u8]) -> Session {
    Session::builder()
        .expect("セッションビルダーの生成に失敗。")
        .commit_from_memory(model)
        .expect("セッションの構築に失敗。")
}

/// 構築済みのセッションから作るエンジンも、質問側モデルに型の入力があるときだけ型を渡す。
///
/// 版の宣言は判定に使わないため、宣言と入力が食い違うモデルでも入力の有無に従う。
#[test]
fn test_dual_engine_from_sessions_passes_question_type_only_to_model_with_the_input() {
    let v2_inputs = query_v2_inputs();
    let cases = [
        (
            "型の入力あり、版の宣言あり",
            build_type_scaled_model(&v2_inputs, Some("2.0")),
            batch_expected_logits(),
        ),
        (
            "型の入力あり、版の宣言なし",
            build_type_scaled_model(&v2_inputs, None),
            batch_expected_logits(),
        ),
        (
            "型の入力なし、版の宣言なし",
            build_model(&QUERY_INPUTS, None),
            batch_untyped_logits(),
        ),
        (
            "型の入力なし、版の宣言あり",
            build_model(&QUERY_INPUTS, Some("2.0")),
            batch_untyped_logits(),
        ),
    ];

    for (case, query_model, expected) in cases {
        let cache = Arc::new(StateCacheManager::new(
            1024 * 1024,
            60,
            CacheCompressionMode::None,
        ));
        let engine = DualSessionEngine::from_sessions(
            raw_session(&build_model(&V1_INPUTS, None)),
            raw_session(&query_model),
            ExecutionProvider::CPU,
            cache,
        );

        let logits = run_dual_batch(&engine).unwrap_or_else(|e| panic!("{case}: 推論に失敗: {e}"));
        assert_eq!(logits, expected, "{case}: 出力の確認に失敗。");
    }
}
