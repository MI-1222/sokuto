//! # モデル読み込み時の契約判定テスト
//!
//! 入力テンソル名と `metadata_props` だけを変えた最小の ONNX モデルをテスト内で組み立て、
//! 推論エンジンの読み込みが契約の版を判定することを検証する。実モデルは使わない。

#[path = "support/minimal_onnx.rs"]
mod minimal_onnx;

use std::sync::Arc;

use minimal_onnx::{build_model, build_model_with_raw_version};
use ort::value::Value;

use sokuto_core::contract::model_spec::{
    ContractVersion, METADATA_KEY_CONTRACT_VERSION, ModelInputDimensions,
};
use sokuto_core::error::CoreError;
use sokuto_runtime::engine::{
    CacheCompressionMode, CachedStateFeatures, DualSessionEngine, InferenceEngine, SessionConfig,
    StateCacheManager,
};
use sokuto_runtime::error::RuntimeError;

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
#[test]
fn test_engine_loads_v1_model_with_compat_flag_and_runs_without_question_type() {
    let model = build_model(&V1_INPUTS, None);

    let engine = InferenceEngine::from_bytes(&model, config(true))
        .expect("互換フラグでの読み込みに成功すること。");
    assert_eq!(engine.contract_version(), ContractVersion::V1);

    let dims = ModelInputDimensions::new(1, 4, 2).unwrap();
    let logits = engine
        .forward_raw(&[1, 2, 3, 4], &[1, 1, 1, 1], &[1, 3], dims)
        .expect("推論に成功すること。");
    assert_eq!(logits, vec![vec![1.0, 3.0]]);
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
    let hidden = Value::from_array(([1usize, 2, 4], vec![0.0f32; 8]))
        .expect("State 特徴量の作成に成功すること。");
    let state =
        CachedStateFeatures::new_raw(1u64, vec![1, 2, 4], hidden.into_dyn(), 32, Vec::new())
            .expect("キャッシュエントリの作成に成功すること。");

    let dims = ModelInputDimensions::new(1, 4, 2).unwrap();
    let logits = engine
        .evaluate_query_with_cache(&state, &[1, 1], &[1, 2, 3, 4], &[1, 1, 1, 1], &[1, 3], dims)
        .expect("推論に成功すること。");
    assert_eq!(logits, vec![vec![1.0, 3.0]]);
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
