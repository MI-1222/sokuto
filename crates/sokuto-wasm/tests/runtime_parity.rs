//! # ネイティブの推論との一致のテスト
//!
//! ガードレールを無効にしたサーバーの推論サービスと、判定結果、使用量、ルーティング、空の State の扱いを比べる。
//! モデル入力は、`sokuto-runtime` が使うトークナイザーの関数と `pad_sequences` で組み直した値と比べる。
//! 系列長は、`sokuto-runtime` の推論の結果でも確かめる。
//! 判定の比較には最小の ONNX モデルと最小のトークナイザーを使い、実モデルは使わない。
//! 実際のトークナイザーでの前処理の比較は、`models/default/tokenizer.json` がある場合にだけ実行する。

#[path = "../../sokuto-runtime/tests/support/minimal_onnx.rs"]
// 取り込むモデル生成の関数のうち、一部だけを使う。
#[allow(dead_code)]
mod minimal_onnx;
mod support;

use std::path::PathBuf;
use std::sync::Arc;

use indexmap::IndexMap;
use minimal_onnx::{build_length_scaled_model, build_type_scaled_model};
use sokuto_core::contract::calibration::CalibrationConfig;
use sokuto_core::schema::{Answer, Question, SystemOneRequest};
use sokuto_pipeline::JevTokenizer;
use sokuto_pipeline::padding::pad_sequences;
use sokuto_runtime::engine::{
    BatchInferenceOptions, CoarseToFineConfig, DEFAULT_COARSE_THRESHOLD, InferenceEngine,
    SessionConfig,
};
use sokuto_server::{
    AppState, GuardrailConfig, GuardrailPipeline, InferenceOutput, InferenceService, ServerError,
};
use sokuto_wasm::{
    MAX_CHOICE_CANDIDATES, PreparedRequest, QuestionInput, SokutoPipeline, WasmError,
};
use support::{CALIBRATION, MINIMAL_TOKENIZER};

/// 型の入力を持つ単一モデルの入力テンソル名一覧。
const INPUTS: [&str; 4] = ["input_ids", "attention_mask", "op_indices", "question_type"];

/// 型ごとに温度を変え、Noul のバイアスも持つ較正設定。温度を大きくして確率の飽和を避ける。
const SERVER_CALIBRATION: &str = r#"{
  "version": "1.0",
  "default_temperature": 1.0,
  "temperature_map": {
    "choice": {"2": 7.0, "3-5": 11.0},
    "score": {"2-5": 13.0},
    "noul": 17.0,
    "noul_bias": 0.5
  }
}"#;

/// `SERVER_CALIBRATION` に、OOD が必ず検知されるエネルギー閾値を足した較正設定を作る。
fn ood_calibration() -> String {
    let mut calibration: serde_json::Value =
        serde_json::from_str(SERVER_CALIBRATION).expect("較正設定の解析に失敗。");
    calibration["gating_thresholds"] = serde_json::json!({"energy_threshold": -1_000_000.0});
    calibration.to_string()
}

/// 文字列の State と構造化 State。オブジェクトはキーの順を辞書順と変える。
const STATES: [&str; 4] = [
    r#""本日中に返金してほしい という 問い合わせ 。""#,
    r#"{"b": "refund today", "a": [1, 2]}"#,
    r#"[{"z": null}, true]"#,
    "12.5",
];

/// 3 つの型が混ざる質問群。候補の説明文の語数を変え、候補間のロジットの差を変える。
const QUESTIONS: &str = r#"{
  "urgency": {"type": "score", "instructions": "緊急度", "criteria": ["低", "やや 高い", "非常 に 高い"]},
  "wants_refund": {"type": "noul", "instructions": "返金 を 求めている"},
  "action": {"type": "choice", "instructions": "対応",
    "criteria": {"refund": "返金 を 行う", "exchange": "交換", "guide": "案内 する"}}
}"#;

/// サーバーと同じ規則で State を文字列にする。
fn state_text(state_json: &str) -> String {
    match serde_json::from_str(state_json).expect("State の解析に失敗。") {
        serde_json::Value::String(text) => text,
        other => other.to_string(),
    }
}

fn questions() -> IndexMap<String, Question> {
    serde_json::from_str(QUESTIONS).expect("質問の解析に失敗。")
}

/// サーバーの単一モデル構成が `sokuto-runtime` に渡す指定で推論する。
fn runtime_answers(
    model: &[u8],
    state: &str,
    questions: &IndexMap<String, Question>,
) -> IndexMap<String, Answer> {
    let engine = InferenceEngine::from_bytes(model, SessionConfig::cpu_only())
        .expect("モデルの読み込みに失敗。");
    let tokenizer = JevTokenizer::from_json_str(MINIMAL_TOKENIZER).expect("読み込みに失敗。");
    let calib = CalibrationConfig::from_json_str(SERVER_CALIBRATION).expect("読み込みに失敗。");
    let gating = calib.gating_config();
    let coarse = CoarseToFineConfig::default();
    engine
        .evaluate_batch_questions_with_options(
            &tokenizer,
            state,
            questions,
            &calib,
            BatchInferenceOptions::default()
                .with_coarse_to_fine(&coarse)
                .with_chunk_size(16)
                .with_gating(Some(&gating)),
        )
        .expect("推論に失敗。")
}

/// ガードレールを無効にした単一モデル構成のサーバーで、リクエストを処理する。
async fn server_output(
    calibration_json: &str,
    state_json: &str,
) -> Result<InferenceOutput, ServerError> {
    // `logits` は `op_indices` と (型の番号 + 1) の積になる。
    let model = build_type_scaled_model(&INPUTS, Some("2.0"));
    let engine = InferenceEngine::from_bytes(&model, SessionConfig::cpu_only())
        .expect("モデルの読み込みに失敗。");
    let tokenizer = JevTokenizer::from_json_str(MINIMAL_TOKENIZER).expect("読み込みに失敗。");
    let calib = CalibrationConfig::from_json_str(calibration_json).expect("読み込みに失敗。");
    let gating = calib.gating_config();
    let guardrails = GuardrailPipeline::try_new(GuardrailConfig {
        enabled: false,
        ..GuardrailConfig::default()
    })
    .expect("ガードレールの構築に失敗。");
    let state = AppState::new(Arc::new(engine), Arc::new(tokenizer), Arc::new(calib))
        .with_guardrail_pipeline(guardrails)
        .with_gating_config(gating);

    let request: SystemOneRequest = serde_json::from_str(&format!(
        r#"{{"state": {state_json}, "questions": {QUESTIONS}}}"#
    ))
    .expect("リクエストの解析に失敗。");
    request.validate().expect("リクエストの検証に失敗。");
    InferenceService::new(Arc::new(state))
        .execute(request, None)
        .await
}

/// 最小のモデルが返す値を、入力から計算して連結する。
fn model_logits(prepared: &PreparedRequest, scale: impl Fn(&QuestionInput) -> i64) -> Vec<f32> {
    prepared
        .inputs()
        .iter()
        .flat_map(|input| {
            let factor = scale(input);
            input.op_indices.iter().map(move |&i| (i * factor) as f32)
        })
        .collect()
}

fn pipeline() -> SokutoPipeline {
    SokutoPipeline::new(MINIMAL_TOKENIZER, SERVER_CALIBRATION).expect("実行器の作成に失敗。")
}

/// 同じモデルの出力に対して、判定 (ゲーティング、OOD の検知、エスカレーションの文面を含む)、使用量、
/// ルーティングの集約がサーバーと一致する。
#[tokio::test]
async fn test_finish_matches_server_output() {
    let ood = ood_calibration();
    for (calibration, expects_ood) in [(SERVER_CALIBRATION, false), (ood.as_str(), true)] {
        let pipeline = SokutoPipeline::new(MINIMAL_TOKENIZER, calibration).unwrap();
        for state_json in STATES {
            let name = format!("{state_json} (OOD: {expects_ood})");
            let prepared = pipeline.prepare(state_json, QUESTIONS).unwrap();
            let logits = model_logits(&prepared, |input| input.question_type + 1);
            let output = pipeline.finish(&prepared, &logits).unwrap();
            let expected = server_output(calibration, state_json)
                .await
                .expect("推論に失敗。");

            assert_eq!(output.answers, expected.answers, "判定の一致に失敗: {name}");
            assert_eq!(output.usage, expected.usage, "使用量の一致に失敗: {name}");
            assert_eq!(
                Some(output.routing),
                expected.routing_summary,
                "ルーティングの一致に失敗: {name}"
            );
            let gatings = || output.answers.values().filter_map(|a| a.gating.as_ref());
            assert!(
                gatings().any(|g| g.escalation.is_some()),
                "エスカレーションの文面を比較できていません: {name}"
            );
            assert_eq!(
                gatings().any(|g| g.is_ood),
                expects_ood,
                "OOD の検知の有無が想定と異なります: {name}"
            );
        }
    }
}

/// サーバーが State の欠落として拒否する値を、同じく拒否する。
#[tokio::test]
async fn test_blank_state_rejection_matches_server() {
    let pipeline = pipeline();
    for state_json in [r#""""#, r#"" \n\t""#, r#""\u3000""#, "null"] {
        let server = server_output(SERVER_CALIBRATION, state_json).await;
        assert!(
            matches!(server, Err(ServerError::StateCacheMiss(_))),
            "サーバーの拒否の確認に失敗: {state_json}"
        );
        assert!(
            matches!(
                pipeline.prepare(state_json, QUESTIONS),
                Err(WasmError::BlankState)
            ),
            "拒否の一致に失敗: {state_json}"
        );
    }
}

/// モデルに渡る系列長が、サーバーが 1 問を推論する場合と一致する。
#[test]
fn test_prepare_sequence_length_matches_runtime() {
    // `logits` は `op_indices` と系列長の積になる。
    let model = build_length_scaled_model(&INPUTS, Some("2.0"), "input_ids");
    let pipeline = pipeline();
    for state_json in STATES {
        for (id, question) in questions() {
            let single = IndexMap::from([(id.clone(), question)]);
            let single_json = serde_json::to_string(&single).unwrap();
            let prepared = pipeline.prepare(state_json, &single_json).unwrap();
            let logits = model_logits(&prepared, |input| input.input_ids.len() as i64);
            let output = pipeline.finish(&prepared, &logits).unwrap();
            let expected = runtime_answers(&model, &state_text(state_json), &single);

            assert_eq!(
                output.answers, expected,
                "系列長の一致に失敗: {state_json} {id}"
            );
        }
    }
}

/// 質問ごとのモデル入力が、1 問だけのバッチをネイティブの手順で組んだ値と一致することを確かめる。
///
/// 比較した質問の数を返す。
fn assert_inputs_match_native(
    native: &JevTokenizer,
    pipeline: &SokutoPipeline,
    state_json: &str,
    questions_json: &str,
) -> usize {
    let questions: IndexMap<String, Question> = serde_json::from_str(questions_json).unwrap();
    let prepared = pipeline.prepare(state_json, questions_json).unwrap();
    assert_eq!(prepared.inputs().len(), questions.len());

    for (input, (id, question)) in prepared.inputs().iter().zip(&questions) {
        let single = IndexMap::from([(id.clone(), question.clone())]);
        let batch = native
            .encode_batch_questions(&state_text(state_json), &single)
            .unwrap();
        let padded = pad_sequences(
            &batch.input_ids,
            &batch.attention_mask,
            batch.dims.sequence_length,
        );
        let name = format!("{state_json} / {id}");
        assert_eq!(&input.id, id, "{name}");
        assert_eq!(input.input_ids, padded.input_ids.as_ref(), "{name}");
        assert_eq!(
            input.attention_mask,
            padded.attention_mask.as_ref(),
            "{name}"
        );
        assert_eq!(input.op_indices, batch.op_indices, "{name}");
        assert_eq!(vec![input.question_type], batch.question_types, "{name}");
    }
    questions.len()
}

#[test]
fn test_prepare_matches_native_inputs_with_minimal_tokenizer() {
    let native = JevTokenizer::from_json_str(MINIMAL_TOKENIZER).unwrap();
    let pipeline = pipeline();
    for state_json in STATES {
        assert_inputs_match_native(&native, &pipeline, state_json, QUESTIONS);
    }
}

#[test]
fn test_choice_limit_matches_coarse_threshold() {
    assert_eq!(MAX_CHOICE_CANDIDATES, DEFAULT_COARSE_THRESHOLD);
}

fn workspace_path(relative: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relative)
}

/// 実際のトークナイザーで、入力がネイティブの組み立てと一致する。
#[test]
fn test_prepare_matches_native_tokenizer_on_fixtures() {
    let tokenizer_path = workspace_path("models/default/tokenizer.json");
    if !tokenizer_path.exists() {
        eprintln!("スキップ: tokenizer.json が見つかりません: {tokenizer_path:?}");
        return;
    }
    let native = JevTokenizer::from_file(&tokenizer_path).unwrap();
    let json = std::fs::read_to_string(&tokenizer_path).unwrap();
    let pipeline = SokutoPipeline::new(&json, CALIBRATION).unwrap();
    let fixtures: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(workspace_path(
            "crates/sokuto-server/tests/fixtures/e2e_parity_fixtures.json",
        ))
        .unwrap(),
    )
    .unwrap();

    let mut compared = 0;
    for case in fixtures["cases"].as_array().unwrap() {
        compared += assert_inputs_match_native(
            &native,
            &pipeline,
            &case["state"].to_string(),
            &case["questions"].to_string(),
        );
    }
    assert!(compared > 0, "比較した質問がありません。");
    // フィクスチャの State は文字列だけのため、構造化 State を別に確かめる。
    for state_json in STATES {
        compared += assert_inputs_match_native(&native, &pipeline, state_json, QUESTIONS);
    }
    println!("実トークナイザーで {compared} 問の入力の一致を確認。");
}
