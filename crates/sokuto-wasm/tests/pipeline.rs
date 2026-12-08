//! # 前処理と後処理の振る舞いのテスト
//!
//! 最小のトークナイザーを使う。実モデルは使わない。

mod support;

use serde_json::json;
use sokuto_core::error::CoreError;
use sokuto_pipeline::PipelineError;
use sokuto_wasm::{MAX_CHOICE_CANDIDATES, SokutoPipeline, WasmError};
use support::{CALIBRATION, MINIMAL_TOKENIZER, pipeline};

/// Noul の質問 1 問。
const NOUL_QUESTIONS: &str = r#"{"q": {"type": "noul", "instructions": "Q"}}"#;

/// 指定した候補数の Choice 質問 1 問を作る。
fn choice_questions(count: usize) -> String {
    let criteria: serde_json::Map<String, serde_json::Value> = (0..count)
        .map(|i| (format!("c{i}"), json!(format!("d{i}"))))
        .collect();
    json!({"q": {"type": "choice", "instructions": "Q", "criteria": criteria}}).to_string()
}

#[test]
fn test_new_rejects_broken_definitions() {
    let result = SokutoPipeline::new("{", CALIBRATION);
    assert!(
        matches!(
            result,
            Err(WasmError::Pipeline(PipelineError::TokenizerLoadError(_)))
        ),
        "壊れたトークナイザーの拒否に失敗: {result:?}"
    );

    let result = SokutoPipeline::new(MINIMAL_TOKENIZER, "{");
    assert!(
        matches!(
            result,
            Err(WasmError::Core(CoreError::SerializationError { .. }))
        ),
        "壊れた較正設定の拒否に失敗: {result:?}"
    );

    let negative = r#"{"version": "1.0", "default_temperature": -1.0, "temperature_map": {}}"#;
    let result = SokutoPipeline::new(MINIMAL_TOKENIZER, negative);
    assert!(
        matches!(
            result,
            Err(WasmError::Core(CoreError::InvalidCalibrationConfig { .. }))
        ),
        "負の温度の拒否に失敗: {result:?}"
    );
}

/// 系列長 19 の入力は 20 にそろう。期待値は、プロンプトの語を数えて求めた。
#[test]
fn test_prepare_builds_padded_inputs() {
    let prepared = pipeline().prepare(r#""a b""#, NOUL_QUESTIONS).unwrap();
    let [input] = prepared.inputs() else {
        panic!("質問の数が不正: {:?}", prepared.inputs());
    };

    let mut expected_ids = vec![0i64; 20];
    expected_ids[9] = 1;
    expected_ids[14] = 1;
    expected_ids[19] = 3;
    let mut expected_mask = vec![1i64; 20];
    expected_mask[19] = 0;

    assert_eq!(input.id, "q");
    assert_eq!(input.input_ids, expected_ids);
    assert_eq!(input.attention_mask, expected_mask);
    assert_eq!(input.op_indices, vec![9, 14]);
    assert_eq!(input.question_type, 2);
}

#[test]
fn test_prepare_keeps_question_order_and_types() {
    let questions = r#"{
        "z": {"type": "noul", "instructions": "Q"},
        "a": {"type": "score", "instructions": "Q", "criteria": ["low", "mid", "high"]},
        "m": {"type": "choice", "instructions": "Q", "criteria": {"y": "yes", "n": "no"}}
    }"#;
    let prepared = pipeline().prepare(r#""text""#, questions).unwrap();
    let actual: Vec<_> = prepared
        .inputs()
        .iter()
        .map(|i| (i.id.as_str(), i.question_type, i.op_indices.len()))
        .collect();
    assert_eq!(actual, vec![("z", 2, 2), ("a", 1, 3), ("m", 0, 2)]);
}

/// 上限の 8192 を超える State は末尾を切り、質問部を残す。使用量はサーバーと同じく、
/// 上限で打ち切った State の長さ 8192 と、質問部 15 の合計である。
#[test]
fn test_prepare_truncates_long_state() {
    let pipeline = pipeline();
    let state_json = json!("a ".repeat(9000)).to_string();
    let prepared = pipeline.prepare(&state_json, NOUL_QUESTIONS).unwrap();

    let input = &prepared.inputs()[0];
    assert_eq!(input.input_ids.len(), 8192);
    assert_eq!(input.op_indices, vec![8182, 8187]);

    let output = pipeline.finish(&prepared, &[0.0, 0.0]).unwrap();
    assert_eq!(output.usage.input_tokens, 8207);
}

#[test]
fn test_prepare_rejects_too_long_question() {
    let instructions = "Q ".repeat(8192);
    let questions = json!({"q": {"type": "noul", "instructions": instructions}}).to_string();

    let result = pipeline().prepare(r#""text""#, &questions);

    assert!(
        matches!(
            result,
            Err(WasmError::Pipeline(
                PipelineError::PromptExceedsMaxLength { .. }
            ))
        ),
        "長すぎる質問の拒否に失敗: {result:?}"
    );
}

/// サーバーと同じく、構造化 State は JSON 文字列にしてからトークナイズする。
#[test]
fn test_prepare_serializes_structured_state() {
    let pipeline = pipeline();
    let cases = [
        // 空白で分けると `{"` `a` `":` `1` `}` の 5 語。
        ("オブジェクト", r#"{"a": 1}"#, 5),
        ("空のオブジェクト", "{}", 1),
        ("数値", "0", 1),
    ];
    for (name, state_json, state_tokens) in cases {
        let prepared = pipeline.prepare(state_json, NOUL_QUESTIONS).unwrap();
        // 固定の接頭辞 2 語、State、質問部 15 語を足し、4 の倍数に切り上げる。
        let expected = (2usize + state_tokens + 15).next_multiple_of(4);
        assert_eq!(prepared.inputs()[0].input_ids.len(), expected, "{name}");
    }
}

#[test]
fn test_prepare_rejects_blank_state() {
    let pipeline = pipeline();
    for state_json in [r#""""#, r#""  \n\t""#, r#""　""#, "null"] {
        let result = pipeline.prepare(state_json, NOUL_QUESTIONS);
        assert!(
            matches!(result, Err(WasmError::BlankState)),
            "空の State の拒否に失敗: {state_json} -> {result:?}"
        );
    }
}

#[test]
fn test_prepare_rejects_unparsable_json() {
    let pipeline = pipeline();
    let cases = [
        ("state_json", "text", NOUL_QUESTIONS),
        ("questions_json", r#""text""#, "{"),
        ("questions_json", r#""text""#, "[]"),
        (
            "questions_json",
            r#""text""#,
            r#"{"q": {"type": "unknown", "instructions": "Q"}}"#,
        ),
    ];
    for (argument, state_json, questions_json) in cases {
        let result = pipeline.prepare(state_json, questions_json);
        assert!(
            matches!(&result, Err(WasmError::InvalidJson { argument: a, .. }) if *a == argument),
            "{argument} の解析エラーの検出に失敗: {result:?}"
        );
    }
}

#[test]
fn test_prepare_applies_server_question_validation() {
    let pipeline = pipeline();
    let empty = pipeline.prepare(r#""text""#, "{}");
    assert!(
        matches!(empty, Err(WasmError::Core(CoreError::EmptyQuestions))),
        "{empty:?}"
    );

    // 候補数の下限は 1 件である。
    let no_choice = pipeline.prepare(r#""text""#, &choice_questions(0));
    assert!(
        matches!(
            no_choice,
            Err(WasmError::Core(CoreError::InvalidChoiceCount {
                count: 0,
                ..
            }))
        ),
        "{no_choice:?}"
    );
    assert!(pipeline.prepare(r#""text""#, &choice_questions(1)).is_ok());

    // サーバーは、質問の検証を State の検査より先に行う。
    let both_invalid = pipeline.prepare(r#""""#, "{}");
    assert!(
        matches!(
            both_invalid,
            Err(WasmError::Core(CoreError::EmptyQuestions))
        ),
        "{both_invalid:?}"
    );
}

#[test]
fn test_prepare_limits_choice_candidates() {
    let pipeline = pipeline();
    let at_limit = pipeline
        .prepare(r#""text""#, &choice_questions(MAX_CHOICE_CANDIDATES))
        .unwrap();
    assert_eq!(at_limit.inputs()[0].op_indices.len(), MAX_CHOICE_CANDIDATES);

    let over = pipeline.prepare(r#""text""#, &choice_questions(MAX_CHOICE_CANDIDATES + 1));
    assert!(
        matches!(
            &over,
            Err(WasmError::TooManyChoices { question_id, count: 31, max: 30 }) if question_id == "q"
        ),
        "{over:?}"
    );
}

/// 候補数の上限は Choice だけに適用する。サーバーは、Noul の `criteria` を無視して受け付ける。
#[test]
fn test_prepare_ignores_choice_limit_for_noul_criteria() {
    let criteria: serde_json::Map<String, serde_json::Value> = (0..=MAX_CHOICE_CANDIDATES)
        .map(|i| (format!("c{i}"), json!("d")))
        .collect();
    let questions =
        json!({"q": {"type": "noul", "instructions": "Q", "criteria": criteria}}).to_string();

    let prepared = pipeline().prepare(r#""text""#, &questions);

    let prepared = prepared.expect("Noul の受け付けに失敗。");
    assert_eq!(prepared.inputs()[0].op_indices.len(), 2);
}

/// 等しいロジットの Noul は確率 0.5 になる。使用量は接頭辞 2、State 2、質問部 15 の合計である。
#[test]
fn test_finish_returns_answers_usage_and_routing() {
    let pipeline = pipeline();
    let prepared = pipeline.prepare(r#""a b""#, NOUL_QUESTIONS).unwrap();
    let output = pipeline.finish(&prepared, &[0.0, 0.0]).unwrap();

    let value = serde_json::to_value(&output).unwrap();
    assert_eq!(value["answers"]["q"]["type"], "noul");
    assert_eq!(value["answers"]["q"]["noul"], 0.5);
    assert_eq!(
        value["usage"],
        json!({"input_tokens": 19, "output_tokens": 0})
    );
    assert_eq!(value["routing"]["aggregate_route"], "fallback");
}

/// 経路は較正設定の `gating_thresholds` で決まる。閾値を 0 にすると、既定では `fallback` の入力が自動実行になる。
#[test]
fn test_finish_uses_calibration_gating_thresholds() {
    let calibration = r#"{"version": "1.0", "default_temperature": 1.0, "temperature_map": {},
        "gating_thresholds": {"high_threshold": 0.0, "low_threshold": 0.0}}"#;
    let pipeline = SokutoPipeline::new(MINIMAL_TOKENIZER, calibration).unwrap();
    let prepared = pipeline.prepare(r#""a b""#, NOUL_QUESTIONS).unwrap();

    let output = pipeline.finish(&prepared, &[0.0, 0.0]).unwrap();

    let value = serde_json::to_value(&output).unwrap();
    assert_eq!(value["routing"]["aggregate_route"], "auto_execute");
}

#[test]
fn test_finish_rejects_wrong_logits_length() {
    let pipeline = pipeline();
    let prepared = pipeline.prepare(r#""a b""#, NOUL_QUESTIONS).unwrap();
    for logits in [&[][..], &[0.0][..], &[0.0, 0.0, 0.0][..]] {
        let result = pipeline.finish(&prepared, logits);
        assert!(
            matches!(
                result,
                Err(WasmError::LogitsLengthMismatch { expected: 2, actual }) if actual == logits.len()
            ),
            "要素数 {} の拒否に失敗: {result:?}",
            logits.len()
        );
    }
}

#[test]
fn test_finish_rejects_non_finite_logits() {
    let pipeline = pipeline();
    let prepared = pipeline.prepare(r#""a b""#, NOUL_QUESTIONS).unwrap();
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let result = pipeline.finish(&prepared, &[value, 0.0]);
        assert!(
            matches!(result, Err(WasmError::Pipeline(_))),
            "非有限値 {value} の拒否に失敗: {result:?}"
        );
    }
}
