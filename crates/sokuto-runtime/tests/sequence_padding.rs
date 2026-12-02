//! # 系列長のパディングのテスト
//!
//! 単一モデルと分離構成の推論が、系列長を 4 の倍数にそろえてモデルに渡すことを検証する。
//! 分離構成では質問側の入力だけをそろえ、State 側の入力は変えないことも検証する。
//! 入力をそのまま出力する最小の ONNX モデルと、系列長で出力が変わる最小の ONNX モデルを使う。
//! 実モデルは使わない。

#[path = "support/minimal_onnx.rs"]
mod minimal_onnx;

use std::sync::Arc;

use indexmap::IndexMap;
use minimal_onnx::{build_length_scaled_model, build_model, build_model_with_outputs};
use ort::value::Value;

use sokuto_core::contract::calibration::{CalibrationConfig, TemperatureMap};
use sokuto_core::contract::model_spec::{MAX_SEQUENCE_LENGTH, ModelInputDimensions};
use sokuto_core::decision::evaluate_question;
use sokuto_core::schema::{Answer, Question};
use sokuto_runtime::RuntimeError;
use sokuto_runtime::engine::{
    CacheCompressionMode, CachedStateFeatures, DualSessionEngine, InferenceEngine, SessionConfig,
    StateCacheManager,
};
use sokuto_runtime::tokenizer::{JevTokenizer, TokenizedQuestion};

/// `[OP]` マーカーだけを特殊トークンに持つ、最小のトークナイザー定義。
const MINIMAL_TOKENIZER: &str = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 1, "content": "[OP]", "single_word": false, "lstrip": false, "rstrip": false,
     "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": null,
  "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "[OP]": 1}, "unk_token": "[UNK]"}
}"#;

/// 単一モデル構成の入力テンソル名一覧。
const SINGLE_INPUTS: [&str; 4] = ["input_ids", "attention_mask", "op_indices", "question_type"];

/// 分離構成の質問側モデルの入力テンソル名一覧。
const QUERY_INPUTS: [&str; 6] = [
    "query_ids",
    "query_mask",
    "op_indices",
    "question_type",
    "state_hidden_states",
    "state_mask",
];

/// 推論対象の State 本文。
const STATE: &str = "本日中に返金してほしいという問い合わせ。";

/// 生の入力のテストで使う系列長と、モデルに渡るはずの系列長の組。
const LENGTH_CASES: [(usize, usize); 7] = [(1, 4), (2, 4), (3, 4), (4, 4), (5, 8), (8, 8), (9, 12)];

/// 最小のトークナイザーを生成する。
fn tokenizer() -> JevTokenizer {
    let inner = MINIMAL_TOKENIZER
        .parse::<tokenizers::Tokenizer>()
        .expect("トークナイザー定義の読み込みに失敗。");
    JevTokenizer::from_tokenizer_with_max_length(inner, 512).expect("トークナイザーの生成に失敗。")
}

/// 指定した単一モデルを読み込んだエンジンを生成する。
fn single_engine(model: &[u8]) -> InferenceEngine {
    InferenceEngine::from_bytes(model, SessionConfig::cpu_only())
        .expect("単一モデルの読み込みに失敗。")
}

/// 指定した入力の値を `logits` として返す、単一モデルのエンジンを生成する。
fn single_echo_engine(input_name: &str) -> InferenceEngine {
    single_engine(&build_model_with_outputs(
        &SINGLE_INPUTS,
        Some(b"2.0"),
        &[("logits", input_name)],
    ))
}

/// 指定した質問側モデルを持つ、分離構成のエンジンを生成する。
///
/// State 側のモデルは読み込みにだけ使う。State の特徴量は [`cached_state`] で直接作る。
fn dual_engine(query_model: &[u8]) -> DualSessionEngine {
    let cache = Arc::new(StateCacheManager::new(
        1024 * 1024,
        60,
        CacheCompressionMode::None,
    ));
    DualSessionEngine::from_bytes(
        &build_model(&["input_ids", "attention_mask", "op_indices"], None),
        query_model,
        SessionConfig::cpu_only(),
        cache,
    )
    .expect("分離モデルの読み込みに失敗。")
}

/// 指定した入力の値を `logits` として返す、質問側モデルを持つ分離構成のエンジンを生成する。
fn dual_echo_engine(input_name: &str) -> DualSessionEngine {
    dual_engine(&build_model_with_outputs(
        &QUERY_INPUTS,
        Some(b"2.0"),
        &[("logits", input_name)],
    ))
}

/// 長さ 5、次元 4 のゼロ埋めした State 特徴量を作る。長さは 4 の倍数にしない。
fn cached_state() -> CachedStateFeatures {
    let hidden =
        Value::from_array(([1usize, 5, 4], vec![0.0f32; 20])).expect("State 特徴量の作成に失敗。");
    CachedStateFeatures::new_raw(
        1u64,
        vec![1, 5, 4],
        hidden.into_dyn(),
        80,
        vec![1, 1, 1, 1, 1],
    )
    .expect("キャッシュエントリの作成に失敗。")
}

/// 確率が飽和しないように、全ての型の温度を大きくした較正設定を作る。
fn calibration() -> CalibrationConfig {
    let temperature_map = TemperatureMap {
        choice: IndexMap::new(),
        score: IndexMap::new(),
        noul: 1000.0,
        noul_bias: 0.0,
    };
    CalibrationConfig::new("1.0", temperature_map).with_default_temperature(1000.0)
}

/// 指示文の語数を 1 語ずつ増やし、系列長を 4 で割った余りがすべて現れる質問群を作る。
///
/// 3 つの型が混ざる。長い質問を先頭に置き、分割して推論したときに分割ごとの最大の系列長が変わるようにする。
fn varied_length_questions() -> IndexMap<String, Question> {
    let choice = |instructions: String| {
        let criteria = IndexMap::from([
            ("yes".to_string(), "可".to_string()),
            ("no".to_string(), "不可".to_string()),
        ]);
        Question::new_choice(instructions, criteria)
    };
    let score = |instructions: String| {
        let levels = ["低", "中", "高"].map(str::to_string).to_vec();
        Question::new_score(instructions, levels)
    };
    let instructions = |words: usize| vec!["確認"; words].join(" ");

    IndexMap::from([
        ("q7".to_string(), choice(instructions(7))),
        ("q6".to_string(), score(instructions(6))),
        ("q1".to_string(), Question::new_noul(instructions(1))),
        ("q2".to_string(), choice(instructions(2))),
        ("q3".to_string(), score(instructions(3))),
        ("q4".to_string(), Question::new_noul(instructions(4))),
    ])
}

/// 全ての余りの系列長がそろっていることを確かめる。テストの前提が崩れた場合に失敗する。
fn assert_covers_all_remainders(tokenized: &[TokenizedQuestion]) {
    let mut remainders: Vec<usize> = tokenized.iter().map(|t| t.input_ids.len() % 4).collect();
    remainders.sort_unstable();
    remainders.dedup();
    assert_eq!(remainders, [0, 1, 2, 3], "系列長の前提の確認に失敗。");
}

/// 系列長で出力が変わるモデルが、指定した系列長に対して返すロジット。
fn length_logits(tokenized: &TokenizedQuestion, sequence_length: usize) -> Vec<f64> {
    tokenized
        .op_indices
        .iter()
        .map(|&index| (index * sequence_length as i64) as f64)
        .collect()
}

/// 回答が、指定した系列長のロジットから導いた判定と一致することを確かめる。
fn assert_answer_uses_length(
    route: &str,
    answer: &Answer,
    question: &Question,
    tokenized: &TokenizedQuestion,
    sequence_length: usize,
) {
    let expected_of = |length| {
        evaluate_question(question, &length_logits(tokenized, length), &calibration())
            .expect("期待値の計算に失敗。")
            .payload
    };
    // そろえない場合の判定と区別できる条件であることを確かめる。
    let raw_length = tokenized.input_ids.len();
    if raw_length != sequence_length {
        assert_ne!(
            expected_of(raw_length),
            expected_of(sequence_length),
            "{route} の系列長の区別に失敗。"
        );
    }
    assert_eq!(
        answer.payload,
        expected_of(sequence_length),
        "{route} の系列長の確認に失敗。"
    );
}

/// 単一モデルは、各行の末尾に `<pad>` を足し、系列長を 4 の倍数にして受け取る。
#[test]
fn test_single_raw_input_ids_are_padded_to_multiple_of_four() {
    let engine = single_echo_engine("input_ids");

    for (length, padded) in LENGTH_CASES {
        let input_ids: Vec<i64> = (0..2 * length as i64).map(|i| 100 + i).collect();
        let attention_mask = vec![1i64; 2 * length];
        // 出力は `[batch_size, num_options]` のため、候補数を系列長に合わせて全行を取り出す。
        let dims = ModelInputDimensions::new(2, length, padded).expect("次元の構築に失敗。");

        let rows = engine
            .forward_raw(
                &input_ids,
                &attention_mask,
                &vec![-1; 2 * padded],
                &[0, 1],
                dims,
            )
            .unwrap_or_else(|e| panic!("系列長 {length} の推論に失敗: {e}"));

        for (row, original) in rows.iter().zip(input_ids.chunks_exact(length)) {
            let mut expected: Vec<f64> = original.iter().map(|&id| id as f64).collect();
            expected.resize(padded, 3.0);
            assert_eq!(row, &expected, "系列長 {length} のトークン列の確認に失敗。");
        }
    }
}

/// 単一モデルは、足した位置のアテンションマスクを 0 として受け取る。
#[test]
fn test_single_raw_attention_mask_is_padded_with_zero() {
    let engine = single_echo_engine("attention_mask");
    // 2 行目は、バッチのパディングを末尾に持つ。
    let attention_mask = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0];
    let dims = ModelInputDimensions::new(2, 5, 8).expect("次元の構築に失敗。");

    let rows = engine
        .forward_raw(&[100; 10], &attention_mask, &[-1; 16], &[0, 1], dims)
        .expect("推論に失敗。");

    assert_eq!(
        rows,
        [
            [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    );
}

/// 足した位置を指す `op_indices` は、元の系列の範囲外として拒否する。
#[test]
fn test_single_raw_rejects_op_index_in_added_padding() {
    let engine = single_echo_engine("input_ids");
    let dims = ModelInputDimensions::new(1, 5, 2).expect("次元の構築に失敗。");

    let error = engine
        .forward_raw(&[100; 5], &[1; 5], &[1, 5], &[0], dims)
        .expect_err("範囲外の位置の拒否に失敗。");

    assert!(
        matches!(error, RuntimeError::InvalidTensorData(_)),
        "エラーの種類の確認に失敗: {error}"
    );
}

/// 単一モデルの 1 問と複数問の推論は、どちらも系列長を 4 の倍数にして渡す。
#[test]
fn test_single_question_routes_pad_sequence_length() {
    let engine = single_engine(&build_length_scaled_model(
        &SINGLE_INPUTS,
        Some("2.0"),
        "input_ids",
    ));
    let tokenizer = tokenizer();
    let questions = varied_length_questions();
    let tokenized: Vec<TokenizedQuestion> = questions
        .values()
        .map(|q| {
            tokenizer
                .encode_question(STATE, q)
                .expect("エンコードに失敗。")
        })
        .collect();
    assert_covers_all_remainders(&tokenized);

    for ((id, question), item) in questions.iter().zip(&tokenized) {
        let padded = item.input_ids.len().next_multiple_of(4);

        let logits = engine.forward_question(item).expect("推論に失敗。");
        assert_eq!(
            logits,
            length_logits(item, padded),
            "質問 {id} の系列長の確認に失敗。"
        );

        let answer = engine
            .predict_single_question(&tokenizer, STATE, question, &calibration())
            .expect("推論に失敗。");
        assert_answer_uses_length("1 問の推論", &answer, question, item, padded);
    }

    // 分割した推論は、分割ごとの最大の系列長を 4 の倍数にそろえる。
    for chunk_size in [1, 2, 6] {
        let results = engine
            .forward_batch_questions_chunked(&tokenizer, STATE, &questions, chunk_size)
            .unwrap_or_else(|e| panic!("分割 {chunk_size} の推論に失敗: {e}"));

        assert_eq!(results.len(), questions.len());
        for (chunk, ids) in tokenized
            .chunks(chunk_size)
            .zip(questions.keys().collect::<Vec<_>>().chunks(chunk_size))
        {
            let longest = chunk.iter().map(|t| t.input_ids.len()).max().unwrap_or(0);
            for (item, id) in chunk.iter().zip(ids) {
                assert_eq!(
                    results[*id],
                    length_logits(item, longest.next_multiple_of(4)),
                    "分割 {chunk_size} の質問 {id} の系列長の確認に失敗。"
                );
            }
        }
    }
}

/// 上限に近い系列長の入力は、単一モデルと分離構成のどちらでも、上限の系列長にそろう。
#[test]
fn test_sequences_near_max_length_are_padded_to_max_length() {
    // 上限が 4 の倍数でなくなると、そろえた系列長が上限と一致せず、失敗する。
    let length = MAX_SEQUENCE_LENGTH - 3;
    let dims = ModelInputDimensions::new(1, length, 2).expect("次元の構築に失敗。");
    let input_ids = vec![100i64; length];
    let mask = vec![1i64; length];
    let max_length = MAX_SEQUENCE_LENGTH as f64;
    let expected = [[max_length, 2.0 * max_length]];

    let single = single_engine(&build_length_scaled_model(
        &SINGLE_INPUTS,
        Some("2.0"),
        "input_ids",
    ));
    let rows = single
        .forward_raw(&input_ids, &mask, &[1, 2], &[0], dims)
        .expect("単一モデルの推論に失敗。");
    assert_eq!(rows, expected, "単一モデルの系列長の確認に失敗。");

    let dual = dual_engine(&build_length_scaled_model(
        &QUERY_INPUTS,
        Some("2.0"),
        "query_ids",
    ));
    let state = cached_state();
    let rows = dual
        .evaluate_query_with_cache(
            &state,
            &state.state_mask_for_batch(1),
            &input_ids,
            &mask,
            &[1, 2],
            &[0],
            dims,
        )
        .expect("分離構成の推論に失敗。");
    assert_eq!(rows, expected, "分離構成の系列長の確認に失敗。");
}

/// 分離構成の質問側モデルは、各行の末尾に `<pad>` を足し、系列長を 4 の倍数にして受け取る。
#[test]
fn test_dual_raw_query_ids_are_padded_to_multiple_of_four() {
    let engine = dual_echo_engine("query_ids");
    let state = cached_state();
    let state_mask = state.state_mask_for_batch(2);

    for (length, padded) in LENGTH_CASES {
        let query_ids: Vec<i64> = (0..2 * length as i64).map(|i| 100 + i).collect();
        let query_mask = vec![1i64; 2 * length];
        let dims = ModelInputDimensions::new(2, length, padded).expect("次元の構築に失敗。");

        let rows = engine
            .evaluate_query_with_cache(
                &state,
                &state_mask,
                &query_ids,
                &query_mask,
                &vec![-1; 2 * padded],
                &[0, 1],
                dims,
            )
            .unwrap_or_else(|e| panic!("系列長 {length} の推論に失敗: {e}"));

        for (row, original) in rows.iter().zip(query_ids.chunks_exact(length)) {
            let mut expected: Vec<f64> = original.iter().map(|&id| id as f64).collect();
            expected.resize(padded, 3.0);
            assert_eq!(row, &expected, "系列長 {length} のトークン列の確認に失敗。");
        }
    }
}

/// 分離構成の質問側モデルは、足した位置のアテンションマスクを 0 として受け取る。
#[test]
fn test_dual_raw_query_mask_is_padded_with_zero() {
    let engine = dual_echo_engine("query_mask");
    let state = cached_state();
    let query_mask = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0];
    let dims = ModelInputDimensions::new(2, 5, 8).expect("次元の構築に失敗。");

    let rows = engine
        .evaluate_query_with_cache(
            &state,
            &state.state_mask_for_batch(2),
            &[100; 10],
            &query_mask,
            &[-1; 16],
            &[0, 1],
            dims,
        )
        .expect("推論に失敗。");

    assert_eq!(
        rows,
        [
            [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    );
}

/// 分離構成の State 側の入力は、系列長が 4 の倍数でなくてもそのまま渡す。
#[test]
fn test_dual_state_mask_is_not_padded() {
    let engine = dual_echo_engine("state_mask");
    let state = cached_state();
    // 出力は `[batch_size, num_options]` のため、候補数を State の系列長に合わせて全体を取り出す。
    let dims = ModelInputDimensions::new(1, 5, 5).expect("次元の構築に失敗。");

    let rows = engine
        .evaluate_query_with_cache(
            &state,
            &[1, 1, 1, 0, 1],
            &[100; 5],
            &[1; 5],
            &[-1; 5],
            &[0],
            dims,
        )
        .expect("推論に失敗。");

    assert_eq!(rows, [[1.0, 1.0, 1.0, 0.0, 1.0]]);
}

/// 足した位置を指す `op_indices` は、分離構成でも元の系列の範囲外として拒否する。
#[test]
fn test_dual_raw_rejects_op_index_in_added_padding() {
    let engine = dual_echo_engine("query_ids");
    let state = cached_state();
    let dims = ModelInputDimensions::new(1, 5, 2).expect("次元の構築に失敗。");

    let error = engine
        .evaluate_query_with_cache(
            &state,
            &state.state_mask_for_batch(1),
            &[100; 5],
            &[1; 5],
            &[1, 5],
            &[0],
            dims,
        )
        .expect_err("範囲外の位置の拒否に失敗。");

    assert!(
        matches!(error, RuntimeError::InvalidTensorData(_)),
        "エラーの種類の確認に失敗: {error}"
    );
}

/// 分離構成の 1 問と複数問の推論は、どちらも質問の系列長を 4 の倍数にして渡す。
#[test]
fn test_dual_question_routes_pad_query_sequence_length() {
    let engine = dual_engine(&build_length_scaled_model(
        &QUERY_INPUTS,
        Some("2.0"),
        "query_ids",
    ));
    let tokenizer = tokenizer();
    let state = cached_state();
    let questions = varied_length_questions();
    let tokenized: Vec<TokenizedQuestion> = questions
        .values()
        .map(|q| tokenizer.encode_query(q).expect("エンコードに失敗。"))
        .collect();
    assert_covers_all_remainders(&tokenized);

    for ((id, question), item) in questions.iter().zip(&tokenized) {
        let padded = item.input_ids.len().next_multiple_of(4);

        let logits = engine
            .forward_query_raw(&state, item)
            .expect("推論に失敗。");
        assert_eq!(
            logits,
            length_logits(item, padded),
            "質問 {id} の系列長の確認に失敗。"
        );

        let answer = engine
            .predict_single_question(&tokenizer, &state, Some(STATE), question, &calibration())
            .expect("推論に失敗。");
        assert_answer_uses_length("1 問の推論", &answer, question, item, padded);
    }

    for chunk_size in [1, 2, 6] {
        let answers = engine
            .evaluate_batch_questions_with_cache(
                &tokenizer,
                &state,
                Some(STATE),
                &questions,
                &calibration(),
                None,
                chunk_size,
            )
            .unwrap_or_else(|e| panic!("分割 {chunk_size} の推論に失敗: {e}"));

        assert_eq!(answers.len(), questions.len());
        let entries: Vec<(&String, &Question)> = questions.iter().collect();
        for (chunk, items) in entries.chunks(chunk_size).zip(tokenized.chunks(chunk_size)) {
            let longest = items.iter().map(|t| t.input_ids.len()).max().unwrap_or(0);
            for (&(id, question), item) in chunk.iter().zip(items) {
                assert_answer_uses_length(
                    &format!("分割 {chunk_size} の質問 {id}"),
                    &answers[id],
                    question,
                    item,
                    longest.next_multiple_of(4),
                );
            }
        }
    }
}
