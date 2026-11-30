//! # 推論経路ごとの質問の型の受け渡しテスト
//!
//! State キャッシュ、粗密探索、階層ルーティング、DAG 実行の各経路が、
//! 質問の型をモデルまで渡すことを検証する。
//! 型が混ざった複数の質問が、型で分けられずに同じバッチにまとまることも検証する。
//! 各行が入る実行の行数を調べ、実行の回数は数えない。
//! Score の確率が、モデルが `[OP]` ごとに返すロジットの softmax となることも検証する。
//! Noul の確率が、真と偽の `[OP]` のロジットの softmax の真の側となることも検証する。
//! 型や実行のまとまりで候補間の差が変わる最小の ONNX モデルと、最小のトークナイザーを使う。
//! 実モデルは使わない。

#[path = "support/minimal_onnx.rs"]
mod minimal_onnx;

use std::sync::Arc;

use indexmap::IndexMap;
use minimal_onnx::{
    build_batch_counting_model, build_model, build_remainder_model, build_type_scaled_model,
};
use ort::value::Value;

use sokuto_core::contract::calibration::{CalibrationConfig, TemperatureMap};
use sokuto_core::contract::model_spec::question_type_id;
use sokuto_core::decision::evaluate_question;
use sokuto_core::schema::{Answer, AnswerPayload, Question, QuestionType};
use sokuto_runtime::dag::{
    DagDefinition, DagNode, InProcessDagExecutor, NodeCondition, NodeConditionOp,
};
use sokuto_runtime::engine::{
    BatchInferenceOptions, CacheCompressionMode, CachedStateFeatures, CoarseScorer,
    CoarseToFineConfig, DualSessionEngine, InferenceEngine, SessionConfig, StateCacheManager,
    filter_top_candidates,
};
use sokuto_runtime::tokenizer::{JevTokenizer, TokenizedQuestion};
#[allow(deprecated)]
use sokuto_runtime::{HierarchicalEngine, HierarchicalPredictor};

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

/// 単一モデル構成の、型の入力を持つ入力テンソル名一覧。
const SINGLE_INPUTS: [&str; 4] = ["input_ids", "attention_mask", "op_indices", "question_type"];

/// 分離構成の質問側モデルの、型の入力を持つ入力テンソル名一覧。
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

/// 最小のトークナイザーを生成する。
fn tokenizer() -> JevTokenizer {
    let inner = MINIMAL_TOKENIZER
        .parse::<tokenizers::Tokenizer>()
        .expect("トークナイザー定義の読み込みに失敗。");
    JevTokenizer::from_tokenizer_with_max_length(inner, 512).expect("トークナイザーの生成に失敗。")
}

/// 指定した単一モデルを読み込んだエンジンを生成する。
fn load_single_engine(model: &[u8]) -> InferenceEngine {
    InferenceEngine::from_bytes(model, SessionConfig::cpu_only())
        .expect("単一モデルの読み込みに失敗。")
}

/// 型で候補間の差が変わる単一モデルのエンジンを生成する。
fn single_engine() -> InferenceEngine {
    load_single_engine(&build_type_scaled_model(&SINGLE_INPUTS, Some("2.0")))
}

/// 指定した質問側モデルを持つ、分離構成のエンジンを生成する。
///
/// State 側のモデルは読み込みにだけ使う。State の特徴量は [`cached_state`] で直接作る。
fn load_dual_engine(query_model: &[u8]) -> DualSessionEngine {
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

/// 型で候補間の差が変わる質問側モデルを持つ、分離構成のエンジンを生成する。
fn dual_engine() -> DualSessionEngine {
    load_dual_engine(&build_type_scaled_model(&QUERY_INPUTS, Some("2.0")))
}

/// 長さ 2、次元 4 のゼロ埋めした State 特徴量を作る。
fn cached_state() -> CachedStateFeatures {
    let hidden =
        Value::from_array(([1usize, 2, 4], vec![0.0f32; 8])).expect("State 特徴量の作成に失敗。");
    CachedStateFeatures::new_raw(1u64, vec![1, 2, 4], hidden.into_dyn(), 32, Vec::new())
        .expect("キャッシュエントリの作成に失敗。")
}

/// 確率が飽和しないように、全ての型の温度を大きくした較正設定を作る。
fn calibration() -> CalibrationConfig {
    let temperature_map = TemperatureMap {
        choice: IndexMap::new(),
        score: IndexMap::new(),
        noul: 100.0,
        noul_bias: 0.0,
    };
    CalibrationConfig::new("1.0", temperature_map).with_default_temperature(100.0)
}

/// 指定した説明文の Choice 質問を作る。候補の識別子は `c0`, `c1`, ... とする。
fn choice_question(descriptions: &[&str]) -> Question {
    let criteria = descriptions
        .iter()
        .enumerate()
        .map(|(i, text)| (format!("c{i}"), (*text).to_string()))
        .collect();
    Question::new_choice("対応を選んでください。", criteria)
}

/// 3 つの型が混ざる質問群。分割して推論したときに型の並びが分割ごとに変わる順にする。
fn mixed_questions() -> IndexMap<String, Question> {
    let levels = |texts: &[&str]| texts.iter().map(|t| (*t).to_string()).collect();
    IndexMap::from([
        (
            "urgency".to_string(),
            Question::new_score("緊急度を評価してください。", levels(&["低", "中", "高"])),
        ),
        (
            "wants_refund".to_string(),
            Question::new_noul("返金を求めている。"),
        ),
        (
            "action".to_string(),
            choice_question(&["返金", "交換", "案内"]),
        ),
        (
            "is_complaint".to_string(),
            Question::new_noul("苦情である。"),
        ),
        (
            "satisfaction".to_string(),
            Question::new_score("満足度を評価してください。", levels(&["不満", "満足"])),
        ),
    ])
}

/// 型で候補間の差が変わるモデルが、指定した型の番号に対して返すロジット。
fn scaled_logits(tokenized: &TokenizedQuestion, type_id: i64) -> Vec<f64> {
    tokenized
        .op_indices
        .iter()
        .map(|&index| (index * (type_id + 1)) as f64)
        .collect()
}

/// 質問の型を渡したときに期待する判定を返す。
///
/// 別の型を渡した場合の判定と異なることも確かめ、型の取り違えを検出できる条件にする。
fn expected_payload(question: &Question, tokenized: &TokenizedQuestion) -> AnswerPayload {
    let evaluate = |type_id| {
        evaluate_question(question, &scaled_logits(tokenized, type_id), &calibration())
            .expect("期待値の計算に失敗。")
            .payload
    };
    let own_id = question_type_id(question.question_type);
    let expected = evaluate(own_id);
    for other_id in (0..3).filter(|&id| id != own_id) {
        assert_ne!(
            expected,
            evaluate(other_id),
            "型の番号 {own_id} と {other_id} の判定の区別に失敗。"
        );
    }
    expected
}

/// State キャッシュを使う複数問の推論は、分割の大きさによらず、質問ごとの型を渡す。
#[test]
fn test_dual_batch_questions_with_cache_pass_each_question_type() {
    let engine = dual_engine();
    let tokenizer = tokenizer();
    let state = cached_state();
    let questions = mixed_questions();

    for chunk_size in [1, 2, 8] {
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
        for (id, question) in &questions {
            let tokenized = tokenizer
                .encode_query(question)
                .expect("エンコードに失敗。");
            assert_eq!(
                answers[id].payload,
                expected_payload(question, &tokenized),
                "分割 {chunk_size} の質問 {id} の型の受け渡しに失敗。"
            );
        }
    }
}

/// State キャッシュを使う 1 問の推論は、質問の型を渡す。
#[test]
fn test_dual_single_question_passes_question_type() {
    let engine = dual_engine();
    let tokenizer = tokenizer();
    let state = cached_state();

    for (id, question) in &mixed_questions() {
        let tokenized = tokenizer
            .encode_query(question)
            .expect("エンコードに失敗。");

        let answer = engine
            .predict_single_question(&tokenizer, &state, Some(STATE), question, &calibration())
            .unwrap_or_else(|e| panic!("質問 {id} の推論に失敗: {e}"));
        assert_eq!(
            answer.payload,
            expected_payload(question, &tokenized),
            "質問 {id} の型の受け渡しに失敗。"
        );

        let logits = engine
            .forward_question_raw(&tokenizer, &state, question)
            .unwrap_or_else(|e| panic!("質問 {id} のロジットの取得に失敗: {e}"));
        assert_eq!(
            logits,
            scaled_logits(&tokenized, question_type_id(question.question_type)),
            "質問 {id} のロジットの型の受け渡しに失敗。"
        );
    }
}

/// 階層ルーティングが使う推論の窓口は、どの構成でも質問の型を渡す。
#[test]
#[allow(deprecated)]
fn test_hierarchical_predictors_pass_question_type() {
    let single = single_engine();
    let dual = dual_engine();
    let tokenizer = tokenizer();
    let state = cached_state();
    let state_ids = tokenizer
        .encode_state(STATE)
        .expect("State のエンコードに失敗。");

    for (id, question) in &mixed_questions() {
        let type_id = question_type_id(question.question_type);
        let with_state = tokenizer
            .encode_question(STATE, question)
            .expect("エンコードに失敗。");
        let query_only = tokenizer
            .encode_query(question)
            .expect("エンコードに失敗。");

        let predictors: [(
            &str,
            Box<dyn HierarchicalPredictor + '_>,
            &TokenizedQuestion,
        ); 5] = [
            ("単一", Box::new((&single, &tokenizer)), &with_state),
            (
                "単一 (State の事前エンコード)",
                Box::new((&single, &tokenizer, state_ids.as_slice())),
                &with_state,
            ),
            ("分離", Box::new((&dual, &state, &tokenizer)), &query_only),
            (
                "列挙型の単一",
                Box::new((HierarchicalEngine::Single(&single), &tokenizer)),
                &with_state,
            ),
            (
                "列挙型の分離",
                Box::new((
                    HierarchicalEngine::Dual {
                        engine: &dual,
                        cached_state: &state,
                    },
                    &tokenizer,
                )),
                &query_only,
            ),
        ];

        for (route, predictor, tokenized) in &predictors {
            let logits = predictor
                .forward_fine_raw(STATE, question)
                .unwrap_or_else(|e| panic!("{route} の質問 {id} の推論に失敗: {e}"));
            assert_eq!(
                logits,
                scaled_logits(tokenized, type_id),
                "{route} の質問 {id} の型の受け渡しに失敗。"
            );
        }
    }
}

/// 候補の出現順が後ろであるほど高い点を付ける、粗選考のテスト用スコアラー。
struct LaterFirstScorer;

impl CoarseScorer for LaterFirstScorer {
    fn score_candidates_iter(
        &self,
        _query: &str,
        candidates: &mut dyn ExactSizeIterator<Item = (&str, &str)>,
    ) -> sokuto_runtime::Result<Vec<f32>> {
        Ok((0..candidates.len()).map(|i| i as f32).collect())
    }
}

/// 候補を 2 件に絞り込む粗密探索の設定を作る。
fn coarse_config() -> CoarseToFineConfig {
    CoarseToFineConfig {
        threshold: 2,
        top_m: 2.try_into().expect("抽出する候補数の指定に失敗。"),
        preserve_negative: false,
        ..CoarseToFineConfig::default()
    }
}

/// 粗密探索を発動しない質問は、通常の推論で質問の型を渡す。
#[test]
fn test_coarse_to_fine_bypass_passes_question_type() {
    let engine = single_engine();
    let tokenizer = tokenizer();
    let mut questions = mixed_questions();
    // 閾値以下の Choice も、絞り込みをせずに推論する。
    questions.insert("two_way".to_string(), choice_question(&["可", "不可"]));
    questions.shift_remove("action");

    for (id, question) in &questions {
        let tokenized = tokenizer
            .encode_question(STATE, question)
            .expect("エンコードに失敗。");

        let answer = engine
            .evaluate_question_coarse_to_fine_with_scorer(
                &tokenizer,
                STATE,
                question,
                &calibration(),
                &coarse_config(),
                &LaterFirstScorer,
            )
            .unwrap_or_else(|e| panic!("質問 {id} の推論に失敗: {e}"));
        assert_eq!(
            answer.payload,
            expected_payload(question, &tokenized),
            "質問 {id} の型の受け渡しに失敗。"
        );
    }
}

/// 絞り込みの対象になった Choice の回答が、期待する判定と一致することを確かめる。
///
/// 外れた候補の確率は 0 で、残った候補の確率は絞り込み後の質問を推論した値になる。
/// `expected_of` は、絞り込み後の質問とそのトークナイズ結果から、期待する判定を返す。
fn assert_coarse_choice_answer(
    answer: &Answer,
    question: &Question,
    tokenizer: &JevTokenizer,
    expected_of: impl Fn(&Question, &TokenizedQuestion) -> AnswerPayload,
) {
    let criteria = question
        .criteria
        .as_ref()
        .and_then(|c| c.as_map())
        .expect("候補の取得に失敗。");
    let selected = filter_top_candidates("", criteria, &coarse_config(), &LaterFirstScorer)
        .expect("絞り込みに失敗。")
        .selected;
    assert_eq!(selected.len(), 2);
    let sub_question = Question::new_choice(question.instructions.clone(), selected);
    let tokenized = tokenizer
        .encode_question(STATE, &sub_question)
        .expect("エンコードに失敗。");
    let AnswerPayload::Choice {
        probabilities: expected,
        ..
    } = expected_of(&sub_question, &tokenized)
    else {
        panic!("Choice の期待値の計算に失敗。");
    };

    let AnswerPayload::Choice { probabilities, .. } = &answer.payload else {
        panic!("Choice の回答の取得に失敗。");
    };
    assert_eq!(probabilities.len(), criteria.len());
    for (key, &probability) in probabilities {
        let expected_probability = expected.get(key).copied().unwrap_or(0.0);
        assert!(
            (probability - expected_probability).abs() < 1e-12,
            "候補 {key} の確率の確認に失敗: {probability} と {expected_probability}。"
        );
    }
}

/// 粗密探索で絞り込んだ後の推論は、Choice の型を渡す。
#[test]
fn test_coarse_to_fine_fine_pass_passes_choice_type() {
    let engine = single_engine();
    let tokenizer = tokenizer();
    let question = choice_question(&["返金", "交換", "案内", "保留"]);

    let answer = engine
        .evaluate_question_coarse_to_fine_with_scorer(
            &tokenizer,
            STATE,
            &question,
            &calibration(),
            &coarse_config(),
            &LaterFirstScorer,
        )
        .expect("推論に失敗。");

    assert_coarse_choice_answer(&answer, &question, &tokenizer, expected_payload);
}

/// 粗密探索を有効にした複数問の推論は、分割の大きさによらず、質問ごとの型を渡す。
///
/// 絞り込みの対象の Choice と、対象外の 3 つの型の質問を同じ呼び出しに混ぜる。
#[test]
fn test_batch_coarse_to_fine_passes_each_question_type() {
    let engine = single_engine();
    let tokenizer = tokenizer();
    let mut questions = mixed_questions();
    questions.insert("two_way".to_string(), choice_question(&["可", "不可"]));
    let config = coarse_config();
    let calib = calibration();
    assert!(config.is_applicable(&questions["action"]));
    assert!(!config.is_applicable(&questions["two_way"]));

    for chunk_size in [None, Some(1), Some(2)] {
        let mut options = BatchInferenceOptions::default()
            .with_coarse_to_fine(&config)
            .with_coarse_scorer(&LaterFirstScorer);
        if let Some(size) = chunk_size {
            options = options.with_chunk_size(size);
        }

        let answers = engine
            .evaluate_batch_questions_with_options(&tokenizer, STATE, &questions, &calib, options)
            .unwrap_or_else(|e| panic!("分割 {chunk_size:?} の推論に失敗: {e}"));

        assert_eq!(answers.len(), questions.len());
        for (id, question) in &questions {
            if config.is_applicable(question) {
                assert_coarse_choice_answer(&answers[id], question, &tokenizer, expected_payload);
                continue;
            }
            let tokenized = tokenizer
                .encode_question(STATE, question)
                .expect("エンコードに失敗。");
            assert_eq!(
                answers[id].payload,
                expected_payload(question, &tokenized),
                "分割 {chunk_size:?} の質問 {id} の型の受け渡しに失敗。"
            );
        }
    }
}

/// 実行の行数に応じるモデルが、指定した行数の実行で質問に返すロジット。
fn counted_logits(tokenized: &TokenizedQuestion, row_count: usize) -> Vec<f64> {
    let scale = question_type_id(tokenized.question_type) + row_count as i64;
    tokenized
        .op_indices
        .iter()
        .map(|&index| (index * scale) as f64)
        .collect()
}

/// 実行の行数に応じるモデルが、指定した行数の実行で質問に返す判定。
fn counted_payload(
    question: &Question,
    tokenized: &TokenizedQuestion,
    row_count: usize,
) -> AnswerPayload {
    evaluate_question(
        question,
        &counted_logits(tokenized, row_count),
        &calibration(),
    )
    .expect("期待値の計算に失敗。")
    .payload
}

/// 質問を先頭から `chunk_size` 件ずつ実行する場合に、`index` 番目の質問が入る実行の行数。
fn rows_in_chunk(index: usize, total: usize, chunk_size: usize) -> usize {
    let start = index / chunk_size * chunk_size;
    chunk_size.min(total - start)
}

/// 回答の並びが、質問の並びと同じであることを確かめる。
fn assert_question_order<V>(answers: &IndexMap<String, V>, questions: &IndexMap<String, Question>) {
    assert!(
        answers.keys().eq(questions.keys()),
        "回答の並びの確認に失敗: {:?}。",
        answers.keys().collect::<Vec<_>>()
    );
}

/// 3 つの型が混ざる質問群は、型で分けずに、全ての行を同じ実行に渡す。
#[test]
fn test_single_batch_runs_mixed_types_in_one_batch() {
    let engine = load_single_engine(&build_batch_counting_model(&SINGLE_INPUTS, Some("2.0")));
    let tokenizer = tokenizer();
    let questions = mixed_questions();

    let logits = engine
        .forward_batch_questions(&tokenizer, STATE, &questions)
        .expect("推論に失敗。");

    assert_question_order(&logits, &questions);
    for (id, question) in &questions {
        let tokenized = tokenizer
            .encode_question(STATE, question)
            .expect("エンコードに失敗。");
        assert_eq!(
            logits[id],
            counted_logits(&tokenized, questions.len()),
            "質問 {id} の一括実行の確認に失敗。"
        );
    }
}

/// 生ロジットの分割推論は、型が混ざっていても、分割の大きさだけで実行を分ける。
#[test]
fn test_single_raw_logits_split_mixed_types_only_by_chunk_size() {
    let engine = load_single_engine(&build_batch_counting_model(&SINGLE_INPUTS, Some("2.0")));
    let tokenizer = tokenizer();
    let questions = mixed_questions();
    let total = questions.len();

    for chunk_size in [total, total + 1, 3, 2, 1] {
        let logits = engine
            .forward_batch_questions_chunked(&tokenizer, STATE, &questions, chunk_size)
            .unwrap_or_else(|e| panic!("分割 {chunk_size} の推論に失敗: {e}"));

        assert_question_order(&logits, &questions);
        for (index, (id, question)) in questions.iter().enumerate() {
            let tokenized = tokenizer
                .encode_question(STATE, question)
                .expect("エンコードに失敗。");
            let rows = rows_in_chunk(index, total, chunk_size);
            assert_eq!(
                logits[id],
                counted_logits(&tokenized, rows),
                "分割 {chunk_size} の質問 {id} の実行のまとまりの確認に失敗。"
            );
        }
    }
}

/// 複数問の推論は、型が混ざっていても、分割の大きさだけで実行を分ける。
///
/// 分割の大きさ 3 では、[`mixed_questions`] を型の順に並べ替えてから分けると、
/// 型の順がどれでも、行数の変わる質問が出る。
#[test]
fn test_single_batch_splits_mixed_types_only_by_chunk_size() {
    let engine = load_single_engine(&build_batch_counting_model(&SINGLE_INPUTS, Some("2.0")));
    let tokenizer = tokenizer();
    let questions = mixed_questions();
    let total = questions.len();
    let calib = calibration();

    for chunk_size in [
        None,
        Some(total),
        Some(total + 1),
        Some(3),
        Some(2),
        Some(1),
    ] {
        let mut options = BatchInferenceOptions::default().with_include_logits(true);
        if let Some(size) = chunk_size {
            options = options.with_chunk_size(size);
        }

        let answers = engine
            .evaluate_batch_questions_with_options(&tokenizer, STATE, &questions, &calib, options)
            .unwrap_or_else(|e| panic!("分割 {chunk_size:?} の推論に失敗: {e}"));

        assert_question_order(&answers, &questions);
        for (index, (id, question)) in questions.iter().enumerate() {
            let tokenized = tokenizer
                .encode_question(STATE, question)
                .expect("エンコードに失敗。");
            let rows = rows_in_chunk(index, total, chunk_size.unwrap_or(total));
            assert_eq!(
                answers[id].logits,
                Some(counted_logits(&tokenized, rows)),
                "分割 {chunk_size:?} の質問 {id} の実行のまとまりの確認に失敗。"
            );
        }
    }
}

/// 粗密探索を有効にした複数問の推論は、型が混ざっていても、分割の大きさだけで実行を分ける。
///
/// 絞り込む Choice も、ほかの型の質問と同じ分割に入る。
#[test]
fn test_batch_coarse_to_fine_splits_mixed_types_only_by_chunk_size() {
    let engine = load_single_engine(&build_batch_counting_model(&SINGLE_INPUTS, Some("2.0")));
    let tokenizer = tokenizer();
    let questions = mixed_questions();
    let total = questions.len();
    let calib = calibration();
    let config = coarse_config();
    assert!(config.is_applicable(&questions["action"]));

    for chunk_size in [None, Some(3), Some(2), Some(1)] {
        let mut options = BatchInferenceOptions::default()
            .with_coarse_to_fine(&config)
            .with_coarse_scorer(&LaterFirstScorer)
            .with_include_logits(true);
        if let Some(size) = chunk_size {
            options = options.with_chunk_size(size);
        }

        let answers = engine
            .evaluate_batch_questions_with_options(&tokenizer, STATE, &questions, &calib, options)
            .unwrap_or_else(|e| panic!("分割 {chunk_size:?} の推論に失敗: {e}"));

        assert_question_order(&answers, &questions);
        for (index, (id, question)) in questions.iter().enumerate() {
            let rows = rows_in_chunk(index, total, chunk_size.unwrap_or(total));
            // 絞り込んだ質問の回答はロジットを持たないため、確率で行数を確かめる。
            if config.is_applicable(question) {
                assert_coarse_choice_answer(
                    &answers[id],
                    question,
                    &tokenizer,
                    |sub_question, tokenized| counted_payload(sub_question, tokenized, rows),
                );
                continue;
            }
            let tokenized = tokenizer
                .encode_question(STATE, question)
                .expect("エンコードに失敗。");
            assert_eq!(
                answers[id].logits,
                Some(counted_logits(&tokenized, rows)),
                "分割 {chunk_size:?} の質問 {id} の実行のまとまりの確認に失敗。"
            );
        }
    }
}

/// State キャッシュを使う複数問の推論は、型が混ざっていても、分割の大きさだけで実行を分ける。
///
/// この経路の回答はロジットを持たないため、判定の値で実行の行数を確かめる。
#[test]
fn test_dual_batch_splits_mixed_types_only_by_chunk_size() {
    let engine = load_dual_engine(&build_batch_counting_model(&QUERY_INPUTS, Some("2.0")));
    let tokenizer = tokenizer();
    let state = cached_state();
    let questions = mixed_questions();
    let total = questions.len();
    let calib = calibration();

    for chunk_size in [total, total + 1, 3, 2, 1] {
        let answers = engine
            .evaluate_batch_questions_with_cache(
                &tokenizer,
                &state,
                Some(STATE),
                &questions,
                &calib,
                None,
                chunk_size,
            )
            .unwrap_or_else(|e| panic!("分割 {chunk_size} の推論に失敗: {e}"));

        assert_question_order(&answers, &questions);
        for (index, (id, question)) in questions.iter().enumerate() {
            let tokenized = tokenizer
                .encode_query(question)
                .expect("エンコードに失敗。");
            let evaluate = |rows| counted_payload(question, &tokenized, rows);
            let rows = rows_in_chunk(index, total, chunk_size);
            let expected = evaluate(rows);
            for other_rows in (1..=total).filter(|&other| other != rows) {
                assert_ne!(
                    expected,
                    evaluate(other_rows),
                    "行数 {rows} と {other_rows} の判定の区別に失敗。"
                );
            }
            assert_eq!(
                answers[id].payload, expected,
                "分割 {chunk_size} の質問 {id} の実行のまとまりの確認に失敗。"
            );
        }
    }
}

/// DAG の各推論ノードは、そのノードの質問の型を渡す。
#[tokio::test]
async fn test_dag_inference_nodes_pass_question_type() {
    let tokenizer = Arc::new(tokenizer());
    let executor = InProcessDagExecutor::new(
        Arc::new(single_engine()),
        Arc::clone(&tokenizer),
        calibration(),
    );
    let questions = mixed_questions();
    let ids: Vec<&String> = questions.keys().collect();
    // 質問を順につないだ、一本道の DAG にする。
    let nodes = questions
        .iter()
        .enumerate()
        .map(|(i, (id, question))| {
            let conditions = ids.get(i + 1).map_or_else(Vec::new, |next| {
                vec![NodeCondition {
                    field: "confidence".to_string(),
                    op: NodeConditionOp::Gte,
                    value: Some(serde_json::json!(0.0)),
                    target_node: (*next).clone(),
                }]
            });
            (id.clone(), DagNode::inference(question.clone(), conditions))
        })
        .collect();
    let dag = DagDefinition {
        dag_id: "typed_chain".to_string(),
        timeout_ms: 30_000,
        entry_node: ids[0].clone(),
        nodes,
    };

    let result = executor
        .execute(STATE, &dag)
        .await
        .expect("DAG の実行に失敗。");

    assert_eq!(result.execution_path.len(), questions.len());
    for (id, question) in &questions {
        let tokenized = tokenizer
            .encode_question(STATE, question)
            .expect("エンコードに失敗。");
        let answer = result.steps[id]
            .answer
            .as_ref()
            .unwrap_or_else(|| panic!("ノード {id} の回答の取得に失敗。"));
        assert_eq!(
            answer.payload,
            expected_payload(question, &tokenized),
            "ノード {id} の型の受け渡しに失敗。"
        );
    }
}

/// softmax の定義式で、温度 `temperature` の確率を求める。推論側の数理の関数は使わない。
fn softmax_by_definition(logits: &[f64], temperature: f64) -> Vec<f64> {
    let weights: Vec<f64> = logits.iter().map(|z| (z / temperature).exp()).collect();
    let total: f64 = weights.iter().sum();
    weights.iter().map(|w| w / total).collect()
}

/// Score の確率が、指定した `[OP]` ごとのロジットの softmax と一致することを確かめる。
fn assert_score_softmax(route: &str, answer: &Answer, logits: &[f64], temperature: f64) {
    let expected = softmax_by_definition(logits, temperature);
    let probabilities = answer.probabilities().expect("確率の取得に失敗。");
    assert_eq!(
        probabilities.len(),
        expected.len(),
        "{route}: 段階数の確認に失敗。"
    );
    for (level, &expected_probability) in expected.iter().enumerate() {
        let actual = probabilities[level.to_string().as_str()];
        assert!(
            (actual - expected_probability).abs() < 1e-12,
            "{route}: 段階 {level} の確率の確認に失敗: {actual} と {expected_probability}。"
        );
    }
}

/// 型で候補間の差が変わるモデルが、Score の型の番号に対して返すロジット。
fn scaled_score_logits(tokenized: &TokenizedQuestion) -> Vec<f64> {
    scaled_logits(tokenized, question_type_id(QuestionType::Score))
}

/// 剰余のモデルが、`[OP]` の位置を割る数。テストの Score の質問は、どれもロジットが昇順にならない。
const REMAINDER_MODULUS: u64 = 4;

/// 剰余のモデルが返すロジット。
fn remainder_logits(tokenized: &TokenizedQuestion) -> Vec<f64> {
    tokenized
        .op_indices
        .iter()
        .map(|&index| index.rem_euclid(REMAINDER_MODULUS as i64) as f64)
        .collect()
}

/// 単一モデルと分離構成の 1 問と複数問の推論で、
/// Score の確率はモデルの `[OP]` ごとのロジットの softmax である。
///
/// 段階数の違う Score と候補の多い Choice を同じバッチにまとめ、
/// Score の行の末尾にパディングが入る条件にする。段階の説明文の語数を変え、`[OP]` の間隔を質問ごとに変える。
/// 温度は段階数の区間ごとに分け、ほかの型には別の値を指定する。
/// ロジットは、候補の順に増えるモデルと、増減するモデルの両方で確かめる。
/// 単一モデルの複数問は、サーバーと同じく粗密探索を指定した場合も確かめる。
#[test]
fn test_score_probabilities_are_softmax_of_op_logits() {
    const SHORT_TEMPERATURE: f64 = 4.0;
    const LONG_TEMPERATURE: f64 = 8.0;
    let calib = CalibrationConfig::from_json_str(
        r#"{
            "version": "1.0",
            "default_temperature": 100.0,
            "temperature_map": {
                "choice": {},
                "score": {"2-5": 4.0, "6-10": 8.0},
                "noul": 100.0
            }
        }"#,
    )
    .expect("較正設定の読み込みに失敗。");
    let score = |levels: &[&str]| {
        Question::new_score(
            "評価してください。",
            levels.iter().map(|t| (*t).to_string()).collect(),
        )
    };
    let scores: [(&str, Question, f64); 3] = [
        ("two", score(&["不 満", "満足"]), SHORT_TEMPERATURE),
        (
            "three",
            score(&["低", "中 くらい", "高 め の 値"]),
            SHORT_TEMPERATURE,
        ),
        (
            "seven",
            score(&["一", "二 二", "三", "四 四 四", "五", "六 六", "七"]),
            LONG_TEMPERATURE,
        ),
    ];
    let mut questions: IndexMap<String, Question> = scores
        .iter()
        .map(|(id, question, _)| ((*id).to_string(), question.clone()))
        .collect();
    questions.insert(
        "action".to_string(),
        choice_question(&["a", "b", "c", "d", "e", "f", "g", "h"]),
    );

    // 絞り込みの対象が無くても、粗密探索を指定すると、判定を導く分岐が変わる。
    let coarse = CoarseToFineConfig::default();
    assert!(questions.values().all(|q| !coarse.is_applicable(q)));

    let tokenizer = tokenizer();
    let state = cached_state();
    for (id, question, _) in &scores {
        for tokenized in [
            tokenizer.encode_question(STATE, question),
            tokenizer.encode_query(question),
        ] {
            let logits = remainder_logits(&tokenized.expect("エンコードに失敗。"));
            assert!(
                !logits.is_sorted(),
                "質問 {id} のロジットが昇順にならない条件の確認に失敗: {logits:?}。"
            );
        }
    }

    type LogitsOf = fn(&TokenizedQuestion) -> Vec<f64>;
    let remainder_model =
        |inputs: &[&str]| build_remainder_model(inputs, Some("2.0"), REMAINDER_MODULUS);
    let models = [
        (
            "候補の順に増えるロジット",
            single_engine(),
            dual_engine(),
            scaled_score_logits as LogitsOf,
        ),
        (
            "増減するロジット",
            load_single_engine(&remainder_model(&SINGLE_INPUTS)),
            load_dual_engine(&remainder_model(&QUERY_INPUTS)),
            remainder_logits as LogitsOf,
        ),
    ];

    for (model, single, dual, logits_of) in &models {
        for chunk_size in [None, Some(2)] {
            for coarse_config in [None, Some(&coarse)] {
                let mut options = BatchInferenceOptions::default();
                if let Some(size) = chunk_size {
                    options = options.with_chunk_size(size);
                }
                if let Some(config) = coarse_config {
                    options = options.with_coarse_to_fine(config);
                }
                let route = format!(
                    "{model}、単一モデルの複数問 (分割 {chunk_size:?}、粗密探索の指定 {})",
                    coarse_config.is_some()
                );
                let answers = single
                    .evaluate_batch_questions_with_options(
                        &tokenizer, STATE, &questions, &calib, options,
                    )
                    .unwrap_or_else(|e| panic!("{route} の推論に失敗: {e}"));
                for (id, question, temperature) in &scores {
                    let tokenized = tokenizer
                        .encode_question(STATE, question)
                        .expect("エンコードに失敗。");
                    assert_score_softmax(
                        &format!("{route} の {id}"),
                        &answers[*id],
                        &logits_of(&tokenized),
                        *temperature,
                    );
                }
            }
        }

        for chunk_size in [questions.len(), 2] {
            let route = format!("{model}、分離構成の複数問 (分割 {chunk_size})");
            let answers = dual
                .evaluate_batch_questions_with_cache(
                    &tokenizer,
                    &state,
                    Some(STATE),
                    &questions,
                    &calib,
                    None,
                    chunk_size,
                )
                .unwrap_or_else(|e| panic!("{route} の推論に失敗: {e}"));
            for (id, question, temperature) in &scores {
                let tokenized = tokenizer
                    .encode_query(question)
                    .expect("エンコードに失敗。");
                assert_score_softmax(
                    &format!("{route} の {id}"),
                    &answers[*id],
                    &logits_of(&tokenized),
                    *temperature,
                );
            }
        }

        for (id, question, temperature) in &scores {
            let tokenized = tokenizer
                .encode_question(STATE, question)
                .expect("エンコードに失敗。");
            let answer = single
                .predict_single_question(&tokenizer, STATE, question, &calib)
                .unwrap_or_else(|e| panic!("{model}、質問 {id} の推論に失敗: {e}"));
            assert_score_softmax(
                &format!("{model}、単一モデルの 1 問の {id}"),
                &answer,
                &logits_of(&tokenized),
                *temperature,
            );

            let tokenized = tokenizer
                .encode_query(question)
                .expect("エンコードに失敗。");
            let answer = dual
                .predict_single_question(&tokenizer, &state, Some(STATE), question, &calib)
                .unwrap_or_else(|e| panic!("{model}、質問 {id} の推論に失敗: {e}"));
            assert_score_softmax(
                &format!("{model}、分離構成の 1 問の {id}"),
                &answer,
                &logits_of(&tokenized),
                *temperature,
            );
        }
    }
}

/// Noul の確率が、真と偽の `[OP]` のロジットの softmax の、真の側と一致することを確かめる。
fn assert_noul_softmax(route: &str, answer: &Answer, logits: &[f64], temperature: f64) {
    assert_eq!(logits.len(), 2, "{route}: ロジット数の確認に失敗。");
    let expected = softmax_by_definition(logits, temperature)[0];
    let actual = answer
        .as_noul()
        .unwrap_or_else(|| panic!("{route}: 確率の取得に失敗。"));
    assert!(
        (actual - expected).abs() < 1e-12,
        "{route}: 確率の確認に失敗: {actual} と {expected}。"
    );
}

/// 型で候補間の差が変わるモデルが、Noul の型の番号に対して返すロジット。
fn scaled_noul_logits(tokenized: &TokenizedQuestion) -> Vec<f64> {
    scaled_logits(tokenized, question_type_id(QuestionType::Noul))
}

/// 単一モデルと分離構成の 1 問と複数問の推論で、
/// Noul の確率はモデルの `[OP]` ごとのロジットの softmax の、真の側である。
///
/// 候補の多い Choice を同じバッチにまとめ、Noul の行の末尾にパディングが入る条件にする。
/// Noul の候補の説明は固定で `[OP]` の間隔が変わらないため、指示文の語数を 1 語ずつ増やして
/// `[OP]` の位置をずらす。剰余のモデルでは、真のロジットが大きい質問と小さい質問の両方になる。
/// Noul の温度には、ほかの型の温度と既定の温度と違う値を指定し、バイアス補正は指定しない。
/// 単一モデルの複数問は、サーバーと同じく粗密探索を指定した場合も確かめる。
/// 単一モデルの 1 問は、粗密探索の対象外として推論する経路も確かめる。
#[test]
fn test_noul_probability_is_softmax_of_op_logits() {
    const NOUL_TEMPERATURE: f64 = 4.0;
    let calib = CalibrationConfig::from_json_str(
        r#"{
            "version": "1.0",
            "default_temperature": 100.0,
            "temperature_map": {
                "choice": {"2+": 8.0},
                "score": {"2-5": 16.0},
                "noul": 4.0
            }
        }"#,
    )
    .expect("較正設定の読み込みに失敗。");
    let nouls: [(&str, Question); 4] = [
        ("one_word", Question::new_noul("返金")),
        ("two_words", Question::new_noul("返金を 求める")),
        ("three_words", Question::new_noul("全額の 返金を 求める")),
        (
            "four_words",
            Question::new_noul("今日 全額の 返金を 求める"),
        ),
    ];
    let mut questions: IndexMap<String, Question> = nouls
        .iter()
        .map(|(id, question)| ((*id).to_string(), question.clone()))
        .collect();
    // Noul の間に別の型を挟み、2 件ずつ分けると、型が混ざる分割と Noul だけの分割の両方ができる並びにする。
    questions.shift_insert(
        1,
        "action".to_string(),
        choice_question(&["a", "b", "c", "d", "e", "f", "g", "h"]),
    );
    questions.shift_insert(
        3,
        "urgency".to_string(),
        Question::new_score(
            "緊急度を評価してください。",
            vec!["低".to_string(), "高".to_string()],
        ),
    );

    // 絞り込みの対象が無くても、粗密探索を指定すると、判定を導く分岐が変わる。
    let coarse = CoarseToFineConfig::default();
    assert!(questions.values().all(|q| !coarse.is_applicable(q)));

    let tokenizer = tokenizer();
    let state = cached_state();
    type Encode = fn(&JevTokenizer, &Question) -> TokenizedQuestion;
    let encoders: [(&str, Encode); 2] = [
        ("State を含む入力", |tokenizer, question| {
            tokenizer
                .encode_question(STATE, question)
                .expect("エンコードに失敗。")
        }),
        ("質問だけの入力", |tokenizer, question| {
            tokenizer
                .encode_query(question)
                .expect("エンコードに失敗。")
        }),
    ];
    for (input, encode) in encoders {
        let logits: Vec<Vec<f64>> = nouls
            .iter()
            .map(|(_, question)| remainder_logits(&encode(&tokenizer, question)))
            .collect();
        assert!(
            logits.iter().any(|z| z[0] > z[1]) && logits.iter().any(|z| z[0] < z[1]),
            "{input}で真偽のロジットの大小が両方になる条件の確認に失敗: {logits:?}。"
        );
    }

    type LogitsOf = fn(&TokenizedQuestion) -> Vec<f64>;
    let remainder_model =
        |inputs: &[&str]| build_remainder_model(inputs, Some("2.0"), REMAINDER_MODULUS);
    let models = [
        (
            "候補の順に増えるロジット",
            single_engine(),
            dual_engine(),
            scaled_noul_logits as LogitsOf,
        ),
        (
            "増減するロジット",
            load_single_engine(&remainder_model(&SINGLE_INPUTS)),
            load_dual_engine(&remainder_model(&QUERY_INPUTS)),
            remainder_logits as LogitsOf,
        ),
    ];

    for (model, single, dual, logits_of) in &models {
        for chunk_size in [None, Some(2)] {
            for coarse_config in [None, Some(&coarse)] {
                let mut options = BatchInferenceOptions::default();
                if let Some(size) = chunk_size {
                    options = options.with_chunk_size(size);
                }
                if let Some(config) = coarse_config {
                    options = options.with_coarse_to_fine(config);
                }
                let route = format!(
                    "{model}、単一モデルの複数問 (分割 {chunk_size:?}、粗密探索の指定 {})",
                    coarse_config.is_some()
                );
                let answers = single
                    .evaluate_batch_questions_with_options(
                        &tokenizer, STATE, &questions, &calib, options,
                    )
                    .unwrap_or_else(|e| panic!("{route} の推論に失敗: {e}"));
                for (id, question) in &nouls {
                    let tokenized = tokenizer
                        .encode_question(STATE, question)
                        .expect("エンコードに失敗。");
                    assert_noul_softmax(
                        &format!("{route} の {id}"),
                        &answers[*id],
                        &logits_of(&tokenized),
                        NOUL_TEMPERATURE,
                    );
                }
            }
        }

        for chunk_size in [questions.len(), 2] {
            let route = format!("{model}、分離構成の複数問 (分割 {chunk_size})");
            let answers = dual
                .evaluate_batch_questions_with_cache(
                    &tokenizer,
                    &state,
                    Some(STATE),
                    &questions,
                    &calib,
                    None,
                    chunk_size,
                )
                .unwrap_or_else(|e| panic!("{route} の推論に失敗: {e}"));
            for (id, question) in &nouls {
                let tokenized = tokenizer
                    .encode_query(question)
                    .expect("エンコードに失敗。");
                assert_noul_softmax(
                    &format!("{route} の {id}"),
                    &answers[*id],
                    &logits_of(&tokenized),
                    NOUL_TEMPERATURE,
                );
            }
        }

        for (id, question) in &nouls {
            let tokenized = tokenizer
                .encode_question(STATE, question)
                .expect("エンコードに失敗。");
            let answer = single
                .predict_single_question(&tokenizer, STATE, question, &calib)
                .unwrap_or_else(|e| panic!("{model}、質問 {id} の推論に失敗: {e}"));
            assert_noul_softmax(
                &format!("{model}、単一モデルの 1 問の {id}"),
                &answer,
                &logits_of(&tokenized),
                NOUL_TEMPERATURE,
            );

            let answer = single
                .evaluate_question_coarse_to_fine_with_scorer(
                    &tokenizer,
                    STATE,
                    question,
                    &calib,
                    &coarse,
                    &LaterFirstScorer,
                )
                .unwrap_or_else(|e| panic!("{model}、質問 {id} の推論に失敗: {e}"));
            assert_noul_softmax(
                &format!("{model}、粗密探索の対象外の 1 問の {id}"),
                &answer,
                &logits_of(&tokenized),
                NOUL_TEMPERATURE,
            );

            let tokenized = tokenizer
                .encode_query(question)
                .expect("エンコードに失敗。");
            let answer = dual
                .predict_single_question(&tokenizer, &state, Some(STATE), question, &calib)
                .unwrap_or_else(|e| panic!("{model}、質問 {id} の推論に失敗: {e}"));
            assert_noul_softmax(
                &format!("{model}、分離構成の 1 問の {id}"),
                &answer,
                &logits_of(&tokenized),
                NOUL_TEMPERATURE,
            );
        }
    }
}
