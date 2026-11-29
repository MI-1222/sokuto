//! # 推論経路ごとの質問の型の受け渡しテスト
//!
//! State キャッシュ、粗密探索、階層ルーティング、DAG 実行の各経路が、
//! 質問の型をモデルまで渡すことを検証する。
//! 型で候補間の差が変わる最小の ONNX モデルと、最小のトークナイザーを使う。実モデルは使わない。

#[path = "support/minimal_onnx.rs"]
mod minimal_onnx;

use std::sync::Arc;

use indexmap::IndexMap;
use minimal_onnx::{build_model, build_type_scaled_model};
use ort::value::Value;

use sokuto_core::contract::calibration::{CalibrationConfig, TemperatureMap};
use sokuto_core::contract::model_spec::question_type_id;
use sokuto_core::decision::evaluate_question;
use sokuto_core::schema::{Answer, AnswerPayload, Question};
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

/// 型で候補間の差が変わる単一モデルのエンジンを生成する。
fn single_engine() -> InferenceEngine {
    InferenceEngine::from_bytes(
        &build_type_scaled_model(&SINGLE_INPUTS, Some("2.0")),
        SessionConfig::cpu_only(),
    )
    .expect("単一モデルの読み込みに失敗。")
}

/// 型で候補間の差が変わる質問側モデルを持つ、分離構成のエンジンを生成する。
///
/// State 側のモデルは読み込みにだけ使う。State の特徴量は [`cached_state`] で直接作る。
fn dual_engine() -> DualSessionEngine {
    let cache = Arc::new(StateCacheManager::new(
        1024 * 1024,
        60,
        CacheCompressionMode::None,
    ));
    DualSessionEngine::from_bytes(
        &build_model(&["input_ids", "attention_mask", "op_indices"], None),
        &build_type_scaled_model(&QUERY_INPUTS, Some("2.0")),
        SessionConfig::cpu_only(),
        cache,
    )
    .expect("分離モデルの読み込みに失敗。")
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

/// 絞り込みの対象になった Choice の回答が、Choice の型で推論した値であることを確かめる。
///
/// 外れた候補の確率は 0 で、残った候補の確率は絞り込み後の質問を推論した値になる。
fn assert_coarse_choice_answer(answer: &Answer, question: &Question, tokenizer: &JevTokenizer) {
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
    } = expected_payload(&sub_question, &tokenized)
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

    assert_coarse_choice_answer(&answer, &question, &tokenizer);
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
                assert_coarse_choice_answer(&answers[id], question, &tokenizer);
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
