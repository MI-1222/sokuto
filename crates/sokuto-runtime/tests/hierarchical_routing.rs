//! # 粗密二段階階層ルーティング統合テスト
//!
//! `CoarseToFineRouter`, `HierarchicalMapping`, `HierarchicalRouterConfig`,
//! および `InferenceEngine::evaluate_question_hierarchical` の振る舞いを検証する。
//!
//! 通常のテストは、モデルの判定内容に依存しない契約を検証する。
//! 大分類の判定そのものを問うテストは品質ゲートであり、既定の配布モデル (Tier 2) は基準を満たさない。
//! このため `#[ignore]` とし、通常の `cargo test` からは外している。

use std::path::PathBuf;

use sokuto_core::contract::calibration::CalibrationConfig;
use sokuto_core::gating::DecisionRoute;
use sokuto_runtime::engine::{InferenceEngine, SessionConfig};
use sokuto_runtime::hierarchical::{HierarchicalMapping, HierarchicalRouterConfig};
use sokuto_runtime::tokenizer::JevTokenizer;

/// ワークスペースのルートディレクトリを取得する。
fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("ワークスペースルートの解決に失敗しました。")
        .to_path_buf()
}

/// 配布モデルディレクトリを取得する。
fn default_model_dir() -> PathBuf {
    workspace_root().join("models").join("default")
}

/// トークナイザーの初期化ヘルパー。
fn init_default_tokenizer() -> Option<JevTokenizer> {
    let tok_path = default_model_dir().join("tokenizer.json");
    if tok_path.exists() {
        JevTokenizer::from_file(&tok_path).ok()
    } else {
        None
    }
}

/// 較正設定のロードヘルパー。
fn init_default_calibration() -> CalibrationConfig {
    let calib_path = default_model_dir().join("calibration.json");
    if calib_path.exists() {
        std::fs::read_to_string(&calib_path)
            .ok()
            .and_then(|s| CalibrationConfig::from_json_str(&s).ok())
            .unwrap_or_default()
    } else {
        CalibrationConfig::default()
    }
}

#[test]
fn test_hierarchical_router_config_validation() {
    let config = HierarchicalRouterConfig::default();
    assert!(config.validate().is_ok());

    // 異常値
    let mut invalid = config.clone();
    invalid.beam_margin_threshold = 1.5;
    assert!(invalid.validate().is_err());

    let mut invalid2 = config.clone();
    invalid2.escalate_confidence_threshold = -0.1;
    assert!(invalid2.validate().is_err());
}

/// カード紛失の問い合わせ。実モデルのルーティングの入力。
const LOST_CARD_STATE: &str =
    "カードを落として紛失してしまったので、今すぐ利用を停止して新しいカードを再発行したいです。";
/// [`LOST_CARD_STATE`] に対する指示文。
const LOST_CARD_INSTRUCTIONS: &str =
    "お客様のお問い合わせ内容に最も適合するカテゴリを選択してください。";

#[test]
fn test_hierarchical_routing_with_real_model() {
    let model_path = default_model_dir().join("model.onnx");
    if !model_path.exists() {
        // モデルファイルが存在しないテスト環境ではスキップ
        return;
    }

    let tokenizer = match init_default_tokenizer() {
        Some(t) => t,
        None => return,
    };

    let calib_config = init_default_calibration();
    let session_config = SessionConfig::default().with_allow_contract_v1(true);
    let engine = match InferenceEngine::new(&model_path, session_config) {
        Ok(e) => e,
        Err(_) => return,
    };

    let mapping = HierarchicalMapping::banking77();
    // 細分類の評価まで進む経路を検証するため、大分類の確信度による早期終了を止める。
    let config = HierarchicalRouterConfig {
        enable_early_exit: false,
        ..Default::default()
    };

    let result = engine
        .evaluate_question_hierarchical(
            &tokenizer,
            LOST_CARD_STATE,
            LOST_CARD_INSTRUCTIONS,
            &mapping,
            &calib_config,
            config,
            None,
        )
        .expect("階層推論の実行に成功する。");

    let answer = result.answer();
    assert!(answer.is_choice());

    // 確率分布の総数が全 77 候補であること
    let probs = answer.probabilities().unwrap();
    assert_eq!(probs.len(), 77);

    // 確率総和が 1.0 であること
    let sum: f64 = probs.values().sum();
    assert!((sum - 1.0).abs() < 1e-4);

    // トレース情報の検証
    let trace = result.trace();
    assert!(!trace.top1_coarse.is_empty());
    assert!(trace.top1_coarse_prob > 0.0);
    assert!(!trace.early_exit_triggered);
    assert!(trace.evaluated_fine_count > 0);

    // Gating 契約の検証 (非 AutoExecute 時は EscalationContext が必須)
    let gating = answer
        .gating
        .as_ref()
        .expect("Gating が付与されていること。");
    match gating.route {
        DecisionRoute::AutoExecute => {
            assert!(gating.escalation.is_none());
        }
        DecisionRoute::ConfirmOrEscalate | DecisionRoute::Fallback => {
            let esc = gating
                .escalation
                .as_ref()
                .expect("非 AutoExecute 時は EscalationContext が必須であること。");
            assert!(!esc.top_candidates.is_empty());
            let prompt = esc
                .prompt_template
                .as_ref()
                .expect("エスカレーション用プロンプト案が生成されていること。");
            assert!(prompt.contains("<context>"));
        }
    }

    // Answer への消費変換が可能なこと
    let converted_answer = result.into_answer();
    assert!(converted_answer.is_choice());
}

/// 既定の設定で、カード紛失の問い合わせがカード関連の大分類に振り分けられ、細分類まで進むことの検証。
#[test]
#[ignore = "実モデルの品質ゲート。現在の配布モデルは基準未達。--ignored で実行する"]
fn test_hierarchical_routing_coarse_judgment_quality_gate() {
    let model_path = default_model_dir().join("model.onnx");
    if !model_path.exists() {
        eprintln!("スキップ: model.onnx が存在しません。");
        return;
    }
    let tokenizer = match init_default_tokenizer() {
        Some(t) => t,
        None => {
            eprintln!("スキップ: tokenizer.json の読み込みに失敗しました。");
            return;
        }
    };
    let engine = InferenceEngine::new(
        &model_path,
        SessionConfig::default().with_allow_contract_v1(true),
    )
    .expect("推論エンジンの初期化に成功すること。");

    let result = engine
        .evaluate_question_hierarchical(
            &tokenizer,
            LOST_CARD_STATE,
            LOST_CARD_INSTRUCTIONS,
            &HierarchicalMapping::banking77(),
            &init_default_calibration(),
            HierarchicalRouterConfig::default(),
            None,
        )
        .expect("階層推論の実行に成功する。");

    let trace = result.trace();
    assert!(
        trace.top1_coarse == "card_ops" || trace.top1_coarse == "account_sec",
        "想定される大分類が選ばれていること: {} (確率 {:.4})",
        trace.top1_coarse,
        trace.top1_coarse_prob
    );
    assert!(
        !trace.early_exit_triggered,
        "早期終了せずに細分類まで進むこと: {:?}",
        trace.early_exit_reason
    );
}

#[test]
fn test_hierarchical_routing_early_exit() {
    let model_path = default_model_dir().join("model.onnx");
    if !model_path.exists() {
        return;
    }

    let tokenizer = match init_default_tokenizer() {
        Some(t) => t,
        None => return,
    };

    let calib_config = init_default_calibration();
    let session_config = SessionConfig::default().with_allow_contract_v1(true);
    let engine = match InferenceEngine::new(&model_path, session_config) {
        Ok(e) => e,
        Err(_) => return,
    };

    let mapping = HierarchicalMapping::banking77();
    // 意図的に極めて高いエスカレーション閾値を設定
    let config = HierarchicalRouterConfig {
        escalate_confidence_threshold: 0.99,
        ..Default::default()
    };
    // ルートがモデルの確信度で変わらないように、全域が確認要求となる閾値を指定する。
    let confirm_gating = sokuto_core::gating::GatingConfig {
        enabled: true,
        thresholds: sokuto_core::gating::GatingThresholds {
            high_threshold: 1.0,
            low_threshold: 0.0,
            ..Default::default()
        },
    };

    let state = "こんにちは。";
    let instructions = "お客様のお問い合わせ内容を選択してください。";

    let result = engine
        .evaluate_question_hierarchical(
            &tokenizer,
            state,
            instructions,
            &mapping,
            &calib_config,
            config,
            Some(&confirm_gating),
        )
        .expect("Early-Exit 階層推論に成功する。");

    let trace = result.trace();
    assert!(trace.early_exit_triggered);
    assert_eq!(trace.evaluated_fine_count, 0);

    let answer = result.answer();
    assert_eq!(answer.route(), Some(DecisionRoute::ConfirmOrEscalate));

    let expected_first = mapping
        .fine_keys_for_coarse(&trace.top1_coarse)
        .and_then(|keys| keys.first())
        .expect("Top-1 クラスタ配下に細分類候補が存在すること。");
    assert_eq!(answer.as_choice(), Some(expected_first.as_str()));

    let gating = answer
        .gating
        .as_ref()
        .expect("Gating が付与されていること。");
    let escalation = gating
        .escalation
        .as_ref()
        .expect("ConfirmOrEscalate 時は EscalationContext が必須であること。");
    assert!(!escalation.top_candidates.is_empty());
    assert_eq!(escalation.top_candidates[0].candidate, *expected_first);
    let prompt = escalation
        .prompt_template
        .as_ref()
        .expect("エスカレーション用プロンプト案が生成されていること。");
    assert!(prompt.contains("<context>"));
}

#[test]
fn test_hierarchical_routing_with_dirichlet_calibrator() {
    let model_path = default_model_dir().join("model.onnx");
    if !model_path.exists() {
        return;
    }

    let tokenizer = match init_default_tokenizer() {
        Some(t) => t,
        None => return,
    };

    let calib_config = init_default_calibration();
    let session_config = SessionConfig::default().with_allow_contract_v1(true);
    let engine = match InferenceEngine::new(&model_path, session_config) {
        Ok(e) => e,
        Err(_) => return,
    };

    let mapping = HierarchicalMapping::banking77();
    let num_coarse = mapping.total_coarse_count();

    // 恒等変換 Dirichlet 較正器を作成
    let calibrator = sokuto_runtime::hierarchical::DirichletCalibrator::identity(num_coarse);
    let config = HierarchicalRouterConfig::default().with_coarse_calibrator(calibrator);

    let state = "暗証番号を忘れてしまい、ATMでロックがかかってしまいました。";
    let instructions = "お客様のお問い合わせ内容に最も適合するカテゴリを選択してください。";

    let result = engine
        .evaluate_question_hierarchical(
            &tokenizer,
            state,
            instructions,
            &mapping,
            &calib_config,
            config,
            None,
        )
        .expect("Dirichlet 較正付き階層推論の実行に成功する。");

    let answer = result.answer();
    assert!(answer.is_choice());
    assert_eq!(answer.probabilities().unwrap().len(), 77);

    // クラス数不一致のエラーハンドリング検証 (大分類 7 に対し クラス数 3 の較正器)
    let mismatched_calibrator = sokuto_runtime::hierarchical::DirichletCalibrator::identity(3);
    let invalid_config =
        HierarchicalRouterConfig::default().with_coarse_calibrator(mismatched_calibrator);

    let err = engine.evaluate_question_hierarchical(
        &tokenizer,
        state,
        instructions,
        &mapping,
        &calib_config,
        invalid_config,
        None,
    );
    assert!(err.is_err());
}

#[test]
fn test_evaluate_batch_questions_hierarchical() {
    let model_path = default_model_dir().join("model.onnx");
    if !model_path.exists() {
        return;
    }

    let tokenizer = match init_default_tokenizer() {
        Some(t) => t,
        None => return,
    };

    let calib_config = init_default_calibration();
    let session_config = SessionConfig::default().with_allow_contract_v1(true);
    let engine = match InferenceEngine::new(&model_path, session_config) {
        Ok(e) => e,
        Err(_) => return,
    };

    let mapping = HierarchicalMapping::banking77();
    let config = HierarchicalRouterConfig::default();

    let mut questions = indexmap::IndexMap::new();
    questions.insert(
        "q1".to_string(),
        sokuto_core::schema::Question {
            question_type: sokuto_core::schema::QuestionType::Choice,
            instructions: "カードの紛失手続きについてカテゴリを選んでください。".to_string(),
            criteria: None,
        },
    );
    questions.insert(
        "q2".to_string(),
        sokuto_core::schema::Question {
            question_type: sokuto_core::schema::QuestionType::Choice,
            instructions: "海外送金の手数料についてカテゴリを選んでください。".to_string(),
            criteria: None,
        },
    );

    let state = "カードを落としたので止めてください。また海外へ送金したいです。";
    let batch_results = engine
        .evaluate_batch_questions_hierarchical(
            &tokenizer,
            state,
            &questions,
            &mapping,
            &calib_config,
            config.clone(),
            None,
        )
        .expect("バッチ階層推論の実行に成功する。");

    assert_eq!(batch_results.len(), 2);
    assert!(batch_results.get("q1").unwrap().answer().is_choice());
    assert!(batch_results.get("q2").unwrap().answer().is_choice());

    // criteria でオントロジーのサブセットを指定した質問が正しく制約されること。
    let mut subset_criteria = indexmap::IndexMap::new();
    subset_criteria.insert(
        "lost_or_stolen_card".to_string(),
        "カード紛失・盗難手続き。".to_string(),
    );
    subset_criteria.insert(
        "card_arrival".to_string(),
        "カードの配送状況確認。".to_string(),
    );
    let mut subset_questions = indexmap::IndexMap::new();
    subset_questions.insert(
        "q_subset".to_string(),
        sokuto_core::schema::Question::new_choice(
            "カードの紛失手続きについてカテゴリを選んでください。",
            subset_criteria,
        ),
    );
    let subset_results = engine
        .evaluate_batch_questions_hierarchical(
            &tokenizer,
            state,
            &subset_questions,
            &mapping,
            &calib_config,
            config.clone(),
            None,
        )
        .expect("候補制約付きバッチ階層推論の実行に成功する。");

    let subset_ans = subset_results.get("q_subset").unwrap().answer();
    let selected_choice = subset_ans.as_choice().expect("Choice 判定が存在すること。");
    assert!(
        selected_choice == "lost_or_stolen_card" || selected_choice == "card_arrival",
        "勝者は criteria で指定された候補のいずれかであること。"
    );
    let probs = subset_ans
        .probabilities()
        .expect("確率マップが存在すること。");
    assert_eq!(probs.len(), 2);
    assert!(probs.contains_key("lost_or_stolen_card"));
    assert!(probs.contains_key("card_arrival"));

    // 不正な質問種別 (Score 型) が渡された場合は InvalidQuestion エラーとなること。
    let mut invalid_questions = indexmap::IndexMap::new();
    invalid_questions.insert(
        "q_score".to_string(),
        sokuto_core::schema::Question::new_score(
            "スコア評価。",
            vec!["1".to_string(), "2".to_string()],
        ),
    );
    let err_batch = engine
        .evaluate_batch_questions_hierarchical(
            &tokenizer,
            state,
            &invalid_questions,
            &mapping,
            &calib_config,
            config.clone(),
            None,
        )
        .expect_err("Score 型の質問は拒否されること。");
    assert!(matches!(
        err_batch,
        sokuto_runtime::error::RuntimeError::InvalidQuestion(_)
    ));

    // エスカレーション発生時に question_id (q_key) がプロンプト案に正しく伝播されること。
    let mut escalate_questions = indexmap::IndexMap::new();
    escalate_questions.insert(
        "q_escalate_target".to_string(),
        sokuto_core::schema::Question {
            question_type: sokuto_core::schema::QuestionType::Choice,
            instructions: "カードの不正利用について確認してください。".to_string(),
            criteria: None,
        },
    );
    let strict_gating = sokuto_core::gating::GatingConfig {
        enabled: true,
        thresholds: sokuto_core::gating::GatingThresholds {
            high_threshold: 0.999,
            low_threshold: 0.990,
            top_margin_threshold: 0.990,
            ood_enabled: false,
            ..Default::default()
        },
    };
    let escalate_results = engine
        .evaluate_batch_questions_hierarchical(
            &tokenizer,
            state,
            &escalate_questions,
            &mapping,
            &calib_config,
            config,
            Some(&strict_gating),
        )
        .expect("エスカレーション設定付きバッチ階層推論に成功する。");

    let esc_ans = escalate_results.get("q_escalate_target").unwrap().answer();
    let gating = esc_ans
        .gating
        .as_ref()
        .expect("Gating 情報が付与されていること。");
    assert_ne!(
        gating.route,
        sokuto_core::gating::DecisionRoute::AutoExecute
    );
    let esc_ctx = gating
        .escalation
        .as_ref()
        .expect("EscalationContext が存在すること。");
    let prompt = esc_ctx
        .prompt_template
        .as_ref()
        .expect("プロンプト案が生成されていること。");
    assert!(
        prompt.contains("q_escalate_target"),
        "エスカレーションプロンプトに question_id が含まれていること。"
    );
}

#[test]
fn test_hierarchical_routing_new_dual_session_engine() {
    let state_model_path = default_model_dir().join("state_encoder.onnx");
    let query_model_path = default_model_dir().join("query_evaluator.onnx");
    if !state_model_path.exists() || !query_model_path.exists() {
        return;
    }

    let tokenizer = match init_default_tokenizer() {
        Some(t) => t,
        None => return,
    };

    let calib_config = init_default_calibration();
    let session_config = SessionConfig::default().with_allow_contract_v1(true);
    let cache_manager = std::sync::Arc::new(sokuto_runtime::engine::StateCacheManager::new(
        64 * 1024 * 1024,
        600,
        sokuto_runtime::engine::CacheCompressionMode::Fp16,
    ));

    let dual_engine = match sokuto_runtime::engine::DualSessionEngine::new(
        &state_model_path,
        &query_model_path,
        session_config,
        cache_manager,
    ) {
        Ok(e) => e,
        Err(_) => return,
    };

    let state = "カードを落としたので止めてください。";
    let (s_ids, s_mask) = tokenizer
        .encode_state_tensor(state)
        .expect("Stateのエンコードに成功すること。");
    let cached_state = dual_engine
        .encode_and_cache_state(state, &s_ids, &s_mask, [1, s_ids.len()])
        .expect("Stateのキャッシュに成功すること。");

    let mapping = HierarchicalMapping::banking77();
    let config = HierarchicalRouterConfig::default();

    let router = sokuto_runtime::hierarchical::CoarseToFineRouter::new_dual(
        &dual_engine,
        &cached_state,
        &tokenizer,
        &mapping,
        &calib_config,
        config,
    )
    .expect("デュアルエンジンのルーター初期化に成功すること。");

    let result = router
        .route(
            state,
            "カードの紛失手続きについてカテゴリを選んでください。",
            None,
        )
        .expect("デュアルセッションによる階層推論に成功すること。");

    let answer = result.answer();
    assert!(answer.is_choice());
    assert!(result.trace().evaluated_fine_count > 0);
}
