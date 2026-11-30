//! # 3大決定プリミティブ数理統合テスト
//!
//! Choice(離散選択)、Score(順序尺度評価)、Noul(真偽確率)の数理計算、
//! キャリブレーション温度適用、境界値・極限値処理、および Jev レスポンス生成の総合検証を行う。

use indexmap::IndexMap;
use serde_json::json;
use sokuto_core::{
    Answer, CalibrationConfig, CoreError, Criteria, Question, SystemOneResponse, Usage,
    evaluate_choice, evaluate_noul, evaluate_question, evaluate_score,
};

/// Choice プリミティブの総合評価テスト。
#[test]
fn test_choice_comprehensive() {
    let mut criteria_map = IndexMap::new();
    criteria_map.insert("support".to_string(), "サポート問い合わせ".to_string());
    criteria_map.insert("billing".to_string(), "請求・支払い関連".to_string());
    criteria_map.insert("sales".to_string(), "営業・導入相談".to_string());
    criteria_map.insert("other".to_string(), "その他".to_string());
    let criteria = Criteria::Map(criteria_map);

    // 1. billing に明確に強いロジット
    let logits = vec![1.0, 6.0, 0.5, -2.0];
    let ans = evaluate_choice(&logits, &criteria, 1.0).unwrap();

    assert_eq!(ans.as_choice(), Some("billing"));
    assert!(ans.as_score().is_none());
    assert!(ans.as_noul().is_none());

    let probs = ans.probabilities().unwrap();
    assert_eq!(probs.len(), 4);
    assert!(probs["billing"] > 0.90);
    assert!(probs["billing"] + probs["support"] + probs["sales"] + probs["other"] > 0.9999);

    let conf = ans.confidence().unwrap();
    assert!(conf > 0.70 && conf <= 1.0);

    // 2. 完全一様分布(全ロジット同値): 確信度は 0.0、かつタイブレークで先頭候補が選ばれる
    let uniform_logits = vec![2.0, 2.0, 2.0, 2.0];
    let ans_uniform = evaluate_choice(&uniform_logits, &criteria, 1.0).unwrap();
    assert_eq!(ans_uniform.as_choice(), Some("support"));
    assert!(ans_uniform.confidence().unwrap() < 1e-6);

    // 3. 単一候補 (K=1) のエッジケース: 確信度 1.0、確率 1.0
    let mut single_map = IndexMap::new();
    single_map.insert("only".to_string(), "唯一の選択肢".to_string());
    let criteria_single = Criteria::Map(single_map);
    let ans_single = evaluate_choice(&[5.0], &criteria_single, 1.0).unwrap();
    assert_eq!(ans_single.as_choice(), Some("only"));
    assert_eq!(ans_single.confidence(), Some(1.0));
    assert_eq!(ans_single.probabilities().unwrap()["only"], 1.0);

    // K=1 特異点における非有限値 (NaN, Inf, -Inf) のエラー検出。
    assert!(matches!(
        evaluate_choice(&[f64::NAN], &criteria_single, 1.0),
        Err(CoreError::MathError { .. })
    ));
    assert!(matches!(
        evaluate_choice(&[f64::INFINITY], &criteria_single, 1.0),
        Err(CoreError::MathError { .. })
    ));
    assert!(matches!(
        evaluate_choice(&[f64::NEG_INFINITY], &criteria_single, 1.0),
        Err(CoreError::MathError { .. })
    ));
}

/// Score プリミティブの総合評価テスト。
#[test]
fn test_score_comprehensive() {
    let levels = vec![
        "非常に不満".to_string(), // k=0
        "不満".to_string(),       // k=1
        "普通".to_string(),       // k=2
        "満足".to_string(),       // k=3
        "大変満足".to_string(),   // k=4
    ];
    let criteria = Criteria::List(levels);

    // 1. レベル 3 (満足) にピークがある場合
    let logits = vec![-1.0, 0.0, 2.0, 5.0, 1.0];
    let ans = evaluate_score(&logits, &criteria, 1.0).unwrap();

    let score = ans.as_score().unwrap();
    // 期待値は 2.5 〜 3.5 の間に収まる
    assert!(score > 2.5 && score < 3.5);

    let probs = ans.probabilities().unwrap();
    assert_eq!(probs.len(), 5);
    assert_eq!(ans.legend().unwrap()["3"], "満足");
    assert!(probs["3"] > 0.70);

    let conf = ans.confidence().unwrap();
    assert!(conf > 0.50 && conf <= 1.0);

    // 2. 二峰性両極端分裂 [0.5, 0.0, 0.0, 0.0, 0.5] (k=0 と k=4)
    // 最大可能分散 V_max = (5-1)^2 / 4 = 4.0
    // Var = (0 - 2.0)^2 * 0.5 + (4 - 2.0)^2 * 0.5 = 4.0
    // 確信度 C_var = 1.0 - 4.0 / 4.0 = 0.0
    let bimodal_logits = vec![10.0, -100.0, -100.0, -100.0, 10.0];
    let ans_bimodal = evaluate_score(&bimodal_logits, &criteria, 1.0).unwrap();
    assert!((ans_bimodal.as_score().unwrap() - 2.0).abs() < 1e-3);
    assert!(ans_bimodal.confidence().unwrap() < 1e-3);

    // 3. 単一レベル集中 (ワンホット): 確信度 1.0
    let one_hot_logits = vec![-100.0, -100.0, 20.0, -100.0, -100.0];
    let ans_one_hot = evaluate_score(&one_hot_logits, &criteria, 1.0).unwrap();
    assert!((ans_one_hot.as_score().unwrap() - 2.0).abs() < 1e-3);
    assert!((ans_one_hot.confidence().unwrap() - 1.0).abs() < 1e-3);
}

/// 段階の確率が指定した比になるロジット `T * ln(w) + offset` を作る。
fn logits_for_weights(weights: &[f64], temperature: f64, offset: f64) -> Vec<f64> {
    weights
        .iter()
        .map(|w| temperature * w.ln() + offset)
        .collect()
}

/// Score の回答の確率が段階の順に `weights / Σ weights` となり、スコアがその期待値となることを確かめる。
fn assert_score_distribution(name: &str, answer: &Answer, weights: &[f64], expected_score: f64) {
    let total: f64 = weights.iter().sum();
    let probs = answer.probabilities().expect("確率の取得に失敗。");
    assert_eq!(probs.len(), weights.len(), "{name}: 段階数の確認に失敗。");
    for (level, weight) in weights.iter().enumerate() {
        let actual = probs[level.to_string().as_str()];
        let expected = weight / total;
        assert!(
            (actual - expected).abs() < 1e-12,
            "{name}: 段階 {level} の確率の確認に失敗: {actual} と {expected}。"
        );
    }
    let score = answer.as_score().expect("スコアの取得に失敗。");
    assert!(
        (score - expected_score).abs() < 1e-12,
        "{name}: スコアの確認に失敗: {score} と {expected_score}。"
    );
}

/// Score の確率は、段階ごとのロジットを温度で割った softmax である。
///
/// ロジットを `T * ln(w) + offset` とすると、softmax の確率は `w / Σw` になる。
/// 期待値のスコアは手計算の値を使う。
#[test]
fn test_score_probabilities_are_softmax_of_logits() {
    // 各要素は (名前, 温度, ロジットに足す定数, 確率の比, 期待するスコア) とする。
    let cases: [(&str, f64, f64, &[f64], f64); 5] = [
        ("2 段階", 1.0, 0.0, &[1.0, 3.0], 0.75),
        ("温度 2 と正の定数", 2.0, 5.0, &[1.0, 2.0, 3.0, 4.0], 2.0),
        (
            "単調でない並び、温度 0.5 と負の定数",
            0.5,
            -7.0,
            &[4.0, 1.0, 3.0, 2.0],
            1.3,
        ),
        ("両端に分かれる分布", 1.5, 0.0, &[9.0, 1.0, 1.0, 9.0], 1.5),
        (
            "10 段階",
            3.0,
            1.0,
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            6.0,
        ),
    ];

    for (name, temperature, offset, weights, expected_score) in cases {
        let criteria = Criteria::List((0..weights.len()).map(|i| format!("段階{i}")).collect());
        let logits = logits_for_weights(weights, temperature, offset);

        let answer = evaluate_score(&logits, &criteria, temperature)
            .unwrap_or_else(|e| panic!("{name}: 評価に失敗: {e}"));

        assert_score_distribution(name, &answer, weights, expected_score);
    }
}

/// 較正設定を使う評価は、段階数に対応する Score の温度で softmax を計算する。
///
/// ほかの型の温度と既定の温度には、Score と違う値を指定する。
#[test]
fn test_evaluate_question_score_uses_score_temperature_of_level_count() {
    let config = CalibrationConfig::from_json_str(
        r#"{
            "version": "1.0",
            "default_temperature": 32.0,
            "temperature_map": {
                "choice": {"2+": 8.0},
                "score": {"2-5": 2.0, "6-10": 4.0},
                "noul": 16.0,
                "noul_bias": 3.0
            }
        }"#,
    )
    .expect("較正設定の読み込みに失敗。");

    // 各要素は (名前, 適用される温度, 確率の比, 期待するスコア) とする。
    let cases: [(&str, f64, &[f64], f64); 4] = [
        ("区間 2-5 の下端", 2.0, &[3.0, 1.0], 0.25),
        ("区間 2-5 の上端", 2.0, &[1.0, 2.0, 4.0, 2.0, 1.0], 2.0),
        (
            "区間 6-10 の下端",
            4.0,
            &[1.0, 1.0, 2.0, 2.0, 1.0, 1.0],
            2.5,
        ),
        (
            "区間 6-10 の上端",
            4.0,
            &[10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
            3.0,
        ),
    ];

    for (name, temperature, weights, expected_score) in cases {
        let levels = (0..weights.len()).map(|i| format!("段階{i}")).collect();
        let question = Question::new_score("評価せよ。", levels);
        let logits = logits_for_weights(weights, temperature, -1.0);

        let answer = evaluate_question(&question, &logits, &config)
            .unwrap_or_else(|e| panic!("{name}: 評価に失敗: {e}"));

        assert_score_distribution(name, &answer, weights, expected_score);
    }
}

/// Noul の回答の確率が、指定した値と一致することを確かめる。
fn assert_noul_probability(name: &str, answer: &Answer, expected: f64) {
    let actual = answer.as_noul().expect("確率の取得に失敗。");
    assert!(
        (actual - expected).abs() < 1e-12,
        "{name}: 確率の確認に失敗: {actual} と {expected}。"
    );
}

/// Noul の確率は、真と偽のロジットを温度で割った 2 候補の softmax の、真の側である。
///
/// ロジットを `T * ln(w) + offset` とすると、確率は `w_真 / (w_真 + w_偽)` になる。
/// これは `σ((z_真 − z_偽) / T)` に等しい。期待値は手計算の値を使う。
/// 定数が大きい場合は、`exp(z / T)` を直接求めるとあふれるか 0 になる。
#[test]
fn test_noul_probability_is_two_candidate_softmax() {
    // 各要素は (名前, 温度, ロジットに足す定数, [真の比, 偽の比], 期待する確率) とする。
    let cases: [(&str, f64, f64, [f64; 2], f64); 7] = [
        ("等しい比", 2.0, 3.0, [1.0, 1.0], 0.5),
        ("温度 1", 1.0, 0.0, [3.0, 1.0], 0.75),
        ("偽が大きい、温度 2 と正の定数", 2.0, 5.0, [1.0, 4.0], 0.2),
        ("温度 0.5 と負の定数", 0.5, -7.0, [7.0, 3.0], 0.7),
        ("大きい正の定数", 4.0, 4000.0, [1.0, 9.0], 0.1),
        ("大きい負の定数", 4.0, -4000.0, [9.0, 1.0], 0.9),
        ("偏った比", 3.0, 0.0, [1.0, 999_999.0], 0.000_001),
    ];

    for (name, temperature, offset, weights, expected) in cases {
        let logits = logits_for_weights(&weights, temperature, offset);

        let answer = evaluate_noul(&logits, temperature)
            .unwrap_or_else(|e| panic!("{name}: 評価に失敗: {e}"));

        assert_noul_probability(name, &answer, expected);
    }
}

/// 指定した Noul のバイアス補正の項目を持つ較正設定を作る。
///
/// Noul の温度は 4 とする。ほかの型の温度と既定の温度には、違う値を指定する。
fn noul_calibration(noul_bias_entry: &str) -> CalibrationConfig {
    CalibrationConfig::from_json_str(&format!(
        r#"{{
            "version": "1.0",
            "default_temperature": 32.0,
            "temperature_map": {{
                "choice": {{"2+": 8.0}},
                "score": {{"2-5": 2.0, "6-10": 16.0}},
                "noul": 4.0{noul_bias_entry}
            }}
        }}"#
    ))
    .expect("較正設定の読み込みに失敗。")
}

/// バイアス補正が無い較正設定を使う評価は、Noul の温度で 2 候補の softmax を計算する。
#[test]
fn test_evaluate_question_noul_uses_noul_temperature() {
    let question = Question::new_noul("返金を求めている。");
    let configs = [
        ("バイアス補正の省略", noul_calibration("")),
        ("バイアス補正 0", noul_calibration(r#", "noul_bias": 0.0"#)),
    ];
    // 各要素は (名前, [真の比, 偽の比], 期待する確率) とする。
    let cases: [(&str, [f64; 2], f64); 2] = [
        ("真が大きい", [3.0, 1.0], 0.75),
        ("偽が大きい", [1.0, 4.0], 0.2),
    ];

    for (config_name, config) in &configs {
        for (case_name, weights, expected) in cases {
            let name = format!("{config_name}、{case_name}");
            let logits = logits_for_weights(&weights, 4.0, -1.0);

            let answer = evaluate_question(&question, &logits, config)
                .unwrap_or_else(|e| panic!("{name}: 評価に失敗: {e}"));

            assert_noul_probability(&name, &answer, expected);
        }
    }
}

/// バイアス補正は、温度で割る前のロジットの差から引く (`σ((z_真 − z_偽 − b) / T)`)。
///
/// 真のロジットに `b` を足して与えると、確率は補正が無い場合の 2 候補の softmax になる。
#[test]
fn test_evaluate_question_noul_subtracts_bias_before_temperature() {
    let question = Question::new_noul("返金を求めている。");
    // 各要素は (名前, 較正設定の項目, バイアス補正値) とする。
    let cases = [
        ("正のバイアス", r#", "noul_bias": 3.0"#, 3.0),
        ("負のバイアス", r#", "noul_bias": -2.0"#, -2.0),
    ];

    for (name, entry, bias) in cases {
        let mut logits = logits_for_weights(&[3.0, 1.0], 4.0, -1.0);
        logits[0] += bias;

        let answer = evaluate_question(&question, &logits, &noul_calibration(entry))
            .unwrap_or_else(|e| panic!("{name}: 評価に失敗: {e}"));

        assert_noul_probability(name, &answer, 0.75);
    }
}

/// Noul プリミティブの総合評価テスト。
#[test]
fn test_noul_comprehensive() {
    // 1. 明確に真である場合
    let ans_true = evaluate_noul(&[5.0, 0.0], 1.0).unwrap();
    assert!(ans_true.as_noul().unwrap() > 0.99);
    assert!(ans_true.as_choice().is_none());
    assert!(ans_true.as_score().is_none());
    assert!(ans_true.probabilities().is_none());
    assert!(ans_true.confidence().is_none());

    // 2. 明確に偽である場合
    let ans_false = evaluate_noul(&[-2.0, 3.0], 1.0).unwrap();
    assert!(ans_false.as_noul().unwrap() < 0.01);

    // 3. 五分五分(真偽ロジット同値)
    let ans_neutral = evaluate_noul(&[1.5, 1.5], 1.0).unwrap();
    assert!((ans_neutral.as_noul().unwrap() - 0.5).abs() < 1e-6);

    // 4. 極端なロジット差でもオーバーフロー・アンダーフローせず動作
    let ans_extreme = evaluate_noul(&[5000.0, -5000.0], 1.0).unwrap();
    assert!((ans_extreme.as_noul().unwrap() - 1.0).abs() < 1e-6);
}

/// CalibrationConfig を介した温度自動適用と複数質問の一括レスポンス生成テスト。
#[test]
fn test_evaluate_question_and_systemone_response() {
    let calibration_json = r#"{
        "version": "1.0",
        "default_temperature": 1.0,
        "temperature_map": {
            "choice": {
                "2": 1.05,
                "3-5": 1.15,
                "6+": 1.25
            },
            "score": {
                "2-5": 1.08,
                "6-10": 1.18
            },
            "noul": 0.95
        }
    }"#;
    let config = CalibrationConfig::from_json_str(calibration_json).unwrap();

    // 質問 1: Choice (3候補 -> choice バケット "3-5" の温度 1.15 が適用される)
    let mut category_map = IndexMap::new();
    category_map.insert("bug".to_string(), "バグ報告".to_string());
    category_map.insert("feature".to_string(), "機能要望".to_string());
    category_map.insert("question".to_string(), "質問".to_string());
    let q_choice = Question::new_choice("問い合わせを分類せよ。", category_map);
    let logits_choice = vec![3.0, 1.0, 0.0];
    let ans_choice = evaluate_question(&q_choice, &logits_choice, &config).unwrap();
    assert_eq!(ans_choice.as_choice(), Some("bug"));

    // 質問 2: Score (3段階 -> score バケット "2-5" の温度 1.08 が適用される)
    let q_score = Question::new_score(
        "緊急度を判定せよ。",
        vec!["低".to_string(), "中".to_string(), "高".to_string()],
    );
    let logits_score = vec![0.0, 2.0, 4.0];
    let ans_score = evaluate_question(&q_score, &logits_score, &config).unwrap();
    assert!(ans_score.as_score().unwrap() > 1.5);

    // 質問 3: Noul (温度 0.95 が適用される)
    let q_noul = Question::new_noul("有料プランのユーザーか。");
    let logits_noul = vec![2.0, 0.0];
    let ans_noul = evaluate_question(&q_noul, &logits_noul, &config).unwrap();
    assert!(ans_noul.as_noul().unwrap() > 0.85);

    // レスポンス全体の構築
    let mut answers = IndexMap::new();
    answers.insert("category".to_string(), ans_choice);
    answers.insert("urgency".to_string(), ans_score);
    answers.insert("is_paid".to_string(), ans_noul);

    let usage = Usage::new(128);
    let response = SystemOneResponse::new("sokuto-test", answers, usage);

    // JSON シリアライズとスキーマ整合性検証
    let res_json = serde_json::to_value(&response).unwrap();
    assert_eq!(res_json["model"], json!("sokuto-test"));
    assert_eq!(
        res_json["usage"],
        json!({"input_tokens": 128, "output_tokens": 0})
    );
    assert_eq!(res_json["answers"]["category"]["type"], json!("choice"));
    assert_eq!(res_json["answers"]["category"]["choice"], json!("bug"));
    assert_eq!(res_json["answers"]["urgency"]["type"], json!("score"));
    assert!(res_json["answers"]["urgency"]["score"].as_f64().unwrap() > 1.5);
    // Score の確率分布は段階の添字をキーとし、ラベルは legend に出力される。
    assert_eq!(
        res_json["answers"]["urgency"]["legend"],
        json!({"0": "低", "1": "中", "2": "高"})
    );
    let urgency_probs = res_json["answers"]["urgency"]["probabilities"]
        .as_object()
        .unwrap();
    assert_eq!(
        urgency_probs.keys().map(String::as_str).collect::<Vec<_>>(),
        ["0", "1", "2"]
    );
    assert_eq!(res_json["answers"]["is_paid"]["type"], json!("noul"));
    assert!(res_json["answers"]["is_paid"]["noul"].as_f64().unwrap() > 0.85);
}

/// 作業用バッファを活用した Zero-Allocation API の動作検証。
#[test]
fn test_zero_allocation_buffers() {
    use sokuto_core::{evaluate_choice_with_buf, evaluate_score_with_buf};

    // 1. Choice with buf
    let mut criteria_map = IndexMap::new();
    criteria_map.insert("a".to_string(), "A".to_string());
    criteria_map.insert("b".to_string(), "B".to_string());
    let mut buf = [0.0; 2];
    let ans_choice = evaluate_choice_with_buf(
        &[2.0, 1.0],
        &Criteria::Map(criteria_map),
        1.0,
        &mut buf,
        None,
    )
    .unwrap();
    assert_eq!(ans_choice.as_choice(), Some("a"));

    // 2. Score with buf
    let criteria_list = Criteria::List(vec!["0".to_string(), "1".to_string(), "2".to_string()]);
    let mut buf_score = [0.0; 3];
    let ans_score =
        evaluate_score_with_buf(&[0.0, 1.0, 3.0], &criteria_list, 1.0, &mut buf_score, None)
            .unwrap();
    assert!(ans_score.as_score().unwrap() > 1.0);
}

/// ゲーティング処理に向けた effective_confidence の動作検証。
#[test]
fn test_effective_confidence_for_gating() {
    // Choice: 保持している confidence がそのまま返却される
    let mut probs = IndexMap::new();
    probs.insert("opt".to_string(), 1.0);
    let ans_choice = sokuto_core::Answer::choice("opt", probs, 0.92);
    assert_eq!(ans_choice.effective_confidence(), 0.92);

    // Noul: confidence は None だが、effective_confidence() では |2P - 1| が透過的に得られる
    let ans_noul_high = sokuto_core::Answer::noul(0.95);
    assert!(ans_noul_high.confidence().is_none());
    assert!((ans_noul_high.effective_confidence() - 0.90).abs() < 1e-6);

    let ans_noul_mid = sokuto_core::Answer::noul(0.50);
    assert!((ans_noul_mid.effective_confidence() - 0.0).abs() < 1e-6);
}
