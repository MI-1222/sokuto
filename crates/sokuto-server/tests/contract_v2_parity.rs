//! # 契約 v2 のモデルの E2E パリティ結合テスト
//!
//! 小さなモデルのフィクスチャ (Python の ONNX Runtime で計算した期待値) と、
//! `POST /v1/systemone` の応答を、生ロジット、確率、Noul の確率、Score の期待値で照合する。
//! 絶対誤差の上限は、生ロジットが FP32 で 1e-4、動的 INT8 で 1e-3、そのほかが 1e-5 である。
//! 合格のときも、値の種類ごとの最大差を `契約 v2 の最大差` で始まる 1 行に出力する。
//! 標準出力は、`--nocapture` を付けると表示される。
//! arm64 では、期待値との生ロジットの差は 0 で、確率などの差は 1e-15 以下である。
//! x86 では、Python と Rust の ONNX Runtime の計算がずれる。
//! コンテナ (エミュレーション) では、大きさ約 20 のロジットで、INT8 が最大 3.6e-5、FP32 が最大 1.7e-5 だった。
//! GitHub Actions の実機では、INT8 の生ロジットが、CPU の型番と学習の結果で 1.0e-5〜5.2e-4 の範囲に変わった。
//! そのときの確率などの差は、1e-6 未満だった。
//! 原因は確かめていない。ONNX Runtime の版の違いを疑ったが、版をそろえても INT8 は 2.5e-5 残った。
//! モデルは互換フラグ無しで読み込み、契約 v2 と判定されることも確かめる。
//! ルーティング判定と確信度は照合しない。
//!
//! フィクスチャは FP32 と量子化後のモデルの 2 組で、次の環境変数のディレクトリから読む。
//! 環境変数は `SOKUTO_CONTRACT_FIXTURE_DIR` である。
//! INT8 の計算は CPU の命令セットで変わるため、テストを実行する機械で作る。
//! 事前の生成が必要なため `#[ignore]` とし、通常の `cargo test` からは外している。
//! 指定して実行した場合は、フィクスチャが無ければ失敗する。
//!
//! ```text
//! # train/ で実行する (x86 の CPU では behavior_gate に --report-only-int8-padding を足す)
//! uv run python -m export.behavior_gate --output-dir <ゲートの出力先> --server-bin ../target/release/sokuto
//! uv run python -m export.contract_fixtures --gate-dir <ゲートの出力先> --output-dir <フィクスチャ>
//! # リポジトリの直下で実行する (フィクスチャは絶対パスで指定する)
//! SOKUTO_CONTRACT_FIXTURE_DIR=<フィクスチャ> cargo test -p sokuto-server --test contract_v2_parity -- --ignored --nocapture
//! ```

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use sokuto_core::contract::calibration::CalibrationConfig;
use sokuto_core::contract::model_spec::ContractVersion;
use sokuto_core::schema::{Answer, SystemOneResponse};
use sokuto_runtime::engine::{CoarseToFineConfig, InferenceEngine, SessionConfig};
use sokuto_runtime::tokenizer::JevTokenizer;
use sokuto_server::state::{AppState, DEFAULT_CHUNK_SIZE};
use sokuto_server::{GuardrailConfig, create_router};
use tower::ServiceExt;

/// フィクスチャのディレクトリを指定する環境変数。
const FIXTURE_DIR_ENV: &str = "SOKUTO_CONTRACT_FIXTURE_DIR";

/// 確率、Noul の確率、Score の期待値の絶対誤差の上限 (この値以下を合格とする)。
const PARITY_ATOL: f64 = 1.0e-5;

/// FP32 のモデルの生ロジットの絶対誤差の上限 (この値以下を合格とする)。arm64 と x86 の実測に余裕を持たせた値である。
const LOGIT_ATOL: f64 = 1.0e-4;

/// 動的 INT8 のモデルの生ロジットの絶対誤差の上限 (この値以下を合格とする)。
///
/// 期待値 (Python) とサーバー (`ort`) は、ONNX Runtime の版が違う。
/// 動的 INT8 では、活性化の量子化の丸めが分かれて、生ロジットがまとまって動くとみられる (推測で、確かめていない)。
/// 実機の x86 (AMX と VNNI を持つ CPU) で 5.2e-4 のずれを測ったため、FP32 より広くする。
/// 確率などの値は、FP32 と同じ `PARITY_ATOL` で照合する。
const INT8_LOGIT_ATOL: f64 = 1.0e-3;

/// 照合するモデルの精度。生ロジットの上限を決める。
#[derive(Clone, Copy, Debug)]
enum ModelPrecision {
    /// FP32 のモデル。
    Fp32,
    /// 動的 INT8 に量子化したモデル。
    Int8,
}

impl ModelPrecision {
    /// フィクスチャのディレクトリ名と、出力に使う名前。
    fn name(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Int8 => "int8",
        }
    }

    /// 生ロジットの絶対誤差の上限。
    fn logit_tolerance(self) -> f64 {
        match self {
            Self::Fp32 => LOGIT_ATOL,
            Self::Int8 => INT8_LOGIT_ATOL,
        }
    }
}

/// 差を記録する値の種類。
#[derive(Clone, Copy)]
enum DiffKind {
    /// 生ロジット。
    Logit,
    /// Choice と Score の確率。
    Probability,
    /// Noul の確率。
    Noul,
    /// Score の期待値。
    Score,
}

impl DiffKind {
    /// 出力に使う名前。
    fn label(self) -> &'static str {
        match self {
            Self::Logit => "生ロジット",
            Self::Probability => "確率",
            Self::Noul => "Noul",
            Self::Score => "Score",
        }
    }
}

/// 1 種類の値について、比べた件数と最大の絶対差。
#[derive(Clone, Copy, Debug, Default)]
struct DiffStat {
    /// 比べた件数。応答に値が無く、比べられなかったものは含めない。
    count: usize,
    /// 最大の絶対差。非有限値がある場合は無限大。
    max: f64,
}

impl DiffStat {
    /// 1 件の絶対差を記録する。
    fn record(&mut self, diff: f64) {
        let diff = if diff.is_finite() {
            diff
        } else {
            f64::INFINITY
        };
        self.count += 1;
        self.max = self.max.max(diff);
    }
}

/// 期待値との照合の結果。不一致の一覧と、値の種類ごとの最大差を持つ。
struct Comparison {
    /// 照合するモデルの精度。
    precision: ModelPrecision,
    /// 上限を超えた値と、構造の不一致の説明。
    mismatches: Vec<String>,
    /// 生ロジットの差。
    logit: DiffStat,
    /// Choice と Score の確率の差。
    probability: DiffStat,
    /// Noul の確率の差。
    noul: DiffStat,
    /// Score の期待値の差。
    score: DiffStat,
}

impl Comparison {
    /// 指定した精度のモデルの照合を、差の記録が空の状態で始める。
    fn new(precision: ModelPrecision) -> Self {
        Self {
            precision,
            mismatches: Vec::new(),
            logit: DiffStat::default(),
            probability: DiffStat::default(),
            noul: DiffStat::default(),
            score: DiffStat::default(),
        }
    }

    /// 指定した種類の値の絶対誤差の上限。生ロジットだけが、モデルの精度で変わる。
    fn tolerance(&self, kind: DiffKind) -> f64 {
        match kind {
            DiffKind::Logit => self.precision.logit_tolerance(),
            DiffKind::Probability | DiffKind::Noul | DiffKind::Score => PARITY_ATOL,
        }
    }

    /// 指定した種類の差の記録を返す。
    fn stat_mut(&mut self, kind: DiffKind) -> &mut DiffStat {
        match kind {
            DiffKind::Logit => &mut self.logit,
            DiffKind::Probability => &mut self.probability,
            DiffKind::Noul => &mut self.noul,
            DiffKind::Score => &mut self.score,
        }
    }

    /// 値の種類ごとの最大差を、上限と比べた件数とともに 1 行で表す。
    ///
    /// 合格のときも CI のログに残し、上限に対する余裕を後から確かめられるようにする。
    fn summary(&self) -> String {
        let kinds = [
            (DiffKind::Logit, self.logit),
            (DiffKind::Probability, self.probability),
            (DiffKind::Noul, self.noul),
            (DiffKind::Score, self.score),
        ];
        let parts: Vec<String> = kinds
            .iter()
            .map(|(kind, stat)| {
                if stat.count == 0 {
                    format!("{} 比較なし", kind.label())
                } else {
                    format!(
                        "{} {:.3e} (上限 {:.1e}、{} 件)",
                        kind.label(),
                        stat.max,
                        self.tolerance(*kind),
                        stat.count
                    )
                }
            })
            .collect();
        format!(
            "契約 v2 の最大差 [{}]: {}。",
            self.precision.name(),
            parts.join("、")
        )
    }
}

#[tokio::test]
#[ignore = "小さなモデルのフィクスチャが必要。SOKUTO_CONTRACT_FIXTURE_DIR を指定して --ignored で実行する"]
async fn test_contract_v2_fp32_responses_match_fixtures() {
    assert_responses_match_fixtures(ModelPrecision::Fp32).await;
}

#[tokio::test]
#[ignore = "小さなモデルのフィクスチャが必要。SOKUTO_CONTRACT_FIXTURE_DIR を指定して --ignored で実行する"]
async fn test_contract_v2_int8_responses_match_fixtures() {
    assert_responses_match_fixtures(ModelPrecision::Int8).await;
}

/// 指定した名前のモデルを読み込み、全ケースの応答を期待値と照合する。
///
/// 不一致は全ケースの分を集めてから失敗させる。
async fn assert_responses_match_fixtures(precision: ModelPrecision) {
    let model_name = precision.name();
    let model_dir = fixture_root().join(model_name);
    let fixtures = read_json(&model_dir.join("fixtures.json"));
    let app = create_router(build_state(&model_dir), None);

    let cases = fixtures["cases"]
        .as_array()
        .expect("cases の配列が存在すること。");
    let mut comparison = Comparison::new(precision);
    let mut compared_types = BTreeSet::new();
    for case in cases {
        let case_id = case["id"].as_str().expect("ケースの ID が存在すること。");
        let response = query(&app, case_id, case).await;
        let expected_answers = case["expected"]["answers"]
            .as_object()
            .expect("期待する回答が存在すること。");
        if response.answers.len() != expected_answers.len() {
            comparison.mismatches.push(format!(
                "{case_id}: 回答の件数が {} で、期待は {} です。",
                response.answers.len(),
                expected_answers.len()
            ));
        }
        for (question_id, expected) in expected_answers {
            let location = format!("{case_id}/{question_id}");
            let question = &case["questions"][question_id];
            let Some(actual) = response.answers.get(question_id) else {
                comparison
                    .mismatches
                    .push(format!("{location}: 回答がありません。"));
                continue;
            };
            compare_answer(&location, question, expected, actual, &mut comparison);
            compared_types.insert(question["type"].to_string());
        }
    }

    // 失敗のときも、合格のときと同じ形で差を残す。標準出力は `--nocapture` を付けると表示される。
    println!("{}", comparison.summary());
    assert!(
        comparison.mismatches.is_empty(),
        "{model_name}: 期待値との不一致が {} 件あります。\n{}",
        comparison.mismatches.len(),
        comparison.mismatches.join("\n")
    );
    assert_eq!(
        compared_types.len(),
        3,
        "{model_name}: フィクスチャに 3 つの型の質問が揃っていません: {compared_types:?}"
    );
}

/// 環境変数からフィクスチャのディレクトリを取得する。未指定の場合は失敗させる。
fn fixture_root() -> PathBuf {
    let value = std::env::var_os(FIXTURE_DIR_ENV).unwrap_or_else(|| {
        panic!("環境変数 {FIXTURE_DIR_ENV} が未指定のため、フィクスチャの読み込みに失敗。")
    });
    PathBuf::from(value)
}

/// ファイルを文字列として読み込む。
fn read_text(path: &Path) -> String {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{} の読み込みに失敗: {e}", path.display()))
}

/// JSON ファイルを読み込む。
fn read_json(path: &Path) -> Value {
    serde_json::from_str(&read_text(path))
        .unwrap_or_else(|e| panic!("{} の解析に失敗: {e}", path.display()))
}

/// 互換フラグ無しでモデルを読み込み、`AppState` を構築する。
///
/// 期待値の生成はサーバーの前処理を再現しないため、基準時刻の付加と相対日時の注記を止める。
fn build_state(model_dir: &Path) -> Arc<AppState> {
    let engine = InferenceEngine::new(model_dir.join("model.onnx"), SessionConfig::cpu_only())
        .expect("互換フラグ無しでのモデルの読み込みに失敗。");
    assert_eq!(engine.contract_version(), ContractVersion::V2);
    let tokenizer = JevTokenizer::from_file(model_dir.join("tokenizer.json"))
        .expect("トークナイザーの読み込みに失敗。");
    let calibration =
        CalibrationConfig::from_json_str(&read_text(&model_dir.join("calibration.json")))
            .expect("較正設定の読み込みに失敗。");

    let mut guardrail_config = GuardrailConfig::default();
    guardrail_config.temporal.attach_reference_time = false;
    guardrail_config.temporal.enable_inline_normalization = false;
    let gating_config = calibration.gating_config();
    let state = AppState::with_guardrails(
        Arc::new(engine),
        Arc::new(tokenizer),
        Arc::new(calibration),
        CoarseToFineConfig::default(),
        DEFAULT_CHUNK_SIZE,
        guardrail_config,
    )
    .expect("テスト用のガードレール設定が検証を通ること。")
    .with_gating_config(gating_config);
    Arc::new(state)
}

/// 1 ケースを `POST /v1/systemone` に送り、応答を返す。
async fn query(app: &Router, case_id: &str, case: &Value) -> SystemOneResponse {
    let mut body = json!({
        "state": case["state"],
        "questions": case["questions"],
        "include_logits": true,
        "auto_hierarchical": false,
    });
    if !case["gating_config"].is_null() {
        body["gating"] = case["gating_config"].clone();
    }
    let request = Request::builder()
        .method("POST")
        .uri("/v1/systemone")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("リクエストの構築に失敗。");

    let response = app
        .clone()
        .oneshot(request)
        .await
        .expect("リクエストの処理に失敗。");
    let status = response.status();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("応答の受信に失敗。")
        .to_bytes();
    assert_eq!(
        status,
        StatusCode::OK,
        "{case_id}: 推論に失敗: {}",
        String::from_utf8_lossy(&bytes)
    );
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("{case_id}: 応答の解析に失敗: {e}"))
}

/// 差を種類ごとに記録し、上限を超える場合と比べられない場合に、説明を不一致の一覧に加える。
fn compare_value(
    location: &str,
    name: &str,
    actual: Option<f64>,
    expected: &Value,
    kind: DiffKind,
    comparison: &mut Comparison,
) {
    let expected = expected
        .as_f64()
        .unwrap_or_else(|| panic!("{location}: {name} の期待値が数値ではありません。"));
    let Some(actual) = actual else {
        comparison
            .mismatches
            .push(format!("{location}: {name} がありません。"));
        return;
    };
    let diff = (actual - expected).abs();
    comparison.stat_mut(kind).record(diff);
    if diff.is_nan() || diff > comparison.tolerance(kind) {
        comparison.mismatches.push(format!(
            "{location}: {name} が {actual} で、期待は {expected} です (差 {diff:.3e})。"
        ));
    }
}

/// 1 問の回答の型、生ロジット、型ごとの値を期待値と照合する。
fn compare_answer(
    location: &str,
    question: &Value,
    expected: &Value,
    actual: &Answer,
    comparison: &mut Comparison,
) {
    let question_type = question["type"]
        .as_str()
        .unwrap_or_else(|| panic!("{location}: 質問の型がありません。"));
    let actual_type = json!(actual.payload.question_type());
    if actual_type != question["type"] {
        comparison.mismatches.push(format!(
            "{location}: 回答の型が {actual_type} で、期待は \"{question_type}\" です。"
        ));
        return;
    }

    let expected_logits = expected["logits"]
        .as_array()
        .unwrap_or_else(|| panic!("{location}: 期待する生ロジットがありません。"));
    let logits = actual.logits.as_deref().unwrap_or_default();
    if logits.len() != expected_logits.len() {
        comparison.mismatches.push(format!(
            "{location}: 生ロジットが {} 件で、期待は {} 件です。",
            logits.len(),
            expected_logits.len()
        ));
    }
    for (index, value) in expected_logits.iter().enumerate() {
        let name = format!("生ロジット {index}");
        compare_value(
            location,
            &name,
            logits.get(index).copied(),
            value,
            DiffKind::Logit,
            comparison,
        );
    }

    if question_type == "noul" {
        compare_value(
            location,
            "noul",
            actual.as_noul(),
            &expected["noul"],
            DiffKind::Noul,
            comparison,
        );
        return;
    }

    // (応答のキー, 期待値のキー) の組。Score の応答は段階の添字を、期待値は段階の説明文をキーにする。
    let expected_probabilities = expected["probabilities"]
        .as_object()
        .unwrap_or_else(|| panic!("{location}: 期待する確率がありません。"));
    let keys: Vec<(String, String)> = if question_type == "score" {
        score_keys(location, question)
    } else {
        expected_probabilities
            .keys()
            .map(|key| (key.clone(), key.clone()))
            .collect()
    };
    let probabilities = actual.probabilities();
    let num_probabilities = probabilities.map_or(0, |map| map.len());
    if num_probabilities != keys.len() {
        comparison.mismatches.push(format!(
            "{location}: 確率が {num_probabilities} 件で、期待は {} 件です。",
            keys.len()
        ));
    }
    for (actual_key, expected_key) in &keys {
        compare_value(
            location,
            &format!("確率 {actual_key}"),
            probabilities.and_then(|map| map.get(actual_key).copied()),
            &expected_probabilities[expected_key],
            DiffKind::Probability,
            comparison,
        );
    }

    if question_type == "score" {
        compare_value(
            location,
            "score",
            actual.as_score(),
            &expected["score"],
            DiffKind::Score,
            comparison,
        );
    } else {
        // 確率が同じ候補はどちらが選ばれてもよいため、選んだ候補の期待確率が最大かを調べる。
        let max_probability = expected_probabilities
            .values()
            .filter_map(Value::as_f64)
            .fold(f64::NEG_INFINITY, f64::max);
        let chosen = actual.as_choice().unwrap_or_default();
        let chosen_probability = expected_probabilities.get(chosen).and_then(Value::as_f64);
        if chosen_probability.is_none_or(|value| value < max_probability - PARITY_ATOL) {
            comparison.mismatches.push(format!(
                "{location}: 選んだ候補 '{chosen}' の期待確率が最大ではありません。"
            ));
        }
    }
}

/// Score の応答と期待値の確率のキーを、段階の順に組にする。
///
/// 期待値は、段階の説明文が重複や空でなければ説明文を、それ以外は添字をキーにする。
fn score_keys(location: &str, question: &Value) -> Vec<(String, String)> {
    let labels: Vec<&str> = question["criteria"]
        .as_array()
        .unwrap_or_else(|| panic!("{location}: 段階の一覧がありません。"))
        .iter()
        .map(|label| {
            label
                .as_str()
                .unwrap_or_else(|| panic!("{location}: 段階の説明文が文字列ではありません。"))
        })
        .collect();
    let unique = labels.iter().collect::<BTreeSet<_>>().len() == labels.len()
        && labels.iter().all(|label| !label.is_empty());
    labels
        .iter()
        .enumerate()
        .map(|(index, label)| {
            let index = index.to_string();
            let expected_key = if unique {
                (*label).to_string()
            } else {
                index.clone()
            };
            (index, expected_key)
        })
        .collect()
}

/// 比較器の単体テスト。フィクスチャとモデルを使わず、通常の `cargo test` で実行する。
mod comparator {
    use super::*;
    use indexmap::IndexMap;

    /// 1 問の回答を FP32 のモデルの上限で照合し、比較の結果を返す。
    fn compare(question: &Value, expected: &Value, actual: &Answer) -> Comparison {
        compare_with(ModelPrecision::Fp32, question, expected, actual)
    }

    /// 1 問の回答を、指定した精度のモデルの上限で照合し、比較の結果を返す。
    fn compare_with(
        precision: ModelPrecision,
        question: &Value,
        expected: &Value,
        actual: &Answer,
    ) -> Comparison {
        let mut comparison = Comparison::new(precision);
        compare_answer("case/q", question, expected, actual, &mut comparison);
        comparison
    }

    /// 1 問の回答を期待値と照合し、不一致の一覧を返す。
    fn mismatches(question: &Value, expected: &Value, actual: &Answer) -> Vec<String> {
        compare(question, expected, actual).mismatches
    }

    /// Choice の 1 問を、指定した精度のモデルの上限で照合し、不一致の一覧を返す。
    fn mismatches_with(precision: ModelPrecision, actual: &Answer) -> Vec<String> {
        compare_with(precision, &choice_question(), &choice_expected(), actual).mismatches
    }

    fn choice_question() -> Value {
        json!({"type": "choice", "criteria": {"a": "A", "b": "B"}})
    }

    fn choice_expected() -> Value {
        json!({"logits": [1.0, -1.0], "probabilities": {"a": 0.8, "b": 0.2}})
    }

    fn choice_answer(selected: &str, p_a: f64, logits: Option<Vec<f64>>) -> Answer {
        let probabilities = IndexMap::from([("a".to_string(), p_a), ("b".to_string(), 1.0 - p_a)]);
        let answer = Answer::choice(selected, probabilities, 0.5);
        match logits {
            Some(values) => answer.with_logits(values),
            None => answer,
        }
    }

    fn score_question(labels: &[&str]) -> Value {
        json!({"type": "score", "criteria": labels})
    }

    fn score_answer(probabilities: &[f64], score: f64) -> Answer {
        let stages = probabilities
            .iter()
            .enumerate()
            .map(|(index, p)| (format!("label{index}"), *p));
        Answer::score(score, stages, 0.5).with_logits(vec![0.0; probabilities.len()])
    }

    #[test]
    fn test_matching_choice_answer_has_no_mismatch() {
        let actual = choice_answer("a", 0.8, Some(vec![1.0, -1.0]));
        assert_eq!(
            mismatches(&choice_question(), &choice_expected(), &actual),
            Vec::<String>::new()
        );
    }

    #[test]
    fn test_logit_tolerance_is_wider_than_value_tolerance() {
        // 生ロジットは 5e-5 のずれを許し、2e-4 のずれは許さない。
        let near = choice_answer("a", 0.8, Some(vec![1.0 + 5.0e-5, -1.0]));
        assert!(mismatches(&choice_question(), &choice_expected(), &near).is_empty());
        let far = choice_answer("a", 0.8, Some(vec![1.0 + 2.0e-4, -1.0]));
        assert_eq!(
            mismatches(&choice_question(), &choice_expected(), &far).len(),
            1
        );
        // 確率は 2e-5 のずれを許さない。
        let shifted = choice_answer("a", 0.8 + 2.0e-5, Some(vec![1.0, -1.0]));
        assert_eq!(
            mismatches(&choice_question(), &choice_expected(), &shifted).len(),
            2
        );
    }

    #[test]
    fn test_int8_logit_tolerance_is_wider_than_fp32() {
        // 実機の x86 で、動的 INT8 の生ロジットが約 5e-4 ずれた例を、INT8 だけが許す。
        let shifted = choice_answer("a", 0.8, Some(vec![1.0 + 5.0e-4, -1.0 + 5.0e-4]));
        assert!(
            mismatches_with(ModelPrecision::Int8, &shifted).is_empty(),
            "INT8 で 5e-4 のずれを不一致にした。"
        );
        assert_eq!(mismatches_with(ModelPrecision::Fp32, &shifted).len(), 2);
        // INT8 でも 2e-3 のずれは許さない。
        let far = choice_answer("a", 0.8, Some(vec![1.0 + 2.0e-3, -1.0]));
        assert_eq!(mismatches_with(ModelPrecision::Int8, &far).len(), 1);
    }

    #[test]
    fn test_int8_keeps_value_tolerance() {
        // INT8 でも、確率などの値の上限は FP32 と同じ 1e-5 のままとする。
        let shifted = choice_answer("a", 0.8 + 2.0e-5, Some(vec![1.0, -1.0]));
        assert_eq!(mismatches_with(ModelPrecision::Int8, &shifted).len(), 2);
    }

    #[test]
    fn test_int8_summary_shows_int8_logit_tolerance() {
        let actual = choice_answer("a", 0.8, Some(vec![1.0 + 3.0e-4, -1.0]));
        let summary = compare_with(
            ModelPrecision::Int8,
            &choice_question(),
            &choice_expected(),
            &actual,
        )
        .summary();
        assert!(
            summary.starts_with("契約 v2 の最大差 [int8]: "),
            "{summary}"
        );
        assert!(
            summary.contains("生ロジット 3.000e-4 (上限 1.0e-3、2 件)"),
            "{summary}"
        );
        assert!(summary.contains("(上限 1.0e-5、2 件)"), "{summary}");
    }

    #[test]
    fn test_missing_or_short_logits_are_mismatches() {
        let missing = choice_answer("a", 0.8, None);
        assert!(!mismatches(&choice_question(), &choice_expected(), &missing).is_empty());
        let short = choice_answer("a", 0.8, Some(vec![1.0]));
        assert!(!mismatches(&choice_question(), &choice_expected(), &short).is_empty());
    }

    #[test]
    fn test_extra_logits_and_probabilities_are_mismatches() {
        let extra_logit = choice_answer("a", 0.8, Some(vec![1.0, -1.0, 0.0]));
        assert_eq!(
            mismatches(&choice_question(), &choice_expected(), &extra_logit).len(),
            1
        );
        let probabilities = IndexMap::from([
            ("a".to_string(), 0.8),
            ("b".to_string(), 0.2),
            ("c".to_string(), 0.0),
        ]);
        let extra_probability =
            Answer::choice("a", probabilities, 0.5).with_logits(vec![1.0, -1.0]);
        assert_eq!(
            mismatches(&choice_question(), &choice_expected(), &extra_probability).len(),
            1
        );
    }

    #[test]
    fn test_nearly_tied_candidates_are_accepted_within_value_tolerance() {
        let expected =
            json!({"logits": [0.0, 0.0], "probabilities": {"a": 0.5, "b": 0.5 + 5.0e-6}});
        let picks_a = choice_answer("a", 0.5, Some(vec![0.0, 0.0]));
        // 期待確率の差が 5e-6 の候補は、どちらを選んでもよい。応答の確率 b は 0.5 で、期待との差も上限以内である。
        assert!(mismatches(&choice_question(), &expected, &picks_a).is_empty());
        let clear = json!({"logits": [0.0, 0.0], "probabilities": {"a": 0.5, "b": 0.5 + 5.0e-5}});
        let picks_a = choice_answer("a", 0.5, Some(vec![0.0, 0.0]));
        assert!(!mismatches(&choice_question(), &clear, &picks_a).is_empty());
    }

    #[test]
    fn test_non_finite_values_are_mismatches() {
        let nan = choice_answer("a", 0.8, Some(vec![f64::NAN, -1.0]));
        assert!(!mismatches(&choice_question(), &choice_expected(), &nan).is_empty());
    }

    #[test]
    fn test_choice_must_select_a_candidate_with_the_largest_expected_probability() {
        let wrong = choice_answer("b", 0.8, Some(vec![1.0, -1.0]));
        assert_eq!(
            mismatches(&choice_question(), &choice_expected(), &wrong).len(),
            1
        );
        // 期待確率が同じ候補は、どちらを選んでもよい。
        let tied = json!({"logits": [0.0, 0.0], "probabilities": {"a": 0.5, "b": 0.5}});
        let picks_b = choice_answer("b", 0.5, Some(vec![0.0, 0.0]));
        assert!(mismatches(&choice_question(), &tied, &picks_b).is_empty());
    }

    #[test]
    fn test_answer_of_another_type_is_a_mismatch() {
        let noul = Answer::noul(0.8).with_logits(vec![1.0, -1.0]);
        assert_eq!(
            mismatches(&choice_question(), &choice_expected(), &noul).len(),
            1
        );
    }

    #[test]
    fn test_noul_probability_is_compared() {
        let question = json!({"type": "noul"});
        let expected = json!({"logits": [1.0, -1.0], "noul": 0.7});
        let matching = Answer::noul(0.7).with_logits(vec![1.0, -1.0]);
        assert!(mismatches(&question, &expected, &matching).is_empty());
        let shifted = Answer::noul(0.7 + 2.0e-5).with_logits(vec![1.0, -1.0]);
        assert_eq!(mismatches(&question, &expected, &shifted).len(), 1);
    }

    #[test]
    fn test_score_probabilities_are_matched_by_stage_index() {
        let question = score_question(&["低", "高"]);
        let expected =
            json!({"logits": [0.0, 0.0], "probabilities": {"低": 0.25, "高": 0.75}, "score": 0.75});
        assert!(mismatches(&question, &expected, &score_answer(&[0.25, 0.75], 0.75)).is_empty());
        // 段階の順が入れ替わると、確率が合わない。
        assert_eq!(
            mismatches(&question, &expected, &score_answer(&[0.75, 0.25], 0.75)).len(),
            2
        );
        // 期待値のずれも検出する。
        assert_eq!(
            mismatches(
                &question,
                &expected,
                &score_answer(&[0.25, 0.75], 0.75 + 2.0e-5)
            )
            .len(),
            1
        );
    }

    #[test]
    fn test_score_with_duplicate_or_empty_labels_uses_index_keys() {
        let expected =
            json!({"logits": [0.0, 0.0], "probabilities": {"0": 0.25, "1": 0.75}, "score": 0.75});
        for labels in [["同じ", "同じ"], ["", "高"]] {
            let question = score_question(&labels);
            assert!(
                mismatches(&question, &expected, &score_answer(&[0.25, 0.75], 0.75)).is_empty(),
                "段階 {labels:?} の添字の照合に失敗。"
            );
        }
    }

    #[test]
    fn test_max_diffs_are_recorded_per_value_kind() {
        let actual = choice_answer("a", 0.8 + 4.0e-6, Some(vec![1.0 + 3.0e-5, -1.0]));
        let comparison = compare(&choice_question(), &choice_expected(), &actual);
        assert!(comparison.mismatches.is_empty());
        assert_eq!(comparison.logit.count, 2);
        assert!((comparison.logit.max - 3.0e-5).abs() < 1.0e-9);
        assert_eq!(comparison.probability.count, 2);
        assert!((comparison.probability.max - 4.0e-6).abs() < 1.0e-9);
        assert_eq!(comparison.noul.count, 0);
        assert_eq!(comparison.score.count, 0);
    }

    #[test]
    fn test_noul_and_score_diffs_are_recorded_separately() {
        let noul_question = json!({"type": "noul"});
        let noul_expected = json!({"logits": [1.0, -1.0], "noul": 0.7});
        let noul = Answer::noul(0.7 + 6.0e-6).with_logits(vec![1.0, -1.0]);
        let comparison = compare(&noul_question, &noul_expected, &noul);
        assert_eq!(comparison.noul.count, 1);
        assert!((comparison.noul.max - 6.0e-6).abs() < 1.0e-9);
        assert_eq!(comparison.probability.count, 0);

        let question = score_question(&["低", "高"]);
        let expected =
            json!({"logits": [0.0, 0.0], "probabilities": {"低": 0.25, "高": 0.75}, "score": 0.75});
        let comparison = compare(
            &question,
            &expected,
            &score_answer(&[0.25, 0.75], 0.75 + 7.0e-6),
        );
        assert_eq!(comparison.score.count, 1);
        assert!((comparison.score.max - 7.0e-6).abs() < 1.0e-9);
        assert_eq!(comparison.probability.count, 2);
        assert_eq!(comparison.noul.count, 0);
    }

    #[test]
    fn test_max_diff_keeps_the_largest_across_answers() {
        let mut comparison = Comparison::new(ModelPrecision::Fp32);
        for shift in [1.0e-5, 4.0e-5, 2.0e-5] {
            let actual = choice_answer("a", 0.8, Some(vec![1.0 + shift, -1.0]));
            compare_answer(
                "case/q",
                &choice_question(),
                &choice_expected(),
                &actual,
                &mut comparison,
            );
        }
        assert_eq!(comparison.logit.count, 6);
        assert!((comparison.logit.max - 4.0e-5).abs() < 1.0e-9);
    }

    #[test]
    fn test_non_finite_diff_is_recorded_as_infinite() {
        let nan = choice_answer("a", 0.8, Some(vec![f64::NAN, -1.0]));
        let comparison = compare(&choice_question(), &choice_expected(), &nan);
        assert!(comparison.logit.max.is_infinite());
    }

    #[test]
    fn test_missing_values_are_not_recorded_as_diffs() {
        let missing = choice_answer("a", 0.8, None);
        let comparison = compare(&choice_question(), &choice_expected(), &missing);
        assert_eq!(comparison.logit.count, 0);
        assert_eq!(comparison.probability.count, 2);
    }

    #[test]
    fn test_summary_lists_max_diffs_with_tolerances_and_counts() {
        let actual = choice_answer("a", 0.8 + 4.0e-6, Some(vec![1.0 + 3.0e-5, -1.0]));
        let summary = compare(&choice_question(), &choice_expected(), &actual).summary();
        assert!(
            summary.starts_with("契約 v2 の最大差 [fp32]: "),
            "{summary}"
        );
        assert!(
            summary.contains("生ロジット 3.000e-5 (上限 1.0e-4、2 件)"),
            "{summary}"
        );
        assert!(
            summary.contains("確率 4.000e-6 (上限 1.0e-5、2 件)"),
            "{summary}"
        );
        assert!(summary.contains("Noul 比較なし"), "{summary}");
        assert!(summary.contains("Score 比較なし"), "{summary}");
        assert!(summary.ends_with('。'), "{summary}");
    }

    #[test]
    fn test_score_keys_pair_response_index_with_label() {
        let keys = score_keys("case/q", &score_question(&["低", "中", "高"]));
        let expected: Vec<(String, String)> = [("0", "低"), ("1", "中"), ("2", "高")]
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect();
        assert_eq!(keys, expected);
    }
}
