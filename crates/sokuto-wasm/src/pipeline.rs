//! # 前処理と後処理の本体モジュール
//!
//! ターゲットに依存しない型と処理を提供する。

use indexmap::IndexMap;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use sokuto_core::contract::calibration::CalibrationConfig;
use sokuto_core::contract::model_spec::question_type_id;
use sokuto_core::gating::{GatingConfig, SystemRoutingSummary, evaluate_response_routing};
use sokuto_core::schema::{
    Answer, Criteria, Question, QuestionType, Usage, validate_request_payload,
};
use sokuto_pipeline::JevTokenizer;
use sokuto_pipeline::gating::evaluate_and_gate_answer;
use sokuto_pipeline::padding::pad_sequences;

use crate::error::{Result, WasmError};

/// 受け付ける Choice の候補数の上限。
///
/// この数を超える質問は、サーバーでは候補を絞り込む 2 段階の推論になる。
/// 本クレートは絞り込みを持たないため、結果の食い違いを避けて拒否する。
pub const MAX_CHOICE_CANDIDATES: usize = 30;

/// 1 質問分のモデル入力。バッチの大きさは 1 とする。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuestionInput {
    /// 質問識別子。
    pub id: String,
    /// トークン列 (`int64[1, sequence_length]`)。
    pub input_ids: Vec<i64>,
    /// アテンションマスク (`int64[1, sequence_length]`)。
    pub attention_mask: Vec<i64>,
    /// 候補の `[OP]` マーカーの位置 (`int64[1, num_options]`)。
    pub op_indices: Vec<i64>,
    /// 質問の型の番号。モデルが `question_type` の入力を持つ場合にだけ渡す。
    pub question_type: i64,
}

/// 前処理を終えたリクエスト。後処理に必要な State と質問を保持する。
#[derive(Debug, Clone)]
pub struct PreparedRequest {
    state_text: String,
    questions: IndexMap<String, Question>,
    inputs: Vec<QuestionInput>,
    usage: Usage,
}

impl PreparedRequest {
    /// 質問の順に並んだモデル入力を返す。
    pub fn inputs(&self) -> &[QuestionInput] {
        &self.inputs
    }
}

/// 判定結果。サーバーの応答の `answers`、`usage`、`routing` と同じ形で直列化する。
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct JudgeOutput {
    /// 質問識別子ごとの判定結果。
    pub answers: IndexMap<String, Answer>,
    /// トークン使用量。
    pub usage: Usage,
    /// リクエスト全体のルーティングの集約。
    pub routing: SystemRoutingSummary,
}

/// トークナイザーと較正設定を保持する、前処理と後処理の実行器。
#[derive(Debug)]
pub struct SokutoPipeline {
    tokenizer: JevTokenizer,
    calibration: CalibrationConfig,
    gating: GatingConfig,
}

impl SokutoPipeline {
    /// `tokenizer.json` と `calibration.json` の内容から作成する。
    ///
    /// トークナイザーの読み込みは時間がかかるため、作成した実行器は使い回す。
    /// ゲーティングの閾値は、サーバーと同じく較正設定の値を使う。
    ///
    /// # Errors
    /// トークナイザー定義が読み込めない場合と、較正設定が不正な場合。
    pub fn new(tokenizer_json: &str, calibration_json: &str) -> Result<Self> {
        let tokenizer = JevTokenizer::from_json_str(tokenizer_json)?;
        let calibration = CalibrationConfig::from_json_str(calibration_json)?;
        let gating = calibration.gating_config();
        Ok(Self {
            tokenizer,
            calibration,
            gating,
        })
    }

    /// State と質問群を検査し、質問ごとのモデル入力を作る。
    ///
    /// 質問の検証はサーバーと同じ関数で行い、State の検査より先に実行する。
    /// 系列長は、サーバーと同じく 4 の倍数にそろえる。
    ///
    /// # Arguments
    /// - `state_json`: State を JSON にした文字列。文字列の State は、引用符を含む JSON 文字列にする。
    /// - `questions_json`: 質問識別子から質問定義への JSON オブジェクト。サーバーのリクエストの `questions` と同じ形。
    ///
    /// # Errors
    /// JSON が解析できない場合、質問の検証に失敗した場合、State が空の場合、
    /// Choice の候補数が [`MAX_CHOICE_CANDIDATES`] を超える場合、トークナイズに失敗した場合。
    pub fn prepare(&self, state_json: &str, questions_json: &str) -> Result<PreparedRequest> {
        let state: Value = parse_json("state_json", state_json)?;
        let questions: IndexMap<String, Question> = parse_json("questions_json", questions_json)?;

        validate_request_payload(&questions, None)?;
        let state_text = into_state_text(state);
        if state_text.trim().is_empty() {
            return Err(WasmError::BlankState);
        }
        ensure_choice_limit(&questions)?;

        let state_ids = self.tokenizer.encode_state(&state_text)?;
        let mut input_tokens = self.tokenizer.state_sequence_len(state_ids.len());
        let mut inputs = Vec::with_capacity(questions.len());
        for (id, question) in &questions {
            input_tokens += self.tokenizer.count_question_tokens(question)?;
            let tokenized = self.tokenizer.encode_with_pretokenized_state(
                &state_ids,
                question,
                self.tokenizer.max_sequence_length(),
            )?;
            let padded = pad_sequences(
                &tokenized.input_ids,
                &tokenized.attention_mask,
                tokenized.input_ids.len(),
            );
            inputs.push(QuestionInput {
                id: id.clone(),
                input_ids: padded.input_ids.into_owned(),
                attention_mask: padded.attention_mask.into_owned(),
                op_indices: tokenized.op_indices,
                question_type: question_type_id(question.question_type),
            });
        }

        Ok(PreparedRequest {
            state_text,
            questions,
            inputs,
            usage: Usage::new(input_tokens),
        })
    }

    /// モデルが返したロジットから、判定結果を算出する。
    ///
    /// # Arguments
    /// - `prepared`: [`Self::prepare`] の結果。
    /// - `logits`: 全質問の `logits` を、質問の順に連結した列。各質問の長さは候補数と同じ。
    ///
    /// # Errors
    /// ロジットの要素数が合わない場合と、判定の算出に失敗した場合 (非有限の値など)。
    pub fn finish(&self, prepared: &PreparedRequest, logits: &[f32]) -> Result<JudgeOutput> {
        let expected: usize = prepared.inputs.iter().map(|i| i.op_indices.len()).sum();
        if logits.len() != expected {
            return Err(WasmError::LogitsLengthMismatch {
                expected,
                actual: logits.len(),
            });
        }

        let mut rest = logits;
        let mut answers = IndexMap::with_capacity(prepared.inputs.len());
        // `inputs` は `questions` と同じ順に作る。
        for (input, (id, question)) in prepared.inputs.iter().zip(&prepared.questions) {
            let (head, tail) = rest.split_at(input.op_indices.len());
            rest = tail;
            let values: Vec<f64> = head.iter().map(|&v| f64::from(v)).collect();
            let answer = evaluate_and_gate_answer(
                question,
                &values,
                Some(&prepared.state_text),
                Some(id),
                Some(&self.gating),
                &self.calibration,
            )?;
            answers.insert(id.clone(), answer);
        }

        let routing = evaluate_response_routing(&answers);
        Ok(JudgeOutput {
            answers,
            usage: prepared.usage,
            routing,
        })
    }
}

/// 引数の JSON を解析する。
fn parse_json<T: DeserializeOwned>(argument: &'static str, json: &str) -> Result<T> {
    serde_json::from_str(json).map_err(|e| WasmError::InvalidJson {
        argument,
        message: e.to_string(),
    })
}

/// State を、サーバーと同じ規則で文字列にする。
///
/// 文字列はそのまま、`null` は空文字、ほかの値は JSON 文字列にする。
fn into_state_text(state: Value) -> String {
    match state {
        Value::String(text) => text,
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// Choice の候補数が [`MAX_CHOICE_CANDIDATES`] 以下であることを確かめる。
fn ensure_choice_limit(questions: &IndexMap<String, Question>) -> Result<()> {
    let choices = questions
        .iter()
        .filter(|(_, q)| q.question_type == QuestionType::Choice);
    for (id, question) in choices {
        let count = question
            .criteria
            .as_ref()
            .and_then(Criteria::as_map)
            .map_or(0, IndexMap::len);
        if count > MAX_CHOICE_CANDIDATES {
            return Err(WasmError::TooManyChoices {
                question_id: id.clone(),
                count,
                max: MAX_CHOICE_CANDIDATES,
            });
        }
    }
    Ok(())
}
