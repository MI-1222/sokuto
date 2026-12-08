//! # JavaScript 公開層
//!
//! 本体の型を `wasm-bindgen` で包む。判定の処理は持たない。
//! テンソルは `BigInt64Array`、ロジットは `Float32Array`、判定結果は JSON 文字列で受け渡す。
//! 失敗は、説明文を持つ JavaScript の `Error` として送出する。

use wasm_bindgen::prelude::*;

use crate::pipeline::{PreparedRequest, QuestionInput, SokutoPipeline};

/// JavaScript に公開する実行器。
#[wasm_bindgen(js_name = SokutoPipeline)]
pub struct JsSokutoPipeline(SokutoPipeline);

#[wasm_bindgen(js_class = SokutoPipeline)]
impl JsSokutoPipeline {
    /// `tokenizer.json` と `calibration.json` の内容から作成する。
    #[wasm_bindgen(constructor)]
    pub fn new(tokenizer_json: &str, calibration_json: &str) -> Result<JsSokutoPipeline, JsError> {
        Ok(Self(SokutoPipeline::new(tokenizer_json, calibration_json)?))
    }

    /// State (JSON 文字列) と質問群 (JSON 文字列) から、モデル入力を作る。
    pub fn prepare(
        &self,
        state_json: &str,
        questions_json: &str,
    ) -> Result<JsPreparedRequest, JsError> {
        Ok(JsPreparedRequest(
            self.0.prepare(state_json, questions_json)?,
        ))
    }

    /// 質問の順に連結したロジットから、`answers`、`usage`、`routing` を持つ JSON 文字列を返す。
    pub fn finish(&self, prepared: &JsPreparedRequest, logits: &[f32]) -> Result<String, JsError> {
        let output = self.0.finish(&prepared.0, logits)?;
        Ok(serde_json::to_string(&output)?)
    }
}

/// JavaScript に公開する、前処理を終えたリクエスト。
///
/// 使い終えたら `free()` で解放する。
#[wasm_bindgen(js_name = PreparedRequest)]
pub struct JsPreparedRequest(PreparedRequest);

#[wasm_bindgen(js_class = PreparedRequest)]
impl JsPreparedRequest {
    /// 質問の数。
    #[wasm_bindgen(getter)]
    pub fn length(&self) -> usize {
        self.0.inputs().len()
    }

    /// 指定した番号の質問識別子。
    #[wasm_bindgen(js_name = questionId)]
    pub fn question_id(&self, index: usize) -> Result<String, JsError> {
        Ok(self.input(index)?.id.clone())
    }

    /// 指定した番号の質問のトークン列 (`[1, sequence_length]`)。
    #[wasm_bindgen(js_name = inputIds)]
    pub fn input_ids(&self, index: usize) -> Result<Vec<i64>, JsError> {
        Ok(self.input(index)?.input_ids.clone())
    }

    /// 指定した番号の質問のアテンションマスク (`[1, sequence_length]`)。
    #[wasm_bindgen(js_name = attentionMask)]
    pub fn attention_mask(&self, index: usize) -> Result<Vec<i64>, JsError> {
        Ok(self.input(index)?.attention_mask.clone())
    }

    /// 指定した番号の質問の `[OP]` の位置 (`[1, num_options]`)。
    #[wasm_bindgen(js_name = opIndices)]
    pub fn op_indices(&self, index: usize) -> Result<Vec<i64>, JsError> {
        Ok(self.input(index)?.op_indices.clone())
    }

    /// 指定した番号の質問の型の番号。モデルが `question_type` の入力を持つ場合にだけ使う。
    #[wasm_bindgen(js_name = questionType)]
    pub fn question_type(&self, index: usize) -> Result<i64, JsError> {
        Ok(self.input(index)?.question_type)
    }
}

impl JsPreparedRequest {
    fn input(&self, index: usize) -> Result<&QuestionInput, JsError> {
        self.0
            .inputs()
            .get(index)
            .ok_or_else(|| JsError::new(&format!("質問の番号 {index} が範囲外です。")))
    }
}
