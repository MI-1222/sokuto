//! # エラー型定義モジュール
//!
//! ブラウザ向けの前処理と後処理で発生するエラーを定義する。

use sokuto_core::error::CoreError;
use sokuto_pipeline::PipelineError;
use thiserror::Error;

/// ブラウザ向けの前処理と後処理で発生するエラー型。
#[derive(Debug, Error)]
pub enum WasmError {
    /// 引数の JSON が解析できない、または型が合わない。
    #[error("{argument} の JSON の解析に失敗しました: {message}。")]
    InvalidJson {
        /// 解析に失敗した引数の名前。
        argument: &'static str,
        /// 解析器のエラー文。
        message: String,
    },

    /// State が空、空白のみ、または `null`。
    #[error("State 本文が空です。State 本文を含めて指定してください。")]
    BlankState,

    /// Choice の候補数が、全候補を 1 回で推論できる上限を超えている。
    #[error(
        "質問 '{question_id}' の Choice の候補数 ({count}) が、上限 ({max}) を超えています。候補数を減らしてください。"
    )]
    TooManyChoices {
        /// 質問識別子。
        question_id: String,
        /// 指定された候補数。
        count: usize,
        /// 許容する候補数の上限。
        max: usize,
    },

    /// 渡されたロジットの数が、全質問の候補数の合計と一致しない。
    #[error("ロジットの要素数 ({actual}) が、全質問の候補数の合計 ({expected}) と一致しません。")]
    LogitsLengthMismatch {
        /// 全質問の候補数の合計。
        expected: usize,
        /// 渡された要素数。
        actual: usize,
    },

    /// トークナイズまたは判定の算出のエラー。
    #[error(transparent)]
    Pipeline(#[from] PipelineError),

    /// 質問、ゲーティング設定、較正設定の検証エラー。
    #[error(transparent)]
    Core(#[from] CoreError),
}

/// 本クレートの標準結果型。
pub type Result<T> = std::result::Result<T, WasmError>;
