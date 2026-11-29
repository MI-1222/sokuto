//! # エラー型モジュール
//!
//! `sokuto-core` クレート内で発生するドメインエラーおよび結果型を定義する。

use thiserror::Error;

use crate::contract::model_spec::{
    MAX_NUM_OPTIONS, MAX_SCORE_LEVELS, METADATA_KEY_CONTRACT_VERSION, MIN_NUM_OPTIONS,
    MIN_SCORE_LEVELS, TENSOR_QUESTION_TYPE,
};
use crate::schema::QuestionType;

/// 質問識別子(任意)に基づき、エラーメッセージ用のプレフィックス文字列を生成する。
fn question_prefix(id: &Option<String>) -> String {
    match id {
        Some(qid) => format!("質問 '{qid}': "),
        None => String::new(),
    }
}

/// `sokuto-core` の標準結果型。
pub type Result<T> = std::result::Result<T, CoreError>;

/// コアモジュールで発生するエラーの列挙型。
#[derive(Debug, Error, PartialEq)]
pub enum CoreError {
    /// 選択肢の数が制限範囲外である場合のエラー(Choice 型は 1〜255 個)。
    #[error(
        "{prefix}Choice 型の候補数は {min}〜{max} 個である必要がありますが、{count} 個指定されました。",
        prefix = question_prefix(question_id),
        min = MIN_NUM_OPTIONS,
        max = MAX_NUM_OPTIONS
    )]
    InvalidChoiceCount {
        /// 対象の質問識別子(任意)。
        question_id: Option<String>,
        /// 指定された候補数。
        count: usize,
    },

    /// スコア評価尺度の段階数が範囲外である場合のエラー(Score 型は 2〜10 段階)。
    #[error(
        "{prefix}Score 型の評価尺度数は {min}〜{max} 段階である必要がありますが、{count} 個指定されました。",
        prefix = question_prefix(question_id),
        min = MIN_SCORE_LEVELS,
        max = MAX_SCORE_LEVELS
    )]
    InvalidScoreLevelCount {
        /// 対象の質問識別子(任意)。
        question_id: Option<String>,
        /// 指定された段階数。
        count: usize,
    },

    /// 質問タイプに対する評価基準(Criteria)の形式が不一致である場合のエラー。
    #[error(
        "{prefix}{question_type} 型に対して不正な Criteria 形式が指定されました。期待値: {expected}、実際: {actual}。",
        prefix = question_prefix(question_id)
    )]
    InvalidCriteriaType {
        /// 対象の質問識別子(任意)。
        question_id: Option<String>,
        /// 対象の質問タイプ。
        question_type: QuestionType,
        /// 期待される形式名。
        expected: &'static str,
        /// 実際に指定された形式名。
        actual: &'static str,
    },

    /// 必須の評価基準(Criteria)が欠落している場合のエラー。
    #[error(
        "{prefix}{question_type} 型には Criteria の指定が必須です。",
        prefix = question_prefix(question_id)
    )]
    MissingCriteria {
        /// 対象の質問識別子(任意)。
        question_id: Option<String>,
        /// 対象の質問タイプ。
        question_type: QuestionType,
    },

    /// Choice 型の候補識別子が空文字または空白のみの場合のエラー。
    ///
    /// 候補の説明文と、Score 型の段階では返さない。
    #[error(
        "{prefix}Criteria の候補識別子が空です。空白以外の文字列を指定してください。",
        prefix = question_prefix(question_id)
    )]
    EmptyCriteriaLabel {
        /// 対象の質問識別子(任意)。
        question_id: Option<String>,
    },

    /// Choice 型の候補識別子が、前後の空白を除くと重複する場合のエラー。
    ///
    /// 候補の説明文と、Score 型の段階では返さない。
    #[error(
        "{prefix}Criteria に重複する候補識別子 '{label}' が指定されました。",
        prefix = question_prefix(question_id)
    )]
    DuplicateCriteriaLabel {
        /// 対象の質問識別子(任意)。
        question_id: Option<String>,
        /// 重複が検出された候補識別子。
        label: String,
    },

    /// 質問リストが空である場合のエラー。
    #[error("リクエストに含まれる questions が空です。1 件以上の質問を指定してください。")]
    EmptyQuestions,

    /// 確率分布の計算やエントロピー算出における数値計算エラー。
    #[error(
        "{prefix}数値計算エラーが発生しました: {message}。",
        prefix = question_prefix(question_id)
    )]
    MathError {
        /// 対象の質問識別子(任意)。
        question_id: Option<String>,
        /// エラー詳細メッセージ。
        message: String,
    },

    /// シリアライズまたはデシリアライズ失敗エラー。
    #[error("シリアライズ/デシリアライズに失敗しました: {message}。")]
    SerializationError {
        /// エラー詳細メッセージ。
        message: String,
    },

    /// 確信度ゲーティング設定のバリデーションエラー。
    #[error("ゲーティング設定が不正です: {message}。")]
    InvalidGatingConfig {
        /// エラー詳細メッセージ。
        message: String,
    },

    /// キャリブレーション設定のバリデーションエラー。
    #[error("キャリブレーション設定が不正です: {message}。")]
    InvalidCalibrationConfig {
        /// エラー詳細メッセージ。
        message: String,
    },

    /// バッチサイズが 0 または仕様制約外である場合のエラー。
    #[error("バッチサイズは 1 以上である必要がありますが、{batch_size} が指定されました。")]
    InvalidBatchSize {
        /// 指定されたバッチサイズ。
        batch_size: usize,
    },

    /// 入力系列長が仕様制約外である場合のエラー。
    #[error(
        "入力系列長は {min}〜{max} の範囲内である必要がありますが、{length} が指定されました。"
    )]
    InvalidSequenceLength {
        /// 指定された系列長。
        length: usize,
        /// 許容される最小系列長。
        min: usize,
        /// 許容される最大系列長。
        max: usize,
    },

    /// モデルテンソルにおけるオプションマーカー数(`[OP]`数)が仕様制約外である場合のエラー。
    #[error(
        "モデルオプション数は {min}〜{max} の範囲内である必要がありますが、{count} が指定されました。"
    )]
    InvalidOptionCount {
        /// 指定されたオプション数。
        count: usize,
        /// 許容される最小オプション数。
        min: usize,
        /// 許容される最大オプション数。
        max: usize,
    },

    /// テンソルの形状(shape)が期待される仕様と不一致である場合のエラー。
    #[error("テンソル '{tensor}' の形状が不正です。期待値: {expected:?}、実際: {actual:?}。")]
    InvalidTensorShape {
        /// 対象のテンソル名。
        tensor: &'static str,
        /// 期待される形状。
        expected: Vec<usize>,
        /// 実際に渡された形状。
        actual: Vec<usize>,
    },

    /// モデルが宣言する契約の版に対応していない場合のエラー。
    #[error("モデルが宣言する契約の版 '{declared}' に対応していません。対応する版は 2.x です。")]
    UnsupportedContractVersion {
        /// モデルが宣言する版。
        declared: String,
    },

    /// 版を宣言するモデルに、質問の型の入力テンソルが無い場合のエラー。
    #[error(
        "モデルは契約の版 '{declared}' を宣言していますが、入力テンソル '{TENSOR_QUESTION_TYPE}' がありません。"
    )]
    ContractMissingQuestionType {
        /// モデルが宣言する版。
        declared: String,
    },

    /// 質問の型の入力テンソルを持つモデルに、版の宣言が無い場合のエラー。
    #[error(
        "モデルは入力テンソル '{TENSOR_QUESTION_TYPE}' を持ちますが、メタデータ '{METADATA_KEY_CONTRACT_VERSION}' がありません。モデルをエクスポートし直してください。"
    )]
    ContractMissingVersion,

    /// 互換フラグを有効にせずに、旧構成 (契約 v1) のモデルを読み込もうとした場合のエラー。
    #[error(
        "モデルは契約 v1 (旧構成) のため、読み込みを拒否しました。読み込む場合は、互換フラグ (`--allow-contract-v1` または環境変数 `SOKUTO_ALLOW_CONTRACT_V1=1`) を指定してください。"
    )]
    ContractV1NotAllowed,

    /// テンソル間で特定の次元サイズ(バッチサイズなど)や次元数が不一致である場合のエラー。
    #[error(
        "テンソル '{tensor}' の {dimension} が不一致です。期待値: {expected}、実際: {actual}。"
    )]
    DimensionMismatch {
        /// 対象のテンソル名。
        tensor: &'static str,
        /// 不一致となった次元または属性名(例: "batch_size", "rank")。
        dimension: &'static str,
        /// 期待される値。
        expected: usize,
        /// 実際の値。
        actual: usize,
    },
}

impl CoreError {
    /// エラーに質問識別子 (question_id) のコンテキストを付与または上書きする。
    pub fn with_question_id(mut self, qid: impl Into<String>) -> Self {
        let qid_str = Some(qid.into());
        match &mut self {
            Self::InvalidChoiceCount { question_id, .. }
            | Self::InvalidScoreLevelCount { question_id, .. }
            | Self::InvalidCriteriaType { question_id, .. }
            | Self::MissingCriteria { question_id, .. }
            | Self::EmptyCriteriaLabel { question_id, .. }
            | Self::DuplicateCriteriaLabel { question_id, .. }
            | Self::MathError { question_id, .. } => {
                *question_id = qid_str;
            }
            _ => {}
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_math_error_structured_question_id_and_no_duplicate_prefix() {
        let err = CoreError::MathError {
            question_id: Some("category".to_string()),
            message: "ロジット長が不正です。".to_string(),
        };
        assert_eq!(
            err.to_string(),
            "質問 'category': 数値計算エラーが発生しました: ロジット長が不正です。。"
        );

        // with_question_id を複数回適用してもプレフィックスが重複せず、question_id のみが更新されること。
        let updated = err.with_question_id("category").with_question_id("urgency");
        match &updated {
            CoreError::MathError {
                question_id,
                message,
            } => {
                assert_eq!(question_id.as_deref(), Some("urgency"));
                assert_eq!(message, "ロジット長が不正です。");
            }
            other => panic!("MathError が返る必要があります: {other:?}"),
        }
        assert_eq!(
            updated.to_string(),
            "質問 'urgency': 数値計算エラーが発生しました: ロジット長が不正です。。"
        );
    }

    #[test]
    fn test_criteria_label_errors_and_with_question_id() {
        let empty_err = CoreError::EmptyCriteriaLabel { question_id: None };
        assert_eq!(
            empty_err.to_string(),
            "Criteria の候補識別子が空です。空白以外の文字列を指定してください。"
        );
        let empty_with_id = empty_err.with_question_id("intent");
        assert_eq!(
            empty_with_id.to_string(),
            "質問 'intent': Criteria の候補識別子が空です。空白以外の文字列を指定してください。"
        );

        let dup_err = CoreError::DuplicateCriteriaLabel {
            question_id: None,
            label: "満足".to_string(),
        };
        assert_eq!(
            dup_err.to_string(),
            "Criteria に重複する候補識別子 '満足' が指定されました。"
        );
        let dup_with_id = dup_err.with_question_id("satisfaction");
        assert_eq!(
            dup_with_id.to_string(),
            "質問 'satisfaction': Criteria に重複する候補識別子 '満足' が指定されました。"
        );
    }
}
