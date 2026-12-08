//! # 前後処理のエラー型定義モジュール
//!
//! トークナイズと、判定結果の算出で発生するエラーを定義する。

use thiserror::Error;

/// 推論の前後処理で発生するエラー型。
#[derive(Debug, Error)]
pub enum PipelineError {
    /// トークナイザー定義ファイルの読み込み失敗。
    #[error("トークナイザーファイルの読み込みに失敗しました: {0}。")]
    TokenizerLoadError(String),

    /// 必須特殊トークンが未定義。
    #[error("必須特殊トークン '{token}' がトークナイザー内に存在しません。")]
    MissingSpecialToken {
        /// 未定義の特殊トークン文字列。
        token: &'static str,
    },

    /// オプションマーカートークン \[OP\] が単一トークンとして分割されていない。
    #[error(
        "オプションマーカー [OP] の分割テストに失敗しました: 期待ID={expected}, 実際={actual:?}。"
    )]
    InvalidOptionMarkerEncoding {
        /// 期待される単一トークンID。
        expected: u32,
        /// 実際にエンコードされたトークンID列。
        actual: Vec<u32>,
    },

    /// トークナイズ処理時の内部エラー。
    #[error("トークナイズ処理中にエラーが発生しました: {0}。")]
    TokenizerEncodeError(String),

    /// プロンプトの固定部が最大許容系列長を超過している。
    #[error(
        "プロンプト固定長 ({fixed_len}) が最大系列長 ({max_len}) を超過しており、State を収容できません。"
    )]
    PromptExceedsMaxLength {
        /// 固定部分の合計トークン数。
        fixed_len: usize,
        /// 許容最大系列長。
        max_len: usize,
    },

    /// 検出された \[OP\] マーカー数と質問候補数の不一致。
    #[error("検出された [OP] マーカー数 ({detected}) が候補数 ({expected}) と一致しません。")]
    OptionMarkerCountMismatch {
        /// 検出されたマーカー数。
        detected: usize,
        /// 期待される候補数。
        expected: usize,
    },

    /// 不正な質問スキーマまたは評価基準。
    #[error("質問仕様が不正です: {0}")]
    InvalidQuestion(String),

    /// モデルの入力契約違反 (テンソルの次元の不整合)。
    #[error("モデル入出力契約違反: {0}")]
    ModelContractViolation(String),

    /// コア数理・型スキーマクレート由来のエラー。
    #[error("コアエラー: {0}")]
    Core(#[from] sokuto_core::error::CoreError),
}

/// 前後処理の標準結果型。
pub type Result<T> = std::result::Result<T, PipelineError>;

#[cfg(test)]
mod tests {
    use super::*;
    use sokuto_core::error::CoreError;

    /// 内側のエラーを包んでも、説明文の末尾が句点の重複にならないこと。
    #[test]
    fn test_wrapped_core_error_message_has_no_duplicate_period() {
        let message = PipelineError::from(CoreError::ContractV1NotAllowed).to_string();
        assert!(
            message.ends_with('。') && !message.ends_with("。。"),
            "CoreError を包んだ説明文の末尾が不正: {message}"
        );
    }

    /// 呼び出し側が句点を付ける文字列型の説明文でも、句点が重複しないこと。
    #[test]
    fn test_string_payload_message_has_no_duplicate_period() {
        let message = PipelineError::InvalidQuestion("候補が空です。".to_string()).to_string();
        assert_eq!(message, "質問仕様が不正です: 候補が空です。");
    }
}
