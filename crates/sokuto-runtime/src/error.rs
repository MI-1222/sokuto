//! # ランタイムエラー型定義モジュール
//!
//! トークナイザー処理および推論パイプラインで発生するエラーを定義する。

use thiserror::Error;

pub use sokuto_pipeline::error::PipelineError;

/// ランタイム推論エンジンで発生するエラー型。
///
///
/// 前後処理のエラー ([`PipelineError`]) は、`?` や `From` でこの型に変換できる。
/// 同じ種別がこの型にもあるもの (`Core`、`InvalidQuestion`、`ModelContractViolation`) は同名の種別に移し、
/// 残りは [`RuntimeError::Pipeline`] に包む。
#[derive(Debug, Error)]
pub enum RuntimeError {
    /// 推論の前後処理にだけある種別 (トークナイザーの読み込みやプロンプトの組み立て) のエラー。
    ///
    /// 説明文は内側のエラーのものをそのまま使う。
    /// `From<PipelineError>` は、この型にも同じ種別があるエラーをここに入れない。
    #[error(transparent)]
    Pipeline(PipelineError),

    /// 不正な質問スキーマまたは評価基準。
    #[error("質問仕様が不正です: {0}")]
    InvalidQuestion(String),

    /// ONNX Runtime 内部エラー。
    #[error("ONNX Runtime 内部エラー: {0}。")]
    Ort(#[from] ort::Error),

    /// ONNX Runtime セッション構築設定エラー。
    #[error("ONNX Runtime 設定エラー: {0}。")]
    OrtConfig(String),

    /// モデルの入出力契約違反(テンソル名や次元数の不整合)。
    #[error("モデル入出力契約違反: {0}")]
    ModelContractViolation(String),

    /// テンソルデータが不正(系列長超過インデックスや NaN/Inf など)。
    #[error("テンソルデータが不正です: {0}")]
    InvalidTensorData(String),

    /// Execution Provider の初期化エラー。
    #[error("Execution Provider の初期化に失敗しました: {0}")]
    ExecutionProviderError(String),

    /// キャッシュ未登録または期限切れ。
    #[error("キャッシュキー {0} に対応する特徴量が存在しません。")]
    CacheMiss(u64),

    /// キャッシュと入力テンソルの次元不整合。
    #[error(
        "キャッシュ特徴量と入力テンソルの系列長が不一致です: 期待長={expected}, 実際={actual}。"
    )]
    CacheDimensionMismatch {
        /// 期待される系列長。
        expected: usize,
        /// 実際の系列長。
        actual: usize,
    },

    /// コア数理・型スキーマクレート由来のエラー。
    #[error("コアエラー: {0}")]
    Core(#[from] sokuto_core::error::CoreError),

    /// DAG 静的検証エラー。
    #[error("DAG 静的検証エラー: {0}")]
    DagValidation(#[from] crate::dag::validator::DagValidationError),
}

impl From<PipelineError> for RuntimeError {
    /// 同じ原因のエラーが、前後処理を通る経路と通らない経路で別の種別にならないように移し替える。
    ///
    /// 種別を足したときに移し先の判断が漏れないよう、全種別を列挙する。
    fn from(err: PipelineError) -> Self {
        match err {
            PipelineError::Core(inner) => Self::Core(inner),
            PipelineError::InvalidQuestion(message) => Self::InvalidQuestion(message),
            PipelineError::ModelContractViolation(message) => Self::ModelContractViolation(message),
            err @ (PipelineError::TokenizerLoadError(_)
            | PipelineError::MissingSpecialToken { .. }
            | PipelineError::InvalidOptionMarkerEncoding { .. }
            | PipelineError::TokenizerEncodeError(_)
            | PipelineError::PromptExceedsMaxLength { .. }
            | PipelineError::OptionMarkerCountMismatch { .. }) => Self::Pipeline(err),
        }
    }
}

/// ランタイム処理の標準結果型。
pub type Result<T> = std::result::Result<T, RuntimeError>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dag::validator::DagValidationError;
    use sokuto_core::error::CoreError;

    /// 内側のエラーを包んでも、説明文の末尾が句点の重複にならないこと。
    #[test]
    fn test_wrapped_error_message_has_no_duplicate_period() {
        let wrapped_core = RuntimeError::from(CoreError::ContractV1NotAllowed).to_string();
        assert!(
            wrapped_core.ends_with('。') && !wrapped_core.ends_with("。。"),
            "CoreError を包んだ説明文の末尾が不正: {wrapped_core}"
        );

        let wrapped_dag = RuntimeError::from(DagValidationError::EmptyNodes).to_string();
        assert!(
            wrapped_dag.ends_with('。') && !wrapped_dag.ends_with("。。"),
            "DagValidationError を包んだ説明文の末尾が不正: {wrapped_dag}"
        );
    }

    /// `RuntimeError` にも同じ種別がある前後処理のエラーは、同名の種別に移す。
    ///
    /// 推論の経路が前後処理を通るかどうかで、同じ原因のエラーの種別が変わらないようにする。
    #[test]
    fn test_from_pipeline_error_maps_shared_variants_to_runtime_variants() {
        let error = PipelineError::Core(CoreError::ContractV1NotAllowed);
        let expected = error.to_string();
        let converted = RuntimeError::from(error);
        assert!(
            matches!(
                converted,
                RuntimeError::Core(CoreError::ContractV1NotAllowed)
            ),
            "Core の移し替えに失敗: {converted:?}"
        );
        assert_eq!(converted.to_string(), expected);

        let error = PipelineError::InvalidQuestion("候補が空です。".to_string());
        let expected = error.to_string();
        let converted = RuntimeError::from(error);
        assert!(
            matches!(&converted, RuntimeError::InvalidQuestion(message) if message == "候補が空です。"),
            "InvalidQuestion の移し替えに失敗: {converted:?}"
        );
        assert_eq!(converted.to_string(), expected);

        let error = PipelineError::ModelContractViolation("次元が不正です。".to_string());
        let expected = error.to_string();
        let converted = RuntimeError::from(error);
        assert!(
            matches!(&converted, RuntimeError::ModelContractViolation(message) if message == "次元が不正です。"),
            "ModelContractViolation の移し替えに失敗: {converted:?}"
        );
        assert_eq!(converted.to_string(), expected);
    }

    /// 前後処理にだけある種別は `Pipeline` に包み、接頭辞や句点を足さない。
    #[test]
    fn test_from_pipeline_error_wraps_pipeline_only_variants() {
        let cases = [
            PipelineError::TokenizerLoadError("読み込み元が不正".to_string()),
            PipelineError::MissingSpecialToken { token: "[OP]" },
            PipelineError::InvalidOptionMarkerEncoding {
                expected: 1,
                actual: vec![2, 3],
            },
            PipelineError::TokenizerEncodeError("入力が不正".to_string()),
            PipelineError::PromptExceedsMaxLength {
                fixed_len: 10,
                max_len: 8,
            },
            PipelineError::OptionMarkerCountMismatch {
                detected: 1,
                expected: 2,
            },
        ];
        for error in cases {
            let expected = error.to_string();
            let converted = RuntimeError::from(error);
            assert!(
                matches!(converted, RuntimeError::Pipeline(_)),
                "Pipeline への包み込みに失敗: {converted:?}"
            );
            assert_eq!(converted.to_string(), expected);
        }
    }

    /// 呼び出し側が句点を付ける文字列型の説明文でも、句点が重複しないこと。
    #[test]
    fn test_string_payload_message_has_no_duplicate_period() {
        let message = RuntimeError::InvalidQuestion("候補が空です。".to_string()).to_string();
        assert_eq!(message, "質問仕様が不正です: 候補が空です。");
    }
}
