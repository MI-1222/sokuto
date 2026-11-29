//! # ONNX モデル入出力テンソル仕様および契約定義モジュール
//!
//! Python 学習・エクスポート側と Rust ランタイム推論エンジン側で
//! 厳密に共有される入出力テンソル名、形状制約、および特殊トークン仕様を定義する。

use crate::error::{CoreError, Result};
use crate::schema::QuestionType;

/// 入力トークン列テンソル名 (`int64[batch_size, sequence_length]`)。
pub const TENSOR_INPUT_IDS: &str = "input_ids";

/// アテンションマスクテンソル名 (`int64[batch_size, sequence_length]`)。
pub const TENSOR_ATTENTION_MASK: &str = "attention_mask";

/// オプションマーカー位置インデックステンソル名 (`int64[batch_size, num_options]`)。
pub const TENSOR_OP_INDICES: &str = "op_indices";

/// 候補インデックステンソルにおけるパディング(未選択スロット)ダミー値。
pub const OP_INDEX_PADDING: i64 = -1;

/// 質問の型の番号テンソル名 (`int64[batch_size]`)。値は [`question_type_id`] で得る。
pub const TENSOR_QUESTION_TYPE: &str = "question_type";

/// 決定ヘッド出力ロジットテンソル名 (`float32[batch_size, num_options]`)。
///
/// モデルに必須の出力。ほかの名前の出力は任意で、ランタイムは出力を名前で取り出す。
/// 任意の出力の追加は契約の版 2.x の範囲とする。
/// このテンソルの名前、型、形状、値の意味を変える場合は、メジャー番号を変える。
pub const TENSOR_LOGITS: &str = "logits";

/// `State` エンコーダが出力し、`Query` 評価器が参照する最終層隠れ状態テンソル名 (`float32[batch_size, state_seq_len, hidden_size]`)。
pub const TENSOR_STATE_HIDDEN_STATES: &str = "state_hidden_states";

/// `State` 系列の有効トークンマスクテンソル名 (`int64[batch_size, state_seq_len]`)。
pub const TENSOR_STATE_MASK: &str = "state_mask";

/// 質問系列の入力トークンID列テンソル名 (`int64[batch_size, query_seq_len]`)。
pub const TENSOR_QUERY_IDS: &str = "query_ids";

/// 質問系列のアテンションマスクテンソル名 (`int64[batch_size, query_seq_len]`)。
pub const TENSOR_QUERY_MASK: &str = "query_mask";

/// 各候補の先頭に付与されるオプションマーカートークン文字列。
pub const TOKEN_OPTION_MARKER: &str = "[OP]";

/// システムで許容される最大入力トークン系列長。
pub const MAX_SEQUENCE_LENGTH: usize = 8192;

/// システムで許容される単一質問あたりの最大候補数(Choice 型上限)。
pub const MAX_NUM_OPTIONS: usize = 255;

/// 最小候補数。
pub const MIN_NUM_OPTIONS: usize = 1;

/// Score 型で許容される最小評価段階数。
pub const MIN_SCORE_LEVELS: usize = 2;

/// Score 型で許容される最大評価段階数。
pub const MAX_SCORE_LEVELS: usize = 10;

/// 質問の型を、`question_type` テンソルに入れる番号へ変換する。
///
/// 番号は学習側 (`QUESTION_TYPE_IDS`) と共有する契約である。
/// モデルは範囲外の番号を検査せず、負の番号は別の型として計算されうるため、この関数の戻り値だけを渡す。
///
/// # Examples
///
/// ```
/// use sokuto_core::{QuestionType, question_type_id};
///
/// assert_eq!(question_type_id(QuestionType::Score), 1);
/// ```
#[must_use]
pub const fn question_type_id(question_type: QuestionType) -> i64 {
    match question_type {
        QuestionType::Choice => 0,
        QuestionType::Score => 1,
        QuestionType::Noul => 2,
    }
}

/// ONNX の `metadata_props` で契約の版を宣言するキー。
///
/// キーと値は学習側のエクスポート処理と共有する。
pub const METADATA_KEY_CONTRACT_VERSION: &str = "sokuto.contract_version";

/// モデルの入出力契約の版。
///
/// 版はモデルの入力テンソル名と、`metadata_props` の宣言から [`ContractVersion::detect`] で判定する。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContractVersion {
    /// 版を宣言せず、`question_type` の入力も持たない旧構成。推論では質問の型を渡さない。
    V1,
    /// 版 2.x を宣言し、`question_type` を入力に持つ構成。
    V2,
}

impl ContractVersion {
    /// モデルの入力テンソル名と版の宣言から、契約の版を判定する。
    ///
    /// # Arguments
    /// - `input_names`: モデル (分離構成では質問側のモデル) の入力テンソル名一覧。
    /// - `declared_version`: [`METADATA_KEY_CONTRACT_VERSION`] の値。キーが無い場合は `None`。
    ///
    /// # Errors
    /// - 宣言が `2.<数字>` の形式でない場合は [`CoreError::UnsupportedContractVersion`]。
    /// - 版を宣言するが `question_type` の入力が無い場合は [`CoreError::ContractMissingQuestionType`]。
    /// - `question_type` の入力があるが版の宣言が無い場合は [`CoreError::ContractMissingVersion`]。
    ///
    /// # Examples
    ///
    /// ```
    /// use sokuto_core::ContractVersion;
    ///
    /// let inputs = ["input_ids", "attention_mask", "op_indices", "question_type"];
    /// assert_eq!(
    ///     ContractVersion::detect(&inputs, Some("2.0")),
    ///     Ok(ContractVersion::V2)
    /// );
    /// assert_eq!(
    ///     ContractVersion::detect(&inputs[..3], None),
    ///     Ok(ContractVersion::V1)
    /// );
    /// ```
    pub fn detect<S: AsRef<str>>(
        input_names: &[S],
        declared_version: Option<&str>,
    ) -> Result<Self> {
        let has_question_type = input_names
            .iter()
            .any(|name| name.as_ref() == TENSOR_QUESTION_TYPE);

        let Some(declared) = declared_version else {
            return if has_question_type {
                Err(CoreError::ContractMissingVersion)
            } else {
                Ok(Self::V1)
            };
        };
        if !is_v2_declaration(declared) {
            return Err(CoreError::UnsupportedContractVersion {
                declared: declared.to_string(),
            });
        }
        if !has_question_type {
            return Err(CoreError::ContractMissingQuestionType {
                declared: declared.to_string(),
            });
        }
        Ok(Self::V2)
    }

    /// この版のモデルを読み込んでよいかを検証する。
    ///
    /// # Arguments
    /// - `allow_contract_v1`: 旧構成 (v1) の読み込みを許可する互換フラグ。v2 の判定には影響しない。
    ///
    /// # Errors
    /// - v1 のモデルで互換フラグが無効な場合は [`CoreError::ContractV1NotAllowed`]。
    pub fn ensure_loadable(self, allow_contract_v1: bool) -> Result<()> {
        match self {
            Self::V1 if !allow_contract_v1 => Err(CoreError::ContractV1NotAllowed),
            Self::V1 | Self::V2 => Ok(()),
        }
    }
}

/// 版の宣言が、契約 v2 の `2.<数字>` の形式であるかを判定する。
///
/// 小数部の違いは任意の項目の追加にとどまるため、どの値も v2 とみなす。
fn is_v2_declaration(declared: &str) -> bool {
    declared
        .strip_prefix("2.")
        .is_some_and(|minor| !minor.is_empty() && minor.bytes().all(|b| b.is_ascii_digit()))
}

/// 検証済みのモデル入力次元情報。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelInputDimensions {
    /// バッチサイズ(質問並列数)。
    pub batch_size: usize,
    /// 入力系列長(パディング含む)。
    pub sequence_length: usize,
    /// 評価候補数。
    pub num_options: usize,
}

impl ModelInputDimensions {
    /// 新規次元情報を構築し、仕様制約を満たしているか検証する。
    pub fn new(batch_size: usize, sequence_length: usize, num_options: usize) -> Result<Self> {
        if batch_size == 0 {
            return Err(CoreError::InvalidBatchSize { batch_size });
        }
        if sequence_length == 0 || sequence_length > MAX_SEQUENCE_LENGTH {
            return Err(CoreError::InvalidSequenceLength {
                length: sequence_length,
                min: 1,
                max: MAX_SEQUENCE_LENGTH,
            });
        }
        if !(MIN_NUM_OPTIONS..=MAX_NUM_OPTIONS).contains(&num_options) {
            return Err(CoreError::InvalidOptionCount {
                count: num_options,
                min: MIN_NUM_OPTIONS,
                max: MAX_NUM_OPTIONS,
            });
        }

        Ok(Self {
            batch_size,
            sequence_length,
            num_options,
        })
    }

    /// 各入力テンソルの形状スライスを検証し、一致する次元情報を返却する。
    ///
    /// 対象は `input_ids`、`attention_mask`、`op_indices` の 3 つである。
    /// 契約 v2 の `question_type` は含めず、長さと番号の範囲は推論を行う側で検査する。
    pub fn validate_tensor_shapes(
        input_ids_shape: &[usize],
        attention_mask_shape: &[usize],
        op_indices_shape: &[usize],
    ) -> Result<Self> {
        if input_ids_shape.len() != 2 {
            return Err(CoreError::DimensionMismatch {
                tensor: TENSOR_INPUT_IDS,
                dimension: "rank",
                expected: 2,
                actual: input_ids_shape.len(),
            });
        }
        if attention_mask_shape != input_ids_shape {
            return Err(CoreError::InvalidTensorShape {
                tensor: TENSOR_ATTENTION_MASK,
                expected: input_ids_shape.to_vec(),
                actual: attention_mask_shape.to_vec(),
            });
        }
        if op_indices_shape.len() != 2 {
            return Err(CoreError::DimensionMismatch {
                tensor: TENSOR_OP_INDICES,
                dimension: "rank",
                expected: 2,
                actual: op_indices_shape.len(),
            });
        }
        if op_indices_shape[0] != input_ids_shape[0] {
            return Err(CoreError::DimensionMismatch {
                tensor: TENSOR_OP_INDICES,
                dimension: "batch_size",
                expected: input_ids_shape[0],
                actual: op_indices_shape[0],
            });
        }

        Self::new(input_ids_shape[0], input_ids_shape[1], op_indices_shape[1])
    }

    /// 出力 logits テンソルの形状が入力次元と整合しているか検証する。
    pub fn validate_output_shape(&self, logits_shape: &[usize]) -> Result<()> {
        if logits_shape.len() != 2 {
            return Err(CoreError::DimensionMismatch {
                tensor: TENSOR_LOGITS,
                dimension: "rank",
                expected: 2,
                actual: logits_shape.len(),
            });
        }
        if logits_shape[0] != self.batch_size || logits_shape[1] != self.num_options {
            return Err(CoreError::InvalidTensorShape {
                tensor: TENSOR_LOGITS,
                expected: vec![self.batch_size, self.num_options],
                actual: logits_shape.to_vec(),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tensor_shape_validation_success() {
        let input_ids = [2, 128];
        let attention_mask = [2, 128];
        let op_indices = [2, 4];

        let dims =
            ModelInputDimensions::validate_tensor_shapes(&input_ids, &attention_mask, &op_indices)
                .unwrap();

        assert_eq!(dims.batch_size, 2);
        assert_eq!(dims.sequence_length, 128);
        assert_eq!(dims.num_options, 4);

        // 出力 logits [2, 4] の検証成功
        assert!(dims.validate_output_shape(&[2, 4]).is_ok());

        // 出力 logits の形状不一致エラー
        let err = dims.validate_output_shape(&[2, 5]).unwrap_err();
        assert_eq!(
            err,
            CoreError::InvalidTensorShape {
                tensor: TENSOR_LOGITS,
                expected: vec![2, 4],
                actual: vec![2, 5],
            }
        );
    }

    #[test]
    fn test_tensor_shape_validation_mismatch() {
        // attention_mask の系列長不一致
        let res = ModelInputDimensions::validate_tensor_shapes(&[1, 64], &[1, 32], &[1, 3]);
        assert_eq!(
            res.unwrap_err(),
            CoreError::InvalidTensorShape {
                tensor: TENSOR_ATTENTION_MASK,
                expected: vec![1, 64],
                actual: vec![1, 32],
            }
        );

        // バッチサイズ不一致
        let res2 = ModelInputDimensions::validate_tensor_shapes(&[2, 64], &[2, 64], &[1, 3]);
        assert_eq!(
            res2.unwrap_err(),
            CoreError::DimensionMismatch {
                tensor: TENSOR_OP_INDICES,
                dimension: "batch_size",
                expected: 2,
                actual: 1,
            }
        );

        // 入力テンソルの次元数(ランク)不正
        let res3 = ModelInputDimensions::validate_tensor_shapes(&[64], &[64], &[1, 3]);
        assert_eq!(
            res3.unwrap_err(),
            CoreError::DimensionMismatch {
                tensor: TENSOR_INPUT_IDS,
                dimension: "rank",
                expected: 2,
                actual: 1,
            }
        );

        // op_indices の次元数(ランク)不正
        let res4 = ModelInputDimensions::validate_tensor_shapes(&[1, 64], &[1, 64], &[1, 3, 2]);
        assert_eq!(
            res4.unwrap_err(),
            CoreError::DimensionMismatch {
                tensor: TENSOR_OP_INDICES,
                dimension: "rank",
                expected: 2,
                actual: 3,
            }
        );

        // logits の次元数(ランク)不正
        let dims = ModelInputDimensions::new(1, 64, 3).unwrap();
        let res5 = dims.validate_output_shape(&[1, 3, 2]);
        assert_eq!(
            res5.unwrap_err(),
            CoreError::DimensionMismatch {
                tensor: TENSOR_LOGITS,
                dimension: "rank",
                expected: 2,
                actual: 3,
            }
        );
    }

    /// 旧構成の入力テンソル名一覧。
    const V1_INPUTS: [&str; 3] = ["input_ids", "attention_mask", "op_indices"];

    /// 質問の型の入力を持つ構成の入力テンソル名一覧。
    const V2_INPUTS: [&str; 4] = ["input_ids", "attention_mask", "op_indices", "question_type"];

    #[test]
    fn test_detect_contract_version_v1_without_declaration_and_question_type() {
        assert_eq!(
            ContractVersion::detect(&V1_INPUTS, None),
            Ok(ContractVersion::V1)
        );
    }

    #[test]
    fn test_detect_contract_version_v2_accepts_any_minor_version() {
        for declared in ["2.0", "2.1", "2.12"] {
            assert_eq!(
                ContractVersion::detect(&V2_INPUTS, Some(declared)),
                Ok(ContractVersion::V2),
                "版 `{declared}` の判定が不一致。"
            );
        }
    }

    /// 分離構成の質問側モデルは入力名が異なるため、判定は `question_type` の有無だけに依存する。
    #[test]
    fn test_detect_contract_version_depends_only_on_question_type_input() {
        let query_inputs = [
            "state_hidden_states",
            "state_mask",
            "query_ids",
            "query_mask",
            "op_indices",
        ];
        assert_eq!(
            ContractVersion::detect(&query_inputs, None),
            Ok(ContractVersion::V1)
        );

        let mut with_type: Vec<String> = query_inputs.iter().map(ToString::to_string).collect();
        with_type.push("question_type".to_string());
        assert_eq!(
            ContractVersion::detect(&with_type, Some("2.0")),
            Ok(ContractVersion::V2)
        );
    }

    #[test]
    fn test_detect_contract_version_rejects_unsupported_declaration() {
        let declarations = [
            "",
            "1.0",
            "3.0",
            "20.0",
            "02.0",
            "2",
            "2.",
            "2.x",
            "2.0.1",
            "2.-1",
            " 2.0",
            "2.0 ",
            "v2.0",
            // 全角の数字は数字とみなさない。
            "2.\u{ff10}",
        ];
        for declared in declarations {
            for inputs in [&V1_INPUTS[..], &V2_INPUTS[..]] {
                assert_eq!(
                    ContractVersion::detect(inputs, Some(declared)),
                    Err(CoreError::UnsupportedContractVersion {
                        declared: declared.to_string(),
                    }),
                    "版 `{declared}` の拒否に失敗。"
                );
            }
        }
    }

    #[test]
    fn test_detect_contract_version_rejects_declared_version_without_question_type() {
        assert_eq!(
            ContractVersion::detect(&V1_INPUTS, Some("2.0")),
            Err(CoreError::ContractMissingQuestionType {
                declared: "2.0".to_string(),
            })
        );
    }

    #[test]
    fn test_detect_contract_version_rejects_question_type_without_declaration() {
        assert_eq!(
            ContractVersion::detect(&V2_INPUTS, None),
            Err(CoreError::ContractMissingVersion)
        );
    }

    #[test]
    fn test_ensure_loadable_rejects_v1_unless_allowed() {
        assert_eq!(
            ContractVersion::V1.ensure_loadable(false),
            Err(CoreError::ContractV1NotAllowed)
        );
        assert_eq!(ContractVersion::V1.ensure_loadable(true), Ok(()));
        assert_eq!(ContractVersion::V2.ensure_loadable(false), Ok(()));
        assert_eq!(ContractVersion::V2.ensure_loadable(true), Ok(()));
    }

    #[test]
    fn test_contract_version_metadata_key_matches_exporter() {
        assert_eq!(METADATA_KEY_CONTRACT_VERSION, "sokuto.contract_version");
    }

    #[test]
    fn test_model_input_dimensions_validation() {
        // バッチサイズ 0 の拒絶
        assert_eq!(
            ModelInputDimensions::new(0, 128, 4).unwrap_err(),
            CoreError::InvalidBatchSize { batch_size: 0 }
        );

        // 系列長 0 の拒絶
        assert_eq!(
            ModelInputDimensions::new(1, 0, 4).unwrap_err(),
            CoreError::InvalidSequenceLength {
                length: 0,
                min: 1,
                max: MAX_SEQUENCE_LENGTH,
            }
        );

        // 系列長超過の拒絶
        assert_eq!(
            ModelInputDimensions::new(1, MAX_SEQUENCE_LENGTH + 1, 4).unwrap_err(),
            CoreError::InvalidSequenceLength {
                length: MAX_SEQUENCE_LENGTH + 1,
                min: 1,
                max: MAX_SEQUENCE_LENGTH,
            }
        );

        // オプション数 0 の拒絶 (Score/Noul等の文脈にも適した専用エラー)
        assert_eq!(
            ModelInputDimensions::new(1, 128, 0).unwrap_err(),
            CoreError::InvalidOptionCount {
                count: 0,
                min: MIN_NUM_OPTIONS,
                max: MAX_NUM_OPTIONS,
            }
        );

        // オプション数上限超過の拒絶
        assert_eq!(
            ModelInputDimensions::new(1, 128, MAX_NUM_OPTIONS + 1).unwrap_err(),
            CoreError::InvalidOptionCount {
                count: MAX_NUM_OPTIONS + 1,
                min: MIN_NUM_OPTIONS,
                max: MAX_NUM_OPTIONS,
            }
        );
    }
}
