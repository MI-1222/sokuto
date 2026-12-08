//! # 系列長のパディングモジュール
//!
//! ## Overview
//!
//! モデルに渡す系列長を 4 の倍数にそろえる。
//! 動的 INT8 量子化のモデルは、系列長を割った余りの行に本物のトークンが入るかどうかでロジットが変わる。
//! そろえない場合、同じ質問でも、単独の推論と長さの違う質問を束ねた推論とで値がずれる。
//! 倍数の 4 は Apple M4 Pro の CPU の実測にもとづく値で、この CPU では、そろえた後の差が 0 になる。
//! x86 では、4 の倍数にそろえても、パディングの量しだいで動的 INT8 のロジットが変わった。
//! 測定は、エクスポートの検査に使う小さなモデルで、足すパディングの量を変えて比べたものである。
//! 最大差は、コンテナのエミュレーションで約 9e-2、GitHub Actions の実機で約 1.5e-2〜4.8e-1 だった。
//! 単一推論とバッチ推論の差を、配布モデルで x86 に対して測ってはいない。
//!
//! ## Scope
//!
//! 単一モデルの入力と、分離構成の質問側の入力にだけ足す。
//! 分離構成の State 側には足さない。
//! State のエンコードは常に 1 行で実行し、質問側には同じ系列を行ごとに複製して渡すため、
//! 1 行あたりの系列長はバッチの組み方で変わらない。
//! 実測でも、State 側をそろえるかどうかは、バッチ間のずれを変えなかった。

use std::borrow::Cow;

/// モデルに渡す系列長の単位。系列長はこの倍数に切り上げる。
const SEQUENCE_LENGTH_MULTIPLE: usize = 4;

/// 系列長をそろえるために足すトークンの ID (ModernBERT-ja の `<pad>`)。
///
/// 足した位置は `attention_mask` を 0 にするため、判定には使われない。
const PADDING_TOKEN_ID: i64 = 3;

/// 系列長をそろえた後の入力。
#[derive(Debug)]
pub struct PaddedSequences<'a> {
    /// 平坦化したトークン ID 列 (`[batch_size * sequence_length]`)。
    pub input_ids: Cow<'a, [i64]>,
    /// 平坦化したアテンションマスク列 (`[batch_size * sequence_length]`)。
    pub attention_mask: Cow<'a, [i64]>,
    /// そろえた後の系列長。
    pub sequence_length: usize,
}

/// 各行の末尾にパディングを足し、系列長を 4 の倍数にそろえる。
///
/// 足した位置のトークン ID は 3 (ModernBERT-ja の `<pad>`)、アテンションマスクは 0 とする。
/// 元の値は、行ごとに先頭から同じ並びで残る。
/// 系列長が既に倍数の場合は、入力を複製せずに借用する。
///
/// # Arguments
/// - `input_ids`: 平坦化したトークン ID 列 (`[batch_size * sequence_length]`)。
/// - `attention_mask`: 平坦化したアテンションマスク列 (`[batch_size * sequence_length]`)。
/// - `sequence_length`: 入力の系列長。2 つの列が同じ長さで、系列長の整数倍であることは、呼び出し側が検査する。
///   合わない入力をリリースビルドで渡すと、端数の値が落ちることがある。
///
/// # Returns
/// そろえた後の入力。行が無い場合に切り上げた系列長が `usize` を超えるときは、系列長を変えない。
///
/// # Panics
/// デバッグビルドで、2 つの列の長さが違う場合と、列の長さが `sequence_length` の整数倍でない場合。
pub fn pad_sequences<'a>(
    input_ids: &'a [i64],
    attention_mask: &'a [i64],
    sequence_length: usize,
) -> PaddedSequences<'a> {
    debug_assert_eq!(
        input_ids.len(),
        attention_mask.len(),
        "トークン列とマスクの長さが一致しません。"
    );
    debug_assert!(
        input_ids.len().is_multiple_of(sequence_length),
        "列の長さが系列長の整数倍ではありません。"
    );

    let padded_length = sequence_length
        .checked_next_multiple_of(SEQUENCE_LENGTH_MULTIPLE)
        .unwrap_or(sequence_length);

    if padded_length == sequence_length {
        return PaddedSequences {
            input_ids: Cow::Borrowed(input_ids),
            attention_mask: Cow::Borrowed(attention_mask),
            sequence_length,
        };
    }

    PaddedSequences {
        input_ids: Cow::Owned(pad_rows(
            input_ids,
            sequence_length,
            padded_length,
            PADDING_TOKEN_ID,
        )),
        attention_mask: Cow::Owned(pad_rows(attention_mask, sequence_length, padded_length, 0)),
        sequence_length: padded_length,
    }
}

/// 平坦化した各行の末尾を `fill` で埋め、行の長さを `padded_length` にする。
///
/// `row_length` は 1 以上で、`padded_length` 以下とする。
fn pad_rows(rows: &[i64], row_length: usize, padded_length: usize, fill: i64) -> Vec<i64> {
    // 行が無い場合の `padded_length` は任意に大きくなりうるため、行数から容量を求める。
    let mut padded = Vec::with_capacity((rows.len() / row_length) * padded_length);
    for row in rows.chunks_exact(row_length) {
        padded.extend_from_slice(row);
        padded.extend(std::iter::repeat_n(fill, padded_length - row_length));
    }
    padded
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 系列長は、切り上げて 4 の倍数にする。
    #[test]
    fn test_pad_sequences_rounds_length_up_to_multiple() {
        let cases = [
            (1, 4),
            (2, 4),
            (3, 4),
            (4, 4),
            (5, 8),
            (7, 8),
            (8, 8),
            (9, 12),
            (8189, 8192),
            (8192, 8192),
        ];
        for (length, expected) in cases {
            let input_ids = vec![10i64; length];
            let attention_mask = vec![1i64; length];

            let padded = pad_sequences(&input_ids, &attention_mask, length);

            assert_eq!(
                padded.sequence_length, expected,
                "系列長 {length} の切り上げに失敗。"
            );
            assert_eq!(
                padded.input_ids.len(),
                expected,
                "系列長 {length} のトークン列の長さの確認に失敗。"
            );
            assert_eq!(
                padded.attention_mask.len(),
                expected,
                "系列長 {length} のマスクの長さの確認に失敗。"
            );
        }
    }

    /// 足した位置は `<pad>` とマスク 0 になり、元の値は行ごとに残る。
    #[test]
    fn test_pad_sequences_appends_padding_to_each_row() {
        let input_ids = [11, 12, 13, 14, 15, 21, 22, 23, 24, 25];
        let attention_mask = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0];

        let padded = pad_sequences(&input_ids, &attention_mask, 5);

        assert_eq!(padded.sequence_length, 8);
        assert_eq!(
            padded.input_ids.as_ref(),
            [11, 12, 13, 14, 15, 3, 3, 3, 21, 22, 23, 24, 25, 3, 3, 3]
        );
        assert_eq!(
            padded.attention_mask.as_ref(),
            [1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
        );
    }

    /// 系列長が既に倍数の場合は、入力を複製しない。
    #[test]
    fn test_pad_sequences_borrows_aligned_input() {
        let input_ids = [11, 12, 13, 14, 21, 22, 23, 24];
        let attention_mask = [1, 1, 1, 1, 1, 1, 0, 0];

        let padded = pad_sequences(&input_ids, &attention_mask, 4);

        assert_eq!(padded.sequence_length, 4);
        assert!(
            matches!(padded.input_ids, Cow::Borrowed(ids) if std::ptr::eq(ids, input_ids.as_slice())),
            "トークン列の借用に失敗。"
        );
        assert!(
            matches!(padded.attention_mask, Cow::Borrowed(mask) if std::ptr::eq(mask, attention_mask.as_slice())),
            "マスクの借用に失敗。"
        );
    }

    /// 列の長さが系列長の整数倍でない入力は、デバッグビルドで拒否する。
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "列の長さが系列長の整数倍ではありません。")]
    fn test_pad_sequences_rejects_partial_row() {
        pad_sequences(&[11, 12, 13, 14, 15, 16], &[1; 6], 5);
    }

    /// 2 つの列の長さが違う入力は、デバッグビルドで拒否する。
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "トークン列とマスクの長さが一致しません。")]
    fn test_pad_sequences_rejects_mask_length_mismatch() {
        pad_sequences(&[11, 12, 13, 14, 15], &[1; 4], 5);
    }

    /// 系列長が 0 の場合や行が無い場合も、パニックせずに空の列を返す。
    #[test]
    fn test_pad_sequences_accepts_empty_input() {
        let cases = [(0, 0), (5, 8), (usize::MAX, usize::MAX)];
        for (length, expected) in cases {
            let padded = pad_sequences(&[], &[], length);

            assert_eq!(
                padded.sequence_length, expected,
                "行の無い系列長 {length} の扱いに失敗。"
            );
            assert!(padded.input_ids.is_empty());
            assert!(padded.attention_mask.is_empty());
        }
    }
}
