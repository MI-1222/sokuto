//! # テスト用の最小 ONNX モデル
//!
//! 入出力テンソル名と `metadata_props` だけを変えた ONNX モデルを、Protocol Buffers の形式で
//! 直接組み立てる。実モデルや外部のツールを使わずに、モデルの読み込み経路を検査するためのもの。
//! `#[path]` で複数のテストから取り込む。

use sokuto_core::contract::model_spec::{
    METADATA_KEY_CONTRACT_VERSION, TENSOR_STATE_HIDDEN_STATES,
};

/// Protocol Buffers の可変長整数を書き込む。
fn write_varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push((value as u8) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

/// 整数のフィールドを書き込む。
fn int_field(out: &mut Vec<u8>, field: u32, value: u64) {
    write_varint(out, u64::from(field) << 3);
    write_varint(out, value);
}

/// バイト列、文字列、入れ子のメッセージのフィールドを書き込む。
fn bytes_field(out: &mut Vec<u8>, field: u32, bytes: &[u8]) {
    write_varint(out, (u64::from(field) << 3) | 2);
    write_varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

/// テンソルの `ValueInfoProto` を、次元名を指定して組み立てる。
fn value_info(name: &str, elem_type: u64, dim_names: &[&str]) -> Vec<u8> {
    let mut shape = Vec::new();
    for dim_name in dim_names {
        let mut dim = Vec::new();
        bytes_field(&mut dim, 2, dim_name.as_bytes());
        bytes_field(&mut shape, 1, &dim);
    }
    let mut tensor = Vec::new();
    int_field(&mut tensor, 1, elem_type);
    bytes_field(&mut tensor, 2, &shape);
    let mut type_proto = Vec::new();
    bytes_field(&mut type_proto, 1, &tensor);

    let mut info = Vec::new();
    bytes_field(&mut info, 1, name.as_bytes());
    bytes_field(&mut info, 2, &type_proto);
    info
}

/// 指定がない場合の出力。`op_indices` を `logits` とする。
const DEFAULT_OUTPUTS: [(&str, &str); 1] = [("logits", "op_indices")];

/// `op_indices` を `float` に変換して `logits` とするだけの ONNX モデルを組み立てる。
///
/// ほかの入力は宣言だけを持つ。入力は `int64` の 2 次元で、`state_hidden_states` だけは `float` の
/// 3 次元とする。`declared_version` を指定した場合は `metadata_props` に版を書く。
pub fn build_model(input_names: &[&str], declared_version: Option<&str>) -> Vec<u8> {
    build_model_with_raw_version(input_names, declared_version.map(str::as_bytes))
}

/// [`build_model`] の版の値を、UTF-8 に限らないバイト列で指定する。
pub fn build_model_with_raw_version(
    input_names: &[&str],
    declared_version: Option<&[u8]>,
) -> Vec<u8> {
    build_model_with_outputs(input_names, declared_version, &DEFAULT_OUTPUTS)
}

/// [`build_model_with_raw_version`] の出力を、出力名と変換元の入力名の組で指定する。
///
/// 出力は指定した順にグラフへ宣言する。各出力は、変換元の `int64` の入力を `float` にした値となる。
pub fn build_model_with_outputs(
    input_names: &[&str],
    declared_version: Option<&[u8]>,
    outputs: &[(&str, &str)],
) -> Vec<u8> {
    const FLOAT: u64 = 1;
    const INT64: u64 = 7;
    const ATTRIBUTE_TYPE_INT: u64 = 2;

    let mut attribute = Vec::new();
    bytes_field(&mut attribute, 1, b"to");
    int_field(&mut attribute, 3, FLOAT);
    int_field(&mut attribute, 20, ATTRIBUTE_TYPE_INT);

    let mut graph = Vec::new();
    for (output_name, source_name) in outputs {
        let mut node = Vec::new();
        bytes_field(&mut node, 1, source_name.as_bytes());
        bytes_field(&mut node, 2, output_name.as_bytes());
        bytes_field(&mut node, 4, b"Cast");
        bytes_field(&mut node, 5, &attribute);
        bytes_field(&mut graph, 1, &node);
    }
    bytes_field(&mut graph, 2, b"contract_test");
    for name in input_names {
        let info = if *name == TENSOR_STATE_HIDDEN_STATES {
            value_info(name, FLOAT, &["batch_size", "state_length", "hidden_size"])
        } else {
            value_info(name, INT64, &["batch_size", "length"])
        };
        bytes_field(&mut graph, 11, &info);
    }
    for (output_name, _) in outputs {
        let info = value_info(output_name, FLOAT, &["batch_size", "num_options"]);
        bytes_field(&mut graph, 12, &info);
    }

    let mut opset = Vec::new();
    int_field(&mut opset, 2, 17);

    let mut model = Vec::new();
    int_field(&mut model, 1, 8);
    bytes_field(&mut model, 7, &graph);
    bytes_field(&mut model, 8, &opset);
    if let Some(version) = declared_version {
        let mut entry = Vec::new();
        bytes_field(&mut entry, 1, METADATA_KEY_CONTRACT_VERSION.as_bytes());
        bytes_field(&mut entry, 2, version);
        bytes_field(&mut model, 14, &entry);
    }
    model
}
