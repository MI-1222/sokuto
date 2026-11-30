//! # テスト用の最小 ONNX モデル
//!
//! 入出力テンソル名と `metadata_props` だけを変えた ONNX モデルを、Protocol Buffers の形式で
//! 直接組み立てる。実モデルや外部のツールを使わずに、モデルの読み込み経路を検査するためのもの。
//! `#[path]` で複数のテストから取り込む。

use sokuto_core::contract::model_spec::{
    METADATA_KEY_CONTRACT_VERSION, TENSOR_QUESTION_TYPE, TENSOR_STATE_HIDDEN_STATES,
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
/// 3 次元、`question_type` だけは `int64` の 1 次元 (`[batch_size]`) とする。
/// `declared_version` を指定した場合は `metadata_props` に版を書く。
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
    const ATTRIBUTE_TYPE_INT: u64 = 2;

    let mut attribute = Vec::new();
    bytes_field(&mut attribute, 1, b"to");
    int_field(&mut attribute, 3, FLOAT);
    int_field(&mut attribute, 20, ATTRIBUTE_TYPE_INT);

    let mut nodes = Vec::new();
    for (output_name, source_name) in outputs {
        let mut node = Vec::new();
        bytes_field(&mut node, 1, source_name.as_bytes());
        bytes_field(&mut node, 2, output_name.as_bytes());
        bytes_field(&mut node, 4, b"Cast");
        bytes_field(&mut node, 5, &attribute);
        nodes.push(node);
    }
    let output_names: Vec<&str> = outputs.iter().map(|(name, _)| *name).collect();
    assemble_model(input_names, declared_version, &nodes, &output_names)
}

/// `logits` を、`op_indices` の各行にその行の `question_type` の値を足した値とするモデルを組み立てる。
///
/// 入力は `input_ids`、`attention_mask`、`op_indices`、`question_type` の 4 つで、
/// `logits[b][k] = op_indices[b][k] + question_type[b]` となる。行ごとに渡した型の番号を、
/// 出力から読み取れる。`declared_version` を指定した場合は `metadata_props` に版を書く。
// このファイルを取り込む `sokuto-server` の `contract_startup` は推論しないため、使わない。
#[allow(dead_code)]
pub fn build_typed_model(declared_version: Option<&str>) -> Vec<u8> {
    const FLOAT: u64 = 1;
    const ATTRIBUTE_TYPE_INT: u64 = 2;

    // 行ごとの加算は、`[batch_size]` の型を末尾の軸に合わせるため、転置してから行う。
    let mut transpose_options = Vec::new();
    bytes_field(&mut transpose_options, 1, b"op_indices");
    bytes_field(&mut transpose_options, 2, b"options_by_batch");
    bytes_field(&mut transpose_options, 4, b"Transpose");

    let mut add_type = Vec::new();
    bytes_field(&mut add_type, 1, b"options_by_batch");
    bytes_field(&mut add_type, 1, TENSOR_QUESTION_TYPE.as_bytes());
    bytes_field(&mut add_type, 2, b"typed_by_batch");
    bytes_field(&mut add_type, 4, b"Add");

    let mut transpose_back = Vec::new();
    bytes_field(&mut transpose_back, 1, b"typed_by_batch");
    bytes_field(&mut transpose_back, 2, b"typed_options");
    bytes_field(&mut transpose_back, 4, b"Transpose");

    let mut attribute = Vec::new();
    bytes_field(&mut attribute, 1, b"to");
    int_field(&mut attribute, 3, FLOAT);
    int_field(&mut attribute, 20, ATTRIBUTE_TYPE_INT);
    let mut cast = Vec::new();
    bytes_field(&mut cast, 1, b"typed_options");
    bytes_field(&mut cast, 2, b"logits");
    bytes_field(&mut cast, 4, b"Cast");
    bytes_field(&mut cast, 5, &attribute);

    assemble_model(
        &[
            "input_ids",
            "attention_mask",
            "op_indices",
            TENSOR_QUESTION_TYPE,
        ],
        declared_version.map(str::as_bytes),
        &[transpose_options, add_type, transpose_back, cast],
        &["logits"],
    )
}

/// `logits` を、`op_indices` の各行にその行の `question_type + 1` を掛けた値とするモデルを組み立てる。
///
/// `logits[b][k] = op_indices[b][k] * (question_type[b] + 1)` となる。[`build_typed_model`] の加算と違い、
/// 型が変わると候補の間の差も変わるため、softmax の後の確率からも型の取り違えを検出できる。
/// `input_names` には `op_indices` と `question_type` を含める。ほかの入力は宣言だけを持つため、
/// 単一モデルと分離構成の質問側モデルの両方を組み立てられる。
// このファイルを取り込む `sokuto-server` の `contract_startup` は推論しないため、使わない。
#[allow(dead_code)]
pub fn build_type_scaled_model(input_names: &[&str], declared_version: Option<&str>) -> Vec<u8> {
    const FLOAT: u64 = 1;
    const ATTRIBUTE_TYPE_INT: u64 = 2;

    // 行ごとの演算は、`[batch_size]` の型を末尾の軸に合わせるため、転置してから行う。
    let mut transpose_options = Vec::new();
    bytes_field(&mut transpose_options, 1, b"op_indices");
    bytes_field(&mut transpose_options, 2, b"options_by_batch");
    bytes_field(&mut transpose_options, 4, b"Transpose");

    let mut multiply_type = Vec::new();
    bytes_field(&mut multiply_type, 1, b"options_by_batch");
    bytes_field(&mut multiply_type, 1, TENSOR_QUESTION_TYPE.as_bytes());
    bytes_field(&mut multiply_type, 2, b"multiplied_by_batch");
    bytes_field(&mut multiply_type, 4, b"Mul");

    // `x * t + x` とすることで、定数を持たずに `x * (t + 1)` にする。
    let mut add_options = Vec::new();
    bytes_field(&mut add_options, 1, b"multiplied_by_batch");
    bytes_field(&mut add_options, 1, b"options_by_batch");
    bytes_field(&mut add_options, 2, b"scaled_by_batch");
    bytes_field(&mut add_options, 4, b"Add");

    let mut transpose_back = Vec::new();
    bytes_field(&mut transpose_back, 1, b"scaled_by_batch");
    bytes_field(&mut transpose_back, 2, b"scaled_options");
    bytes_field(&mut transpose_back, 4, b"Transpose");

    let mut attribute = Vec::new();
    bytes_field(&mut attribute, 1, b"to");
    int_field(&mut attribute, 3, FLOAT);
    int_field(&mut attribute, 20, ATTRIBUTE_TYPE_INT);
    let mut cast = Vec::new();
    bytes_field(&mut cast, 1, b"scaled_options");
    bytes_field(&mut cast, 2, b"logits");
    bytes_field(&mut cast, 4, b"Cast");
    bytes_field(&mut cast, 5, &attribute);

    assemble_model(
        input_names,
        declared_version.map(str::as_bytes),
        &[
            transpose_options,
            multiply_type,
            add_options,
            transpose_back,
            cast,
        ],
        &["logits"],
    )
}

/// `logits` が、1 回の実行に渡したバッチの行数で変わるモデルを組み立てる。
///
/// 行数を `N` として、`logits[b][k] = op_indices[b][k] * (question_type[b] + N)` となる。
/// 各行が何行の実行に入ったかを、出力から読み取れる。実行の回数は読み取れない。
/// 行数は候補の間の差を変えるため、softmax の後の確率にも現れる。
/// `input_names` の扱いは [`build_type_scaled_model`] と同じである。
// このファイルを取り込むほかのテストは、実行のまとまりを調べないため、使わない。
#[allow(dead_code)]
pub fn build_batch_counting_model(input_names: &[&str], declared_version: Option<&str>) -> Vec<u8> {
    const FLOAT: u64 = 1;
    const ATTRIBUTE_TYPE_INT: u64 = 2;

    let plain_node = |inputs: &[&str], output: &str, op_type: &str| {
        let mut node = Vec::new();
        for input in inputs {
            bytes_field(&mut node, 1, input.as_bytes());
        }
        bytes_field(&mut node, 2, output.as_bytes());
        bytes_field(&mut node, 4, op_type.as_bytes());
        node
    };

    let mut attribute = Vec::new();
    bytes_field(&mut attribute, 1, b"to");
    int_field(&mut attribute, 3, FLOAT);
    int_field(&mut attribute, 20, ATTRIBUTE_TYPE_INT);
    let mut cast = plain_node(&["scaled_options"], "logits", "Cast");
    bytes_field(&mut cast, 5, &attribute);

    assemble_model(
        input_names,
        declared_version.map(str::as_bytes),
        &[
            // 行ごとの演算は、`[batch_size]` の型を末尾の軸に合わせるため、転置してから行う。
            plain_node(&["op_indices"], "options_by_batch", "Transpose"),
            // `question_type` の要素数は、バッチの行数に等しい。
            plain_node(&[TENSOR_QUESTION_TYPE], "row_count", "Size"),
            plain_node(
                &[TENSOR_QUESTION_TYPE, "row_count"],
                "scale_by_batch",
                "Add",
            ),
            plain_node(
                &["options_by_batch", "scale_by_batch"],
                "scaled_by_batch",
                "Mul",
            ),
            plain_node(&["scaled_by_batch"], "scaled_options", "Transpose"),
            cast,
        ],
        &["logits"],
    )
}

/// `logits` を、`op_indices` の各値を `modulus` で割った余りとするモデルを組み立てる。
///
/// 後ろの候補のロジットが大きいとは限らないため、ロジットの順序を変える処理を検出できる。
/// `input_names` には `op_indices` を含める。ほかの入力は宣言だけを持つ。
// このファイルを取り込むほかのテストは、ロジットの順序を調べないため、使わない。
#[allow(dead_code)]
pub fn build_remainder_model(
    input_names: &[&str],
    declared_version: Option<&str>,
    modulus: u64,
) -> Vec<u8> {
    const FLOAT: u64 = 1;
    const ATTRIBUTE_TYPE_INT: u64 = 2;

    let int_attribute = |name: &[u8], value: u64| {
        let mut attribute = Vec::new();
        bytes_field(&mut attribute, 1, name);
        int_field(&mut attribute, 3, value);
        int_field(&mut attribute, 20, ATTRIBUTE_TYPE_INT);
        attribute
    };

    let mut constant = Vec::new();
    bytes_field(&mut constant, 2, b"modulus");
    bytes_field(&mut constant, 4, b"Constant");
    bytes_field(&mut constant, 5, &int_attribute(b"value_int", modulus));

    let mut remainder = Vec::new();
    bytes_field(&mut remainder, 1, b"op_indices");
    bytes_field(&mut remainder, 1, b"modulus");
    bytes_field(&mut remainder, 2, b"remainders");
    bytes_field(&mut remainder, 4, b"Mod");

    let mut cast = Vec::new();
    bytes_field(&mut cast, 1, b"remainders");
    bytes_field(&mut cast, 2, b"logits");
    bytes_field(&mut cast, 4, b"Cast");
    bytes_field(&mut cast, 5, &int_attribute(b"to", FLOAT));

    assemble_model(
        input_names,
        declared_version.map(str::as_bytes),
        &[constant, remainder, cast],
        &["logits"],
    )
}

/// `logits` を、`op_indices` の各値に系列長を掛けた値とするモデルを組み立てる。
///
/// 系列長は、`sequence_input` で指定した 2 次元の入力の、2 番目の軸の大きさである。
/// モデルが受け取った系列長を、出力と softmax の後の確率の両方から読み取れる。
/// `input_names` には `op_indices` と `sequence_input` を含める。
// このファイルを取り込むほかのテストは、系列長を調べないため、使わない。
#[allow(dead_code)]
pub fn build_length_scaled_model(
    input_names: &[&str],
    declared_version: Option<&str>,
    sequence_input: &str,
) -> Vec<u8> {
    const FLOAT: u64 = 1;
    const ATTRIBUTE_TYPE_INT: u64 = 2;

    let int_attribute = |name: &[u8], value: u64| {
        let mut attribute = Vec::new();
        bytes_field(&mut attribute, 1, name);
        int_field(&mut attribute, 3, value);
        int_field(&mut attribute, 20, ATTRIBUTE_TYPE_INT);
        attribute
    };

    // `start` を 1 にして、バッチの軸を除いた系列長だけを取り出す。
    let mut shape = Vec::new();
    bytes_field(&mut shape, 1, sequence_input.as_bytes());
    bytes_field(&mut shape, 2, b"sequence_length");
    bytes_field(&mut shape, 4, b"Shape");
    bytes_field(&mut shape, 5, &int_attribute(b"start", 1));

    let mut multiply = Vec::new();
    bytes_field(&mut multiply, 1, b"op_indices");
    bytes_field(&mut multiply, 1, b"sequence_length");
    bytes_field(&mut multiply, 2, b"scaled_options");
    bytes_field(&mut multiply, 4, b"Mul");

    let mut cast = Vec::new();
    bytes_field(&mut cast, 1, b"scaled_options");
    bytes_field(&mut cast, 2, b"logits");
    bytes_field(&mut cast, 4, b"Cast");
    bytes_field(&mut cast, 5, &int_attribute(b"to", FLOAT));

    assemble_model(
        input_names,
        declared_version.map(str::as_bytes),
        &[shape, multiply, cast],
        &["logits"],
    )
}

/// ノードの列と入出力の宣言から、ONNX モデルのバイト列を組み立てる。
///
/// 出力は `float` の `[batch_size, num_options]` として宣言する。
fn assemble_model(
    input_names: &[&str],
    declared_version: Option<&[u8]>,
    nodes: &[Vec<u8>],
    output_names: &[&str],
) -> Vec<u8> {
    const FLOAT: u64 = 1;
    const INT64: u64 = 7;

    let mut graph = Vec::new();
    for node in nodes {
        bytes_field(&mut graph, 1, node);
    }
    bytes_field(&mut graph, 2, b"contract_test");
    for name in input_names {
        let info = if *name == TENSOR_STATE_HIDDEN_STATES {
            value_info(name, FLOAT, &["batch_size", "state_length", "hidden_size"])
        } else if *name == TENSOR_QUESTION_TYPE {
            value_info(name, INT64, &["batch_size"])
        } else {
            value_info(name, INT64, &["batch_size", "length"])
        };
        bytes_field(&mut graph, 11, &info);
    }
    for output_name in output_names {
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
