"""テストで手組みする ONNX のグラフ。

量子化から除外するノードの決定と、量子化のテストが使う。
"""

from collections.abc import Sequence

import numpy as np
import onnx
import onnx.numpy_helper

from contract import (
    TENSOR_INPUT_IDS,
    TENSOR_LOGITS,
    TENSOR_OP_INDICES,
    TENSOR_QUESTION_TYPE,
)

HANDMADE_HIDDEN_SIZE = 8
"""手組みのグラフの隠れ次元。"""


def float_initializer(name: str, *shape: int) -> onnx.TensorProto:
    """乱数の FP32 の初期化子を作る。

    Args:
        name (str): 初期化子の名前。
        *shape (int): 形状。

    Returns:
        onnx.TensorProto: 初期化子。
    """
    values = np.random.RandomState(len(name)).standard_normal(shape)
    return onnx.numpy_helper.from_array(values.astype(np.float32), name)


def single_output_node(
    op_type: str, inputs: list[str], output: str, name: str, **attributes: int
) -> onnx.NodeProto:
    """出力が 1 つのノードを作る。

    Args:
        op_type (str): 演算子の種類。
        inputs (list[str]): 入力のテンソル名。
        output (str): 出力のテンソル名。
        name (str): ノード名。
        **attributes (int): ノードの属性。整数の値だけを受け付ける。

    Returns:
        onnx.NodeProto: 作ったノード。
    """
    node = onnx.helper.make_node(op_type, inputs, [output], name=name)
    node.attribute.extend(
        onnx.helper.make_attribute(key, value) for key, value in attributes.items()
    )
    return node


def contract_graph_model(
    nodes: list[onnx.NodeProto],
    initializers: list[onnx.TensorProto],
    input_names: Sequence[str] = (
        TENSOR_INPUT_IDS,
        TENSOR_OP_INDICES,
        TENSOR_QUESTION_TYPE,
    ),
    output_name: str = TENSOR_LOGITS,
) -> onnx.ModelProto:
    """手組みのノード列を、契約の入出力名を持つモデルにする。

    Args:
        nodes (list[onnx.NodeProto]): トポロジカル順のノード。
        initializers (list[onnx.TensorProto]): 初期化子。
        input_names (Sequence[str]): グラフの入力名。
        output_name (str): グラフの出力名。

    Returns:
        onnx.ModelProto: 組み立てたモデル。
    """
    shapes = {
        TENSOR_INPUT_IDS: ["batch_size", "seq_len"],
        TENSOR_OP_INDICES: ["batch_size", "num_options"],
        TENSOR_QUESTION_TYPE: ["batch_size"],
    }
    inputs = [
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.INT64, shapes[name])
        for name in input_names
    ]
    output = onnx.helper.make_tensor_value_info(
        output_name, onnx.TensorProto.FLOAT, ["batch_size", "num_options"]
    )
    graph = onnx.helper.make_graph(nodes, "test", inputs, [output], initializers)
    model = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 17)]
    )
    model.ir_version = 8
    return model


def two_stage_model(
    head_op: str = "MatMul",
    input_names: Sequence[str] = (
        TENSOR_INPUT_IDS,
        TENSOR_OP_INDICES,
        TENSOR_QUESTION_TYPE,
    ),
    output_name: str = TENSOR_LOGITS,
) -> onnx.ModelProto:
    """バックボーンと、候補と型に依存するヘッドを持つ、実行できる小さなグラフを作る。

    ノード名は、実際の所属と逆にしてある (バックボーンは `/decision_head/`、ヘッドは `/backbone/`)。
    名前で判定すると、結果が逆になる。

    Args:
        head_op (str): 最後の射影の演算 (`MatMul` または `Gemm`)。
        input_names (Sequence[str]): グラフの入力名。
        output_name (str): グラフの出力名。

    Returns:
        onnx.ModelProto: 組み立てたモデル。
    """
    hidden = HANDMADE_HIDDEN_SIZE
    initializers = [
        float_initializer("embed_table", 16, hidden),
        float_initializer("backbone_weight", hidden, hidden),
        float_initializer("backbone_gemm_weight", hidden, hidden),
        float_initializer("film_table", 3, hidden),
        float_initializer("film_weight", hidden, hidden),
        float_initializer("head_weight", hidden, hidden),
        float_initializer("out_weight", hidden, 1),
        onnx.numpy_helper.from_array(np.array([2], dtype=np.int64), "axis_last"),
        onnx.numpy_helper.from_array(np.array([1], dtype=np.int64), "axis_one"),
        onnx.numpy_helper.from_array(
            np.array([1, 1, hidden], dtype=np.int64), "expand_shape"
        ),
        onnx.numpy_helper.from_array(
            np.array([-1, hidden], dtype=np.int64), "flat_shape"
        ),
    ]
    nodes = [
        single_output_node(
            "Gather", ["embed_table", TENSOR_INPUT_IDS], "embedded", "/embed"
        ),
        single_output_node(
            "MatMul",
            ["embedded", "backbone_weight"],
            "h0",
            "/decision_head/backbone_matmul",
        ),
        single_output_node("Shape", ["h0"], "h0_shape", "/h0_shape"),
        single_output_node("Reshape", ["h0", "flat_shape"], "h0_flat", "/h0_flat"),
        single_output_node(
            "Gemm",
            ["h0_flat", "backbone_gemm_weight"],
            "h1_flat",
            "/decision_head/backbone_gemm",
            transB=1,
        ),
        single_output_node("Reshape", ["h1_flat", "h0_shape"], "hidden", "/hidden"),
        single_output_node(
            "Unsqueeze", [TENSOR_OP_INDICES, "axis_last"], "op_3d", "/op_3d"
        ),
        single_output_node(
            "Expand", ["op_3d", "expand_shape"], "op_expanded", "/op_expanded"
        ),
        single_output_node(
            "GatherElements",
            ["hidden", "op_expanded"],
            "candidates",
            "/backbone/gather",
            axis=1,
        ),
        single_output_node(
            "Gather", ["film_table", TENSOR_QUESTION_TYPE], "film", "/backbone/film"
        ),
        single_output_node(
            "MatMul", ["film", "film_weight"], "gamma", "/backbone/film_matmul"
        ),
        single_output_node("Unsqueeze", ["gamma", "axis_one"], "gamma_3d", "/gamma_3d"),
        single_output_node(
            "Mul", ["candidates", "gamma_3d"], "modulated", "/modulated"
        ),
        single_output_node(
            "MatMul",
            ["modulated", "head_weight"],
            "projected",
            "/backbone/head_matmul",
        ),
    ]
    if head_op == "Gemm":
        nodes += [
            single_output_node("Reshape", ["projected", "flat_shape"], "flat", "/flat"),
            single_output_node(
                "Gemm", ["flat", "out_weight"], "scores", "/backbone/head_out"
            ),
            single_output_node("Shape", [TENSOR_OP_INDICES], "op_shape", "/op_shape"),
            single_output_node(
                "Reshape", ["scores", "op_shape"], output_name, "/logits"
            ),
        ]
    else:
        nodes += [
            single_output_node(
                "MatMul", ["projected", "out_weight"], "scores", "/backbone/head_out"
            ),
            single_output_node(
                "Squeeze", ["scores", "axis_last"], output_name, "/logits"
            ),
        ]
    return contract_graph_model(nodes, initializers, input_names, output_name)


def constant_weight_matmul_names(model_proto: onnx.ModelProto, prefix: str) -> set[str]:
    """名前が接頭辞で始まり、重みが定数の MatMul の名前を返す。

    Args:
        model_proto (onnx.ModelProto): 調べるモデル。
        prefix (str): ノード名の接頭辞。

    Returns:
        set[str]: 第 2 入力が初期化子である MatMul のノード名。
    """
    initializers = {init.name for init in model_proto.graph.initializer}
    return {
        n.name
        for n in model_proto.graph.node
        if n.op_type == "MatMul"
        and n.name.startswith(prefix)
        and n.input[1] in initializers
    }
