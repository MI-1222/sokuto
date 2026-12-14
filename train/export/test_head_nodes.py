"""量子化から除外するノードの決定 (`export/head_nodes.py`) のテスト。

手組みの小さなグラフと、エクスポートした軽量モデルのグラフで、
ノード名ではなく接続と初期化子の名前から決定ヘッドの演算を選ぶことを確かめる。
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnx
import onnx.numpy_helper
import pytest
from transformers import PreTrainedTokenizerFast

from contract import (
    TENSOR_INPUT_IDS,
    TENSOR_LOGITS,
    TENSOR_OP_INDICES,
    TENSOR_QUESTION_TYPE,
)
from export.exporter import export_onnx_model
from export.head_nodes import find_nodes_to_exclude
from models.decision_head import JevDecisionModel
from testing.onnx_graphs import (
    constant_weight_matmul_names,
    contract_graph_model,
    float_initializer,
    single_output_node,
    two_stage_model,
)


def test_find_nodes_to_exclude_follows_graph_connectivity_not_names() -> None:
    """ノード名に依存せず、候補と型の入力から `logits` までのノードを除外することを検証する。"""
    model = two_stage_model()
    onnx.checker.check_model(model)

    assert find_nodes_to_exclude(model) == sorted(
        [
            "/op_3d",
            "/op_expanded",
            "/backbone/gather",
            "/backbone/film",
            "/backbone/film_matmul",
            "/gamma_3d",
            "/modulated",
            "/backbone/head_matmul",
            "/backbone/head_out",
            "/logits",
        ]
    )


def test_find_nodes_to_exclude_treats_question_type_branch_as_head() -> None:
    """候補の位置に依存しなくても、型の番号に依存する演算は除外することを検証する。"""
    nodes = [
        single_output_node("Gather", ["table", TENSOR_QUESTION_TYPE], "film", "film"),
        single_output_node("MatMul", ["film", "film_weight"], "gamma", "film_matmul"),
        single_output_node("Cast", [TENSOR_OP_INDICES], "positions", "positions", to=1),
        single_output_node("Mul", ["positions", "gamma"], TENSOR_LOGITS, "combine"),
    ]
    model = contract_graph_model(
        nodes,
        [float_initializer("table", 3, 4), float_initializer("film_weight", 4, 4)],
    )

    assert "film_matmul" in find_nodes_to_exclude(model)


@pytest.mark.parametrize("shape_op", ["Shape", "Size"])
@pytest.mark.parametrize("source", [TENSOR_OP_INDICES, TENSOR_QUESTION_TYPE])
def test_find_nodes_to_exclude_ignores_dependency_on_input_shape(
    shape_op: str, source: str
) -> None:
    """候補や型の入力の形だけを読むバックボーンの演算は、除外しないことを検証する。

    エクスポートの方式によっては、バックボーンの形状計算が、バッチサイズを
    `op_indices` や `question_type` の形から求める。
    """
    nodes = [
        single_output_node(shape_op, [source], "size", "size"),
        single_output_node("Cast", ["size"], "size_float", "size_float", to=1),
        single_output_node(
            "MatMul",
            ["onnx::MatMul_1", "onnx::MatMul_2"],
            "embedded",
            "embed_matmul",
        ),
        single_output_node("Mul", ["embedded", "size_float"], "scaled", "scale"),
        single_output_node(
            "MatMul",
            ["scaled", "onnx::MatMul_3"],
            "hidden",
            "backbone_matmul",
        ),
        single_output_node("Cast", [TENSOR_OP_INDICES], "positions", "positions", to=1),
        single_output_node("Add", ["hidden", "positions"], TENSOR_LOGITS, "combine"),
    ]
    model = contract_graph_model(
        nodes,
        [
            float_initializer("onnx::MatMul_1", 1, 4),
            float_initializer("onnx::MatMul_2", 4, 4),
            float_initializer("onnx::MatMul_3", 4, 4),
        ],
    )

    assert find_nodes_to_exclude(model) == ["combine", "positions"]


def test_find_nodes_to_exclude_ignores_branch_that_does_not_reach_logits() -> None:
    """候補の位置に依存しても、`logits` に寄与しない演算は除外しないことを検証する。"""
    nodes = [
        single_output_node("Cast", [TENSOR_OP_INDICES], "positions", "positions", to=1),
        single_output_node(
            "MatMul", ["positions", "side_weight"], "side", "side_matmul"
        ),
        single_output_node("Identity", ["positions"], TENSOR_LOGITS, "main"),
    ]
    model = contract_graph_model(nodes, [float_initializer("side_weight", 2, 2)])

    assert find_nodes_to_exclude(model) == ["main", "positions"]


@pytest.mark.parametrize(
    ("head_initializer", "expected"),
    [
        # 線形層のバイアスは、加算する相手の MatMul も除外する。
        (
            "decision_head.proj.bias",
            ["combine", "head_add", "positions", "upstream_matmul"],
        ),
        # バイアス以外の重みは、直接読むノードだけを除外する。
        ("decision_head.offset", ["combine", "head_add", "positions"]),
        # ヘッドの接頭辞を持たない初期化子は、判定に使わない。
        ("backbone.proj.bias", ["combine", "positions"]),
    ],
    ids=["head_bias", "head_weight", "backbone_bias"],
)
@pytest.mark.parametrize("bias_first", [False, True], ids=["matmul_add", "add_matmul"])
def test_find_nodes_to_exclude_uses_head_initializer_names(
    head_initializer: str, expected: list[str], bias_first: bool
) -> None:
    """候補にも型にも依存しない演算を、ヘッドの初期化子の名前で除外することを検証する。"""
    add_inputs = ["projected", head_initializer]
    if bias_first:
        add_inputs.reverse()
    nodes = [
        single_output_node(
            "MatMul",
            ["onnx::MatMul_1", "onnx::MatMul_2"],
            "projected",
            "upstream_matmul",
        ),
        single_output_node("Add", add_inputs, "biased", "head_add"),
        single_output_node("Cast", [TENSOR_OP_INDICES], "positions", "positions", to=1),
        single_output_node("Add", ["positions", "biased"], TENSOR_LOGITS, "combine"),
    ]
    model = contract_graph_model(
        nodes,
        [
            float_initializer("onnx::MatMul_1", 1, 4),
            float_initializer("onnx::MatMul_2", 4, 4),
            float_initializer(head_initializer, 4),
        ],
    )

    assert find_nodes_to_exclude(model) == expected


@pytest.mark.parametrize(
    ("consumer", "expected"),
    [
        # Add 以外の演算がバイアスを読んでも、値を渡す MatMul は除外しない。
        (
            single_output_node(
                "LayerNormalization",
                ["activated", "norm_weight", "decision_head.norm.bias"],
                "normalized",
                "head_consumer",
            ),
            ["combine", "head_consumer", "positions"],
        ),
        # バイアスの加算でも、値を渡すのが MatMul でなければ、そのノードは除外しない。
        (
            single_output_node(
                "Add",
                ["activated", "decision_head.norm.bias"],
                "normalized",
                "head_consumer",
            ),
            ["combine", "head_consumer", "positions"],
        ),
    ],
    ids=["bias_read_by_layer_norm", "bias_added_to_activation"],
)
def test_find_nodes_to_exclude_follows_only_linear_layer_bias(
    consumer: onnx.NodeProto, expected: list[str]
) -> None:
    """初期化子の名前による判定が、線形層の形 (MatMul とバイアスの Add) だけをさかのぼることを検証する。"""
    producer_op = "MatMul" if consumer.op_type == "LayerNormalization" else "Relu"
    producer_inputs = ["onnx::MatMul_1"]
    if producer_op == "MatMul":
        producer_inputs.append("onnx::MatMul_2")
    nodes = [
        single_output_node(producer_op, producer_inputs, "activated", "upstream"),
        consumer,
        single_output_node("Cast", [TENSOR_OP_INDICES], "positions", "positions", to=1),
        single_output_node(
            "Add", ["positions", "normalized"], TENSOR_LOGITS, "combine"
        ),
    ]
    model = contract_graph_model(
        nodes,
        [
            float_initializer("onnx::MatMul_1", 1, 4),
            float_initializer("onnx::MatMul_2", 4, 4),
            float_initializer("norm_weight", 4),
            float_initializer("decision_head.norm.bias", 4),
        ],
    )

    assert find_nodes_to_exclude(model) == expected


def test_find_nodes_to_exclude_on_graph_without_question_type() -> None:
    """`question_type` の入力が無い旧契約のグラフでも、候補に依存するノードだけを除外することを検証する。"""
    nodes = [
        single_output_node(
            "MatMul",
            ["onnx::MatMul_1", "onnx::MatMul_2"],
            "hidden",
            "backbone_matmul",
        ),
        single_output_node("Cast", [TENSOR_OP_INDICES], "positions", "positions", to=1),
        single_output_node("Mul", ["hidden", "positions"], "scaled", "scale"),
        single_output_node(
            "MatMul", ["scaled", "onnx::MatMul_3"], TENSOR_LOGITS, "head_matmul"
        ),
    ]
    model = contract_graph_model(
        nodes,
        [
            float_initializer("onnx::MatMul_1", 1, 2),
            float_initializer("onnx::MatMul_2", 2, 2),
            float_initializer("onnx::MatMul_3", 2, 2),
        ],
        input_names=(TENSOR_INPUT_IDS, TENSOR_OP_INDICES),
    )

    assert find_nodes_to_exclude(model) == ["head_matmul", "positions", "scale"]


def test_find_nodes_to_exclude_ignores_omitted_optional_tensors() -> None:
    """省略した任意の入出力 (空文字の名前) を、ノードどうしの接続とみなさないことを検証する。

    ヘッドの Dropout が使わないマスクを空文字で出力し、バックボーンの Clip が省略した
    上限を空文字で受け取っても、Clip とその上流は除外しない。
    """
    nodes = [
        single_output_node("Cast", [TENSOR_OP_INDICES], "positions", "positions", to=1),
        onnx.helper.make_node(
            "Dropout", ["positions"], ["dropped", ""], name="head_dropout"
        ),
        single_output_node(
            "MatMul",
            ["onnx::MatMul_1", "onnx::MatMul_2"],
            "hidden",
            "backbone_matmul",
        ),
        single_output_node(
            "Clip", ["hidden", "clip_min", ""], "clipped", "backbone_clip"
        ),
        single_output_node("Add", ["dropped", "clipped"], TENSOR_LOGITS, "combine"),
    ]
    model = contract_graph_model(
        nodes,
        [
            float_initializer("onnx::MatMul_1", 1, 2),
            float_initializer("onnx::MatMul_2", 2, 2),
            onnx.numpy_helper.from_array(np.array(0.0, dtype=np.float32), "clip_min"),
        ],
    )
    onnx.checker.check_model(model)

    assert find_nodes_to_exclude(model) == ["combine", "head_dropout", "positions"]


def test_find_nodes_to_exclude_ignores_omitted_output_of_unused_branch() -> None:
    """`logits` に寄与しないノードが空文字の出力を持っても、寄与するとみなさないことを検証する。

    バックボーンの Clip が省略した上限 (空文字) から上流をたどっても、
    使われない Dropout には届かない。
    """
    nodes = [
        single_output_node("Cast", [TENSOR_OP_INDICES], "positions", "positions", to=1),
        onnx.helper.make_node(
            "Dropout", ["positions"], ["unused", ""], name="side_dropout"
        ),
        single_output_node(
            "MatMul",
            ["onnx::MatMul_1", "onnx::MatMul_2"],
            "hidden",
            "backbone_matmul",
        ),
        single_output_node(
            "Clip", ["hidden", "clip_min", ""], "clipped", "backbone_clip"
        ),
        single_output_node("Add", ["positions", "clipped"], TENSOR_LOGITS, "combine"),
    ]
    model = contract_graph_model(
        nodes,
        [
            float_initializer("onnx::MatMul_1", 1, 2),
            float_initializer("onnx::MatMul_2", 2, 2),
            onnx.numpy_helper.from_array(np.array(0.0, dtype=np.float32), "clip_min"),
        ],
    )
    onnx.checker.check_model(model)

    assert find_nodes_to_exclude(model) == ["combine", "positions"]


def _drop_op_indices_input() -> onnx.ModelProto:
    model = two_stage_model()
    del model.graph.input[1]
    return model


def _unnamed_node() -> onnx.ModelProto:
    model = two_stage_model()
    model.graph.node[1].name = ""
    return model


def _duplicated_node_name() -> onnx.ModelProto:
    model = two_stage_model()
    model.graph.node[1].name = "/backbone/head_matmul"
    return model


def _logits_independent_of_op_indices() -> onnx.ModelProto:
    nodes = [
        single_output_node("Cast", [TENSOR_INPUT_IDS], TENSOR_LOGITS, "cast", to=1)
    ]
    return contract_graph_model(nodes, [])


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (_drop_op_indices_input, "グラフの入力に 'op_indices' がありません"),
        (
            lambda: two_stage_model(output_name="scores_out"),
            "グラフの出力に 'logits' がありません",
        ),
        (_logits_independent_of_op_indices, "'op_indices' に依存しません"),
        (_unnamed_node, "名前の無いノード"),
        (_duplicated_node_name, "名前が重複"),
    ],
    ids=[
        "no_op_indices",
        "no_logits",
        "logits_independent",
        "unnamed_node",
        "duplicated_name",
    ],
)
def test_find_nodes_to_exclude_rejects_undecidable_graph(
    build: Callable[[], onnx.ModelProto], message: str
) -> None:
    """除外するノードを確定できないグラフは、量子化を進めずにエラーにすることを検証する。"""
    with pytest.raises(ValueError, match=message):
        find_nodes_to_exclude(build())


def test_find_nodes_to_exclude_on_exported_model(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """エクスポートしたグラフで、ヘッドだけが除外され、ノード名を変えても結果が同じことを検証する。

    検証項目:
    - 決定ヘッドの MatMul と、候補の抽出、型の FiLM の Gather が除外リストに含まれること。
    - バックボーンのノードが除外リストに含まれないこと。
    - 全てのノード名を連番に置き換えても、同じノードが除外されること。
    """
    model, _ = lightweight_model_and_tokenizer
    onnx_file = tmp_path / "model.onnx"
    export_onnx_model(model=model, output_path=onnx_file, opset_version=17)

    model_proto = onnx.load_model(str(onnx_file))
    excluded = set(find_nodes_to_exclude(model_proto))

    assert not [name for name in excluded if name.startswith("/backbone/")]
    head_matmuls = constant_weight_matmul_names(model_proto, "/decision_head/")
    assert any(name.startswith("/decision_head/sab/") for name in head_matmuls)
    assert head_matmuls <= excluded
    assert "/gather_layer/GatherElements" in excluded
    assert "/decision_head/type_film/Gather" in excluded

    original_names: dict[str, str] = {}
    for index, node in enumerate(model_proto.graph.node):
        original_names[f"node_{index}"] = node.name
        node.name = f"node_{index}"
    renamed = {original_names[name] for name in find_nodes_to_exclude(model_proto)}
    assert renamed == excluded
