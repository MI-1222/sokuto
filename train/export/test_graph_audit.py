"""ONNX グラフの監査のテストスイート。

層を減らしたランダム初期化のモデルをエクスポートして量子化し、正常なグラフでは違反が無いことと、
グラフ、ヘッド、記録を 1 箇所ずつ壊すと違反になることを検証する。
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnx.numpy_helper
import pytest
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn
from transformers import AutoConfig, AutoModel, PreTrainedModel

from export.export_dual import export_dual_models
from export.exporter import export_onnx_model
from export.graph_audit import audit_exported_graph, audit_quantized_graph
from export.quantize import QuantizedModel, quantize_onnx_model
from models.decision_head import FiLMTypedDecisionHead, JevDecisionModel
from models.dual_seq import SokutoQueryEvaluator, SokutoStateEncoder

HIDDEN_SIZE = 64
"""テスト用のバックボーンの隠れ次元。"""

MLP_HIDDEN_SIZE = 32
"""テスト用のヘッドの中間次元。"""

HEAD_WEIGHT_NAMES = (
    "type_film.weight",
    "sab.q_proj.weight",
    "sab.q_proj.bias",
    "sab.k_proj.weight",
    "sab.k_proj.bias",
    "sab.v_proj.weight",
    "sab.v_proj.bias",
    "sab.out_proj.weight",
    "sab.out_proj.bias",
    "sab.layer_norm.weight",
    "sab.layer_norm.bias",
    "option_scorer.dense.weight",
    "option_scorer.dense.bias",
    "option_scorer.out_proj.weight",
    "option_scorer.out_proj.bias",
)
"""決定ヘッドが持つ全ての重みの名前。"""


def _tiny_backbone() -> PreTrainedModel:
    """層を減らしたランダム初期化の ModernBERT を作る。"""
    config = AutoConfig.from_pretrained("answerdotai/ModernBERT-base")
    config.num_hidden_layers = 2
    if hasattr(config, "layer_types") and isinstance(config.layer_types, list):
        config.layer_types = config.layer_types[:2]
    config.hidden_size = HIDDEN_SIZE
    config.intermediate_size = 128
    config.num_attention_heads = 4
    config._attn_implementation = "eager"
    return AutoModel.from_config(config)


def _randomize_(module: nn.Module) -> None:
    """全てのパラメータを乱数にする。0 や 1 の重みは、ほかの重みと値が一致しうる。"""
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(torch.randn_like(parameter))


@dataclass
class ExportedModel:
    """エクスポートと量子化を終えたモデル一式。

    Attributes:
        head (FiLMTypedDecisionHead): エクスポート元の決定ヘッド。
        fp32_path (Path): FP32 のモデル。
        quantized (QuantizedModel): 量子化の結果。
    """

    head: FiLMTypedDecisionHead
    fp32_path: Path
    quantized: QuantizedModel

    def load_fp32(self) -> onnx.ModelProto:
        """FP32 のモデルを読み込む。呼ぶたびに別のオブジェクトを返す。"""
        return onnx.load_model(str(self.fp32_path))

    def load_quantized(self) -> onnx.ModelProto:
        """量子化後のモデルを読み込む。呼ぶたびに別のオブジェクトを返す。"""
        return onnx.load_model(str(self.quantized.output_path))


def _export_and_quantize(model: JevDecisionModel, directory: Path) -> ExportedModel:
    """モデルをエクスポートして量子化する。"""
    fp32_path = directory / "model_fp32.onnx"
    export_onnx_model(model=model, output_path=fp32_path)
    quantized = quantize_onnx_model(fp32_path, directory / "model_int8.onnx")
    return ExportedModel(model.decision_head, fp32_path, quantized)


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> ExportedModel:
    """ヘッドの重みを乱数にした小さなモデルを、エクスポートして量子化する。"""
    torch.manual_seed(0)
    model = JevDecisionModel(backbone=_tiny_backbone(), mlp_hidden_size=MLP_HIDDEN_SIZE)
    _randomize_(model.decision_head)
    return _export_and_quantize(model, tmp_path_factory.mktemp("graph_audit"))


def _find_initializer(model_proto: onnx.ModelProto, name: str) -> onnx.TensorProto:
    """名前が一致する初期化子を返す。"""
    return next(init for init in model_proto.graph.initializer if init.name == name)


def _find_node(model_proto: onnx.ModelProto, name: str) -> onnx.NodeProto:
    """名前が一致するノードを返す。"""
    return next(node for node in model_proto.graph.node if node.name == name)


def _replace_input(node: onnx.NodeProto, old: str, new: str) -> None:
    """ノードの入力のテンソル名を差し替える。"""
    assert old in node.input
    for index, name in enumerate(node.input):
        if name == old:
            node.input[index] = new


def _overwrite_initializer(
    model_proto: onnx.ModelProto, name: str, values: np.ndarray
) -> None:
    """初期化子の中身を、同じ名前の別の値に差し替える。"""
    _find_initializer(model_proto, name).CopyFrom(
        onnx.numpy_helper.from_array(values, name)
    )


def _initializer_values(model_proto: onnx.ModelProto, name: str) -> np.ndarray:
    """初期化子の値を読み出す。"""
    return onnx.numpy_helper.to_array(_find_initializer(model_proto, name))


def _weight_of(model_proto: onnx.ModelProto, node_name: str) -> str:
    """MatMul の重み (2 番目の入力) のテンソル名を返す。"""
    return _find_node(model_proto, node_name).input[1]


# ---------------------------------------------------------------------------
# 契約の入力と版、ヘッドの重み。
# ---------------------------------------------------------------------------


def test_audit_exported_graph_accepts_fp32_and_quantized_graphs(
    exported: ExportedModel,
) -> None:
    """正しくエクスポートしたグラフは、量子化の前後とも違反が無いことを検証する。"""
    assert tuple(exported.head.state_dict()) == HEAD_WEIGHT_NAMES

    assert audit_exported_graph(exported.load_fp32(), exported.head) == []
    assert audit_exported_graph(exported.load_quantized(), exported.head) == []


def test_audit_exported_graph_follows_deduplicated_initializer(tmp_path: Path) -> None:
    """同じ値の初期化子がまとめられ、`Identity` を経由してヘッドが読むグラフも通ることを検証する。

    初期化したままのヘッドの LayerNorm の重み (全て 1) は、バックボーンの重みと値が同じになる。
    """
    torch.manual_seed(0)
    model = JevDecisionModel(backbone=_tiny_backbone(), mlp_hidden_size=MLP_HIDDEN_SIZE)
    result = _export_and_quantize(model, tmp_path)
    fp32 = result.load_fp32()
    assert "decision_head.sab.layer_norm.weight" in {
        output
        for node in fp32.graph.node
        if node.op_type == "Identity"
        for output in node.output
    }

    assert audit_exported_graph(fp32, result.head) == []
    assert audit_exported_graph(result.load_quantized(), result.head) == []
    assert (
        audit_quantized_graph(
            fp32,
            result.load_quantized(),
            result.head,
            result.quantized.excluded_nodes,
            result.quantized.quantized_nodes,
        )
        == []
    )


def test_audit_exported_graph_accepts_dual_query_evaluator(tmp_path: Path) -> None:
    """分離構成の質問側のグラフも、同じ監査を通ることを検証する。"""
    torch.manual_seed(0)
    backbone = _tiny_backbone()
    query_evaluator = SokutoQueryEvaluator(backbone=backbone, hidden_size=HIDDEN_SIZE)
    _randomize_(query_evaluator.decision_head)
    _, query_path = export_dual_models(
        SokutoStateEncoder(backbone=backbone),
        query_evaluator,
        tmp_path,
        verify_parity=False,
    )

    violations = audit_exported_graph(
        onnx.load_model(str(query_path)), query_evaluator.decision_head
    )

    assert violations == []


def _remove_question_type_input(model_proto: onnx.ModelProto) -> None:
    kept = [inp for inp in model_proto.graph.input if inp.name != "question_type"]
    del model_proto.graph.input[:]
    model_proto.graph.input.extend(kept)


def _remove_contract_version(model_proto: onnx.ModelProto) -> None:
    del model_proto.metadata_props[:]


def _set_contract_version(value: str) -> Callable[[onnx.ModelProto], None]:
    def mutate(model_proto: onnx.ModelProto) -> None:
        del model_proto.metadata_props[:]
        model_proto.metadata_props.add(key="sokuto.contract_version", value=value)

    return mutate


@pytest.mark.parametrize(
    ("mutate", "keyword"),
    [
        (_remove_question_type_input, "'question_type'"),
        (_remove_contract_version, "sokuto.contract_version"),
        (_set_contract_version(""), "sokuto.contract_version"),
        (_set_contract_version("1.0"), "sokuto.contract_version"),
        (_set_contract_version("3.0"), "sokuto.contract_version"),
    ],
    ids=[
        "no_question_type_input",
        "no_version",
        "empty_version",
        "old_version",
        "unknown_version",
    ],
)
def test_audit_exported_graph_reports_contract_violation(
    exported: ExportedModel,
    mutate: Callable[[onnx.ModelProto], None],
    keyword: str,
) -> None:
    """型の入力か契約の版が欠けたグラフは、その 1 件だけが違反になることを検証する。"""
    model_proto = exported.load_fp32()
    mutate(model_proto)

    violations = audit_exported_graph(model_proto, exported.head)

    assert len(violations) == 1, violations
    assert keyword in violations[0]


@pytest.mark.parametrize("weight_name", HEAD_WEIGHT_NAMES)
def test_audit_exported_graph_reports_missing_head_weight(
    exported: ExportedModel, weight_name: str
) -> None:
    """グラフに無い値の重みを持つヘッドは、その重みだけが違反になることを検証する。

    重みは、最初の要素だけを変える。
    """
    head = FiLMTypedDecisionHead(HIDDEN_SIZE, mlp_hidden_size=MLP_HIDDEN_SIZE)
    head.load_state_dict(exported.head.state_dict())
    with torch.no_grad():
        head.state_dict()[weight_name].view(-1)[0] += 1.0

    violations = audit_exported_graph(exported.load_fp32(), head)

    assert len(violations) == 1, violations
    assert f"'decision_head.{weight_name}'" in violations[0]


def _cast_film_to_double(model_proto: onnx.ModelProto) -> None:
    name = "decision_head.type_film.weight"
    values = _initializer_values(model_proto, name).astype(np.float64)
    _overwrite_initializer(model_proto, name, values)


def _untranspose_square_weight(model_proto: onnx.ModelProto) -> None:
    name = _weight_of(model_proto, "/decision_head/sab/q_proj/MatMul")
    _overwrite_initializer(
        model_proto, name, _initializer_values(model_proto, name).T.copy()
    )


def _fix_question_type_to_constant(model_proto: onnx.ModelProto) -> None:
    """型の埋め込みを引く添字を定数にする。重みは残り、出力にもつながる。"""
    model_proto.graph.initializer.append(
        onnx.numpy_helper.from_array(np.zeros(1, dtype=np.int64), "fixed_type")
    )
    node = _find_node(model_proto, "/decision_head/type_film/Gather")
    _replace_input(node, node.input[1], "fixed_type")


def _disconnect_bias(model_proto: onnx.ModelProto) -> None:
    """バイアスの加算が別の重みを読むようにする。元の重みは、読み手の無いまま残る。"""
    name = "decision_head.sab.q_proj.bias"
    model_proto.graph.initializer.append(
        onnx.numpy_helper.from_array(
            np.zeros(HIDDEN_SIZE, dtype=np.float32), "other_bias"
        )
    )
    node = _find_node(model_proto, "/decision_head/sab/q_proj/Add")
    _replace_input(node, name, "other_bias")


def _move_bias_to_dead_branch(model_proto: onnx.ModelProto) -> None:
    """元の重みは、候補に依存するが出力につながらないノードだけが読むようにする。"""
    node = _find_node(model_proto, "/decision_head/sab/q_proj/Add")
    dead = onnx.NodeProto()
    dead.CopyFrom(node)
    dead.name = "dead_add"
    dead.output[0] = "dead_output"
    _disconnect_bias(model_proto)
    model_proto.graph.node.append(dead)


def _read_weight_outside_head(model_proto: onnx.ModelProto) -> None:
    """元の重みは、候補に依存しないノードだけが読み、その結果を出力に足す形にする。"""
    name = "decision_head.sab.q_proj.bias"
    _disconnect_bias(model_proto)
    logits_node = next(n for n in model_proto.graph.node if "logits" in n.output)
    logits_node.output[list(logits_node.output).index("logits")] = "head_logits"
    model_proto.graph.node.extend(
        [
            onnx.helper.make_node(
                "ReduceSum", [name], ["outside_sum"], name="outside_sum"
            ),
            onnx.helper.make_node(
                "Add", ["head_logits", "outside_sum"], ["logits"], name="outside_add"
            ),
        ]
    )


def _read_weight_in_type_only_node(model_proto: onnx.ModelProto) -> None:
    """元の重みは、型には依存するが候補に依存しないノードだけが読み、出力にもつながる形にする。"""
    name = "decision_head.sab.q_proj.bias"
    _disconnect_bias(model_proto)
    logits_node = next(n for n in model_proto.graph.node if "logits" in n.output)
    logits_node.output[list(logits_node.output).index("logits")] = "head_logits"
    model_proto.graph.node.extend(
        [
            onnx.helper.make_node(
                "Cast", ["question_type"], ["type_float"], name="type_float", to=1
            ),
            onnx.helper.make_node(
                "Mul", ["type_float", name], ["type_scaled"], name="type_scaled"
            ),
            onnx.helper.make_node(
                "ReduceSum", ["type_scaled"], ["type_sum"], name="type_sum"
            ),
            onnx.helper.make_node(
                "Add", ["head_logits", "type_sum"], ["logits"], name="type_add"
            ),
        ]
    )


@pytest.mark.parametrize(
    ("mutate", "weight_name"),
    [
        (_cast_film_to_double, "type_film.weight"),
        (_untranspose_square_weight, "sab.q_proj.weight"),
        (_fix_question_type_to_constant, "type_film.weight"),
        (_disconnect_bias, "sab.q_proj.bias"),
        (_move_bias_to_dead_branch, "sab.q_proj.bias"),
        (_read_weight_outside_head, "sab.q_proj.bias"),
        (_read_weight_in_type_only_node, "sab.q_proj.bias"),
    ],
    ids=[
        "not_fp32",
        "wrong_orientation",
        "film_ignores_question_type",
        "weight_unused",
        "weight_read_by_dead_branch",
        "weight_read_outside_head",
        "weight_read_by_type_only_node",
    ],
)
def test_audit_exported_graph_reports_head_weight_not_used(
    exported: ExportedModel,
    mutate: Callable[[onnx.ModelProto], None],
    weight_name: str,
) -> None:
    """重みの型や向きが違うか、ヘッドの計算が重みを使わないグラフは、違反になることを検証する。"""
    model_proto = exported.load_fp32()
    mutate(model_proto)

    violations = audit_exported_graph(model_proto, exported.head)

    assert len(violations) == 1, violations
    assert f"'decision_head.{weight_name}'" in violations[0]


def test_audit_exported_graph_rejects_untraceable_graph(
    exported: ExportedModel,
) -> None:
    """ノード名が重複して接続をたどれないグラフは、監査せずにエラーにすることを検証する。"""
    model_proto = exported.load_fp32()
    model_proto.graph.node[1].name = model_proto.graph.node[0].name

    with pytest.raises(ValueError, match="重複"):
        audit_exported_graph(model_proto, exported.head)


# ---------------------------------------------------------------------------
# 量子化の対象と除外。
# ---------------------------------------------------------------------------

BACKBONE_NODE = "/backbone/layers.0/attn/Wo/MatMul"
"""量子化されるバックボーンの MatMul。"""

HEAD_NODE = "/decision_head/sab/q_proj/MatMul"
"""量子化から除外されるヘッドの MatMul。"""


def _audit(
    exported: ExportedModel,
    quantized_proto: onnx.ModelProto | None = None,
    excluded_nodes: list[str] | None = None,
    quantized_nodes: list[str] | None = None,
) -> list[str]:
    """指定した部分だけを差し替えて、量子化の監査を実行する。"""
    result = exported.quantized
    return audit_quantized_graph(
        exported.load_fp32(),
        exported.load_quantized() if quantized_proto is None else quantized_proto,
        exported.head,
        result.excluded_nodes if excluded_nodes is None else excluded_nodes,
        result.quantized_nodes if quantized_nodes is None else quantized_nodes,
    )


def _quantize_with_exclusion(
    exported: ExportedModel, excluded: list[str], tmp_path: Path
) -> onnx.ModelProto:
    """除外するノードを指定して、動的 INT8 量子化したモデルを作る。"""
    output = tmp_path / "custom.onnx"
    quantize_dynamic(
        model_input=str(exported.fp32_path),
        model_output=str(output),
        op_types_to_quantize=["MatMul", "Gemm"],
        per_channel=True,
        weight_type=QuantType.QInt8,
        nodes_to_exclude=excluded,
    )
    return onnx.load_model(str(output))


def test_audit_quantized_graph_accepts_quantization_result(
    exported: ExportedModel,
) -> None:
    """量子化の結果と、その記録をそのまま渡すと違反が無いことを検証する。"""
    assert BACKBONE_NODE in exported.quantized.quantized_nodes
    assert HEAD_NODE in exported.quantized.excluded_nodes

    assert _audit(exported) == []


def test_audit_quantized_graph_reports_quantized_head_node(
    exported: ExportedModel, tmp_path: Path
) -> None:
    """ヘッドの MatMul を 1 つ量子化したモデルは、そのノードが違反になることを検証する。"""
    excluded = [n for n in exported.quantized.excluded_nodes if n != HEAD_NODE]
    quantized_proto = _quantize_with_exclusion(exported, excluded, tmp_path)

    violations = _audit(
        exported,
        quantized_proto,
        quantized_nodes=sorted([*exported.quantized.quantized_nodes, HEAD_NODE]),
    )

    weight = _weight_of(exported.load_fp32(), HEAD_NODE)
    assert len(violations) == 2, violations
    assert HEAD_NODE in violations[0]
    assert "MatMulInteger" in violations[0]
    assert f"'{weight}'" in violations[1]


def test_audit_quantized_graph_reports_unquantized_backbone_node(
    exported: ExportedModel, tmp_path: Path
) -> None:
    """バックボーンの MatMul が 1 つ FP32 のままのモデルは、そのノードが違反になることを検証する。

    記録は実際のグラフに合わせ、量子化漏れだけを残す。
    """
    excluded = [*exported.quantized.excluded_nodes, BACKBONE_NODE]
    quantized_proto = _quantize_with_exclusion(exported, excluded, tmp_path)

    violations = _audit(
        exported,
        quantized_proto,
        quantized_nodes=[
            n for n in exported.quantized.quantized_nodes if n != BACKBONE_NODE
        ],
    )

    assert len(violations) == 1, violations
    assert BACKBONE_NODE in violations[0]
    assert "バックボーン" in violations[0]


def test_audit_quantized_graph_reports_graph_without_quantization(
    exported: ExportedModel,
) -> None:
    """量子化していないモデルは、全てのバックボーンの対象が違反になることを検証する。"""
    violations = _audit(exported, exported.load_fp32(), quantized_nodes=[])

    assert len(violations) == 1, violations
    for name in exported.quantized.quantized_nodes:
        assert name in violations[0]


@pytest.mark.parametrize(
    ("edit", "name"),
    [
        (lambda nodes: [n for n in nodes if n != HEAD_NODE], HEAD_NODE),
        (lambda nodes: [*nodes, BACKBONE_NODE], BACKBONE_NODE),
    ],
    ids=["missing", "extra"],
)
def test_audit_quantized_graph_reports_wrong_excluded_record(
    exported: ExportedModel,
    edit: Callable[[list[str]], list[str]],
    name: str,
) -> None:
    """除外の記録がグラフから決まる一覧と違う場合は、違反になることを検証する。"""
    violations = _audit(
        exported, excluded_nodes=edit(exported.quantized.excluded_nodes)
    )

    assert len(violations) == 1, violations
    assert "excluded_nodes" in violations[0]
    assert name in violations[0]


@pytest.mark.parametrize(
    ("edit", "name"),
    [
        (lambda nodes: [n for n in nodes if n != BACKBONE_NODE], BACKBONE_NODE),
        (lambda nodes: [*nodes, HEAD_NODE], HEAD_NODE),
    ],
    ids=["missing", "extra"],
)
def test_audit_quantized_graph_reports_wrong_quantized_record(
    exported: ExportedModel,
    edit: Callable[[list[str]], list[str]],
    name: str,
) -> None:
    """INT8 化の記録が量子化後のグラフと違う場合は、違反になることを検証する。"""
    violations = _audit(
        exported, quantized_nodes=edit(exported.quantized.quantized_nodes)
    )

    assert len(violations) == 1, violations
    assert "quantized_nodes" in violations[0]
    assert name in violations[0]


def _change_head_weight_value(model_proto: onnx.ModelProto) -> str:
    name = _weight_of(model_proto, HEAD_NODE)
    _overwrite_initializer(
        model_proto, name, _initializer_values(model_proto, name) + 1.0
    )
    return name


def _change_head_weight_dtype(model_proto: onnx.ModelProto) -> str:
    """値を変えずに、型だけを変える。"""
    name = "decision_head.sab.q_proj.bias"
    values = _initializer_values(model_proto, name).astype(np.float64)
    _overwrite_initializer(model_proto, name, values)
    return name


def _remove_head_weight(model_proto: onnx.ModelProto) -> str:
    name = _weight_of(model_proto, HEAD_NODE)
    model_proto.graph.initializer.remove(_find_initializer(model_proto, name))
    return name


@pytest.mark.parametrize(
    "mutate",
    [_change_head_weight_value, _change_head_weight_dtype, _remove_head_weight],
    ids=["value", "dtype", "removed"],
)
def test_audit_quantized_graph_reports_changed_head_weight(
    exported: ExportedModel, mutate: Callable[[onnx.ModelProto], str]
) -> None:
    """除外したノードが読む重みが量子化の前後で違う場合は、違反になることを検証する。"""
    quantized_proto = exported.load_quantized()
    name = mutate(quantized_proto)

    violations = _audit(exported, quantized_proto)

    assert len(violations) == 1, violations
    assert f"'{name}'" in violations[0]


def test_audit_quantized_graph_reports_missing_excluded_node(
    exported: ExportedModel,
) -> None:
    """除外したノードの出力を計算するノードが無い場合は、違反になることを検証する。"""
    quantized_proto = exported.load_quantized()
    quantized_proto.graph.node.remove(_find_node(quantized_proto, HEAD_NODE))

    violations = _audit(exported, quantized_proto)

    assert len(violations) == 1, violations
    assert HEAD_NODE in violations[0]


def _insert_before_head(
    model_proto: onnx.ModelProto, op_types: list[str], node_names: list[str]
) -> None:
    """`HEAD_NODE` の最初の入力の手前に、指定した演算を順につないで挟む。"""
    node = _find_node(model_proto, HEAD_NODE)
    source = node.input[0]
    _replace_input(node, source, "restored")
    index = list(model_proto.graph.node).index(node)
    outputs = [f"inserted_{i}" for i in range(len(op_types) - 1)] + ["restored"]
    for offset, (op_type, name, output) in enumerate(
        zip(op_types, node_names, outputs, strict=True)
    ):
        inserted = onnx.helper.make_node(op_type, [source], [output], name=name)
        model_proto.graph.node.insert(index + offset, inserted)
        source = output


@pytest.mark.parametrize(
    "op_type",
    [
        "DynamicQuantizeLinear",
        "QuantizeLinear",
        "DequantizeLinear",
        "DynamicQuantizeMatMul",
        "QLinearMatMul",
        "MatMulInteger",
    ],
)
def test_audit_quantized_graph_reports_quantization_inserted_before_head(
    exported: ExportedModel, op_type: str
) -> None:
    """除外したノードの入力に量子化の演算を 1 つ挟んだ場合は、違反になることを検証する。

    `MatMulInteger` を経由するノードは INT8 化とみなすため、記録もそれに合わせる。
    """
    quantized_proto = exported.load_quantized()
    _insert_before_head(quantized_proto, [op_type], ["inserted"])
    quantized_nodes = list(exported.quantized.quantized_nodes)
    if op_type == "MatMulInteger":
        quantized_nodes.append(HEAD_NODE)

    violations = _audit(exported, quantized_proto, quantized_nodes=quantized_nodes)

    assert len(violations) == 1, violations
    assert HEAD_NODE in violations[0]
    assert op_type in violations[0]


def test_audit_quantized_graph_traces_unnamed_nodes(exported: ExportedModel) -> None:
    """量子化後のグラフの名前の無いノードが続いても、全てたどることを検証する。"""
    quantized_proto = exported.load_quantized()
    _insert_before_head(quantized_proto, ["DynamicQuantizeLinear", "Cast"], ["", ""])

    violations = _audit(exported, quantized_proto)

    assert len(violations) == 1, violations
    assert "DynamicQuantizeLinear" in violations[0]


def test_audit_quantized_graph_reports_head_node_missed_by_exclusion(
    exported: ExportedModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """除外の判定がヘッドの MatMul を漏らした場合は、違反になることを検証する。

    量子化と監査が同じ判定を使う場合を、監査の側の判定を差し替えて再現する。
    """
    missed = [n for n in exported.quantized.excluded_nodes if n != HEAD_NODE]
    quantized_proto = _quantize_with_exclusion(exported, missed, tmp_path)
    monkeypatch.setattr(
        "export.graph_audit.find_nodes_to_exclude", lambda _model: list(missed)
    )

    violations = _audit(
        exported,
        quantized_proto,
        excluded_nodes=missed,
        quantized_nodes=sorted([*exported.quantized.quantized_nodes, HEAD_NODE]),
    )

    assert len(violations) == 1, violations
    assert HEAD_NODE in violations[0]
    assert "ヘッド" in violations[0]


def _make_dependent_on_candidates(model_proto: onnx.ModelProto, node_name: str) -> None:
    """ノードの最初の入力に、`op_indices` の値から作った 0 を足し、候補に依存させる。"""
    node = _find_node(model_proto, node_name)
    source = node.input[0]
    _replace_input(node, source, "tainted")
    index = list(model_proto.graph.node).index(node)
    model_proto.graph.initializer.append(
        onnx.numpy_helper.from_array(np.zeros((), dtype=np.float32), "zero")
    )
    inserted = [
        onnx.helper.make_node(
            "Cast", ["op_indices"], ["op_float"], name="op_float", to=1
        ),
        onnx.helper.make_node(
            "ReduceSum", ["op_float"], ["op_sum"], name="op_sum", keepdims=0
        ),
        onnx.helper.make_node("Mul", ["op_sum", "zero"], ["op_zero"], name="op_zero"),
        onnx.helper.make_node("Add", [source, "op_zero"], ["tainted"], name="taint"),
    ]
    for offset, new_node in enumerate(inserted):
        model_proto.graph.node.insert(index + offset, new_node)


def test_audit_quantized_graph_reports_backbone_excluded_by_dependency(
    exported: ExportedModel, tmp_path: Path
) -> None:
    """バックボーンが候補に依存して除外され、INT8 化されない場合は、違反になることを検証する。

    除外の判定は依存を接続で調べるため、層の入力が候補に依存すると、以降の層をヘッドとみなす。
    量子化の結果と記録は、その判定と一致する。
    """
    fp32 = exported.load_fp32()
    layer = sorted(n for n in exported.quantized.quantized_nodes if "/layers.1/" in n)
    _make_dependent_on_candidates(fp32, "/backbone/layers.1/attn/Wqkv/MatMul")
    result = _save_and_quantize(fp32, tmp_path)
    assert len(layer) == 4
    assert set(layer) <= set(result.excluded_nodes)
    assert result.quantized_nodes

    violations = audit_quantized_graph(
        fp32,
        onnx.load_model(str(result.output_path)),
        exported.head,
        result.excluded_nodes,
        result.quantized_nodes,
    )

    assert len(violations) == 1, violations
    assert "バックボーン" in violations[0]
    for name in layer:
        assert name in violations[0]


def _small_model(backbone_op: str, head_op: str) -> onnx.ModelProto:
    """バックボーン 1 層と、候補に依存する射影 1 つの、実行できる小さなグラフを作る。

    Args:
        backbone_op (str): バックボーンの演算 (`MatMul`、`Gemm`、`Relu`)。
        head_op (str): ヘッドの射影の演算 (`MatMul` または `Gemm`)。

    Returns:
        onnx.ModelProto: 組み立てたモデル。
    """
    size = 8
    random = np.random.RandomState(0)

    def weight(name: str) -> onnx.TensorProto:
        values = random.standard_normal((size, size)).astype(np.float32)
        return onnx.numpy_helper.from_array(values, name)

    def ints(name: str, *values: int) -> onnx.TensorProto:
        return onnx.numpy_helper.from_array(np.array(values, dtype=np.int64), name)

    initializers = [
        weight("embed_table"),
        ints("axis_last", 2),
        ints("expand_shape", 1, 1, size),
        ints("flat_shape", -1, size),
    ]
    backbone_inputs = ["flat_embedded"]
    if backbone_op != "Relu":
        initializers.append(weight("backbone_weight"))
        backbone_inputs.append("backbone_weight")
    initializers.append(weight("head_weight"))

    nodes = [
        onnx.helper.make_node(
            "Gather", ["embed_table", "input_ids"], ["embedded"], name="embed"
        ),
        onnx.helper.make_node("Shape", ["embedded"], ["shape"], name="shape"),
        onnx.helper.make_node(
            "Reshape", ["embedded", "flat_shape"], ["flat_embedded"], name="flatten"
        ),
        onnx.helper.make_node(
            backbone_op, backbone_inputs, ["flat_hidden"], name="backbone"
        ),
        onnx.helper.make_node(
            "Reshape", ["flat_hidden", "shape"], ["hidden"], name="restore"
        ),
        onnx.helper.make_node(
            "Unsqueeze", ["op_indices", "axis_last"], ["op_3d"], name="op_3d"
        ),
        onnx.helper.make_node(
            "Expand", ["op_3d", "expand_shape"], ["op_wide"], name="op_wide"
        ),
        onnx.helper.make_node(
            "GatherElements",
            ["hidden", "op_wide"],
            ["candidates"],
            name="gather",
            axis=1,
        ),
        onnx.helper.make_node(
            "Reshape",
            ["candidates", "flat_shape"],
            ["flat_candidates"],
            name="flatten_candidates",
        ),
        onnx.helper.make_node(
            head_op,
            ["flat_candidates", "head_weight"],
            ["logits"],
            name="head",
        ),
    ]
    inputs = [
        onnx.helper.make_tensor_value_info(
            name, onnx.TensorProto.INT64, ["batch_size", axis]
        )
        for name, axis in (("input_ids", "seq_len"), ("op_indices", "num_options"))
    ]
    output = onnx.helper.make_tensor_value_info(
        "logits", onnx.TensorProto.FLOAT, ["rows", size]
    )
    graph = onnx.helper.make_graph(nodes, "small", inputs, [output], initializers)
    model = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 17)]
    )
    model.ir_version = 8
    return model


def _save_and_quantize(model_proto: onnx.ModelProto, tmp_path: Path) -> QuantizedModel:
    """モデルを保存して量子化する。"""
    source = tmp_path / "source.onnx"
    onnx.save_model(model_proto, str(source))
    return quantize_onnx_model(source, tmp_path / "source_int8.onnx")


def _small_head(model_proto: onnx.ModelProto) -> FiLMTypedDecisionHead:
    """`_small_model` の射影の重みを、線形層の 1 つに持つヘッドを作る。"""
    head = FiLMTypedDecisionHead(hidden_size=8)
    weight = _initializer_values(model_proto, "head_weight")
    with torch.no_grad():
        head.sab.q_proj.weight.copy_(torch.from_numpy(weight.T.copy()))
    return head


@pytest.mark.parametrize("head_op", ["MatMul", "Gemm"])
@pytest.mark.parametrize("backbone_op", ["MatMul", "Gemm"])
def test_audit_quantized_graph_accepts_gemm_rewrite(
    backbone_op: str, head_op: str, tmp_path: Path
) -> None:
    """ORT が `transB` が 0 の Gemm を MatMul に置き換えても、違反が無いことを検証する。

    除外した Gemm も、名前の違う FP32 の MatMul に置き換わる。
    """
    fp32 = _small_model(backbone_op, head_op)
    result = _save_and_quantize(fp32, tmp_path)

    violations = audit_quantized_graph(
        fp32,
        onnx.load_model(str(result.output_path)),
        _small_head(fp32),
        result.excluded_nodes,
        result.quantized_nodes,
    )

    assert violations == []


@pytest.mark.parametrize(
    "with_dead_matmul", [False, True], ids=["no_matmul", "matmul_outside_logits"]
)
def test_audit_quantized_graph_reports_backbone_without_target(
    with_dead_matmul: bool, tmp_path: Path
) -> None:
    """バックボーンに量子化の対象が 1 つも無いグラフは、違反になることを検証する。

    出力につながらない MatMul は、INT8 化されても対象に数えない。
    """
    fp32 = _small_model("Relu", "MatMul")
    if with_dead_matmul:
        fp32.graph.initializer.append(
            onnx.numpy_helper.from_array(np.eye(8, dtype=np.float32), "dead_weight")
        )
        fp32.graph.node.append(
            onnx.helper.make_node(
                "MatMul",
                ["flat_embedded", "dead_weight"],
                ["dead_output"],
                name="dead",
            )
        )
    result = _save_and_quantize(fp32, tmp_path)
    assert result.quantized_nodes == (["dead"] if with_dead_matmul else [])

    violations = audit_quantized_graph(
        fp32,
        onnx.load_model(str(result.output_path)),
        _small_head(fp32),
        result.excluded_nodes,
        result.quantized_nodes,
    )

    assert len(violations) == 1, violations
    assert "バックボーン" in violations[0]
