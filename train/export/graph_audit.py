"""エクスポートした ONNX グラフと、量子化後のグラフを監査するモジュール。

出力の数値の一致では原因を特定しにくい欠陥 (ヘッドの重みの欠落、型の入力の未接続、
ヘッドの量子化、バックボーンの量子化漏れ) を、グラフの接続と初期化子の値から検出する。
エクスポートは重みの初期化子とノードの名前を変えるため、重みは名前ではなく値で照合する。
線形層の重みは MatMul の入力の向き (転置) で照合する。
ヘッドが `transB` が 1 の Gemm として書き出された場合は、正しいグラフも違反になる。
"""

from collections.abc import Mapping, Sequence

import numpy as np
import onnx
from onnx import numpy_helper
from torch import nn

from contract import (
    CONTRACT_VERSION,
    METADATA_KEY_CONTRACT_VERSION,
    TENSOR_LOGITS,
    TENSOR_OP_INDICES,
    TENSOR_QUESTION_TYPE,
)
from export.head_nodes import (
    QUANTIZED_OP_TYPES,
    collect_downstream,
    collect_upstream,
    find_nodes_to_exclude,
    map_producers,
)
from models.decision_head import FILM_PARAMETER_NAME, FiLMTypedDecisionHead

INTEGER_MATMUL_OP_TYPE: str = "MatMulInteger"
"""動的 INT8 量子化した MatMul と Gemm の計算を担う演算の種類。"""

QUANTIZATION_OP_TYPES: tuple[str, ...] = (
    "DynamicQuantizeLinear",
    "QuantizeLinear",
    "DequantizeLinear",
    "DynamicQuantizeMatMul",
    "QLinearMatMul",
    INTEGER_MATMUL_OP_TYPE,
)
"""FP32 に残すノードの計算に現れてはならない、量子化の演算の種類。"""


def _resolve_initializer(
    tensor_name: str,
    initializers: Mapping[str, onnx.TensorProto],
    producers: Mapping[str, onnx.NodeProto],
) -> onnx.TensorProto | None:
    """テンソル名が指す初期化子を、`Identity` をたどって引く。

    エクスポートは同じ値の初期化子を 1 つにまとめ、残りの名前を `Identity` の出力にする。

    Args:
        tensor_name (str): 引くテンソル名。
        initializers (Mapping[str, onnx.TensorProto]): 名前と初期化子。
        producers (Mapping[str, onnx.NodeProto]): テンソル名と生成元のノード。

    Returns:
        onnx.TensorProto | None: 初期化子。テンソルが初期化子でない場合は None。
    """
    while tensor_name not in initializers:
        node = producers.get(tensor_name)
        if node is None or node.op_type != "Identity":
            return None
        tensor_name = node.input[0]
    return initializers[tensor_name]


def _linear_weight_names(head: FiLMTypedDecisionHead) -> set[str]:
    """ヘッドの線形層の重みの名前を、`state_dict` の名前で返す。"""
    return {
        f"{name}.weight"
        for name, module in head.named_modules()
        if isinstance(module, nn.Linear)
    }


def _graph_layout_weights(head: FiLMTypedDecisionHead) -> dict[str, np.ndarray]:
    """ヘッドの全ての重みを、グラフの初期化子と同じ向きにして返す。

    線形層の重みは、MatMul の入力にするために転置した形でグラフに入る。
    """
    linear_weights = _linear_weight_names(head)
    weights: dict[str, np.ndarray] = {}
    for name, tensor in head.state_dict().items():
        value = tensor.detach().cpu().float().numpy()
        weights[name] = value.T if name in linear_weights else value
    return weights


def _audit_contract(model_proto: onnx.ModelProto) -> list[str]:
    """型の入力と契約の版を監査する。"""
    violations: list[str] = []
    if TENSOR_QUESTION_TYPE not in [inp.name for inp in model_proto.graph.input]:
        violations.append(f"グラフの入力に '{TENSOR_QUESTION_TYPE}' がありません。")

    metadata = {prop.key: prop.value for prop in model_proto.metadata_props}
    version = metadata.get(METADATA_KEY_CONTRACT_VERSION)
    if version != CONTRACT_VERSION:
        violations.append(
            f"メタデータ '{METADATA_KEY_CONTRACT_VERSION}' が "
            f"'{CONTRACT_VERSION}' ではありません: {version!r}。"
        )
    return violations


def _audit_head_weights(
    model_proto: onnx.ModelProto, head: FiLMTypedDecisionHead
) -> list[str]:
    """ヘッドの全ての重みを、FP32 のままヘッドの計算が読むことを監査する。

    FiLM の重みは `question_type` に、ほかの重みは `op_indices` に依存するノードのうち、
    `logits` の計算に使われるものが読む必要がある。

    Raises:
        ValueError: グラフの接続をたどれない場合。
    """
    # 接続はノード名でたどるため、名前の重複などをこの呼び出しで先に検出する。
    find_nodes_to_exclude(model_proto)

    graph = model_proto.graph
    producers = map_producers(graph)
    initializers = {init.name: init for init in graph.initializer}
    contributing = collect_upstream(graph, TENSOR_LOGITS)

    # 入力ごとに、その値に依存して `logits` に至るノードが読む FP32 の重みを集める。
    weights_by_source: dict[str, list[np.ndarray]] = {}
    for source in (TENSOR_OP_INDICES, TENSOR_QUESTION_TYPE):
        region = contributing & collect_downstream(graph, source)
        read = (
            _resolve_initializer(name, initializers, producers)
            for node in graph.node
            if node.name in region
            for name in node.input
        )
        weights_by_source[source] = [
            numpy_helper.to_array(init)
            for init in read
            if init is not None and init.data_type == onnx.TensorProto.FLOAT
        ]

    violations: list[str] = []
    for name, expected in _graph_layout_weights(head).items():
        source = (
            TENSOR_QUESTION_TYPE
            if name.startswith(f"{FILM_PARAMETER_NAME}.")
            else TENSOR_OP_INDICES
        )
        if not any(
            np.array_equal(value, expected) for value in weights_by_source[source]
        ):
            violations.append(
                f"ヘッドの重み 'decision_head.{name}' を、'{source}' に依存して "
                f"'{TENSOR_LOGITS}' に至るノードが、FP32 の初期化子として読んでいません。"
            )
    return violations


def audit_exported_graph(
    model_proto: onnx.ModelProto, head: FiLMTypedDecisionHead
) -> list[str]:
    """グラフが契約の入力と版を持ち、決定ヘッドの重みを使うことを監査する。

    次の 3 点を調べる。量子化の前後のどちらのモデルにも使え、
    分離構成では質問側のモデル (`query_evaluator.onnx`) に使う。

    1. 入力に `question_type` がある。
    2. `metadata_props` の契約の版が、現行の版 (`CONTRACT_VERSION`) である。
    3. `head` の全ての重みが、同じ値の FP32 の初期化子としてグラフにあり、
       ヘッドの計算 (FiLM は型、ほかは候補に依存して `logits` に至るノード) が読む。

    Args:
        model_proto (onnx.ModelProto): 対象のモデル。
        head (FiLMTypedDecisionHead): エクスポート元のモデルの決定ヘッド。

    Returns:
        list[str]: 違反の説明。違反が無ければ空。

    Raises:
        ValueError: ノード名が空か重複する場合、入力 `op_indices` か出力 `logits` が無い場合、
            または `logits` が `op_indices` に依存しない場合。
    """
    return _audit_contract(model_proto) + _audit_head_weights(model_proto, head)


def _trace_replacement(
    tensor_name: str,
    producers: Mapping[str, onnx.NodeProto],
    boundary: set[str],
) -> list[onnx.NodeProto]:
    """量子化後のグラフで、テンソルの計算を置き換えたノードを逆にたどって集める。

    Args:
        tensor_name (str): 起点のテンソル名 (量子化前のノードの出力)。
        producers (Mapping[str, onnx.NodeProto]): 量子化後のグラフの、テンソル名と生成元のノード。
        boundary (set[str]): 量子化前のグラフの入力とノードの出力。起点より先では、ここで止まる。

    Returns:
        list[onnx.NodeProto]: テンソルの計算に使うノード。生成元が無い場合は空。
    """
    # ノード名は空や重複がありうるため、ノードは出力のテンソル名で区別する。
    nodes: dict[tuple[str, ...], onnx.NodeProto] = {}
    pending = [tensor_name]
    while pending:
        node = producers.get(pending.pop())
        if node is None or tuple(node.output) in nodes:
            continue
        nodes[tuple(node.output)] = node
        pending.extend(name for name in node.input if name not in boundary)
    return list(nodes.values())


def _is_same_tensor(
    expected: onnx.TensorProto, actual: onnx.TensorProto | None
) -> bool:
    """2 つの初期化子の型と値が一致するかを調べる。保存の形式の違いは区別しない。"""
    return (
        actual is not None
        and actual.data_type == expected.data_type
        and np.array_equal(
            numpy_helper.to_array(actual), numpy_helper.to_array(expected)
        )
    )


def _compare_record(key: str, recorded: Sequence[str], expected: set[str]) -> list[str]:
    """量子化の結果に記録した一覧が、グラフから決まる一覧と一致するかを監査する。"""
    missing = sorted(expected - set(recorded))
    extra = sorted(set(recorded) - expected)
    if not missing and not extra:
        return []
    return [f"記録 '{key}' がグラフと一致しません。不足: {missing}、余分: {extra}。"]


def _split_weighted_nodes(
    graph: onnx.GraphProto, head: FiLMTypedDecisionHead
) -> tuple[set[str], set[str]]:
    """重みが定数の MatMul と Gemm を、読む重みの値でヘッドとバックボーンに分ける。

    `logits` の計算に使わないノードは含めない。

    Args:
        graph (onnx.GraphProto): 量子化前のグラフ。ノード名は空でなく、重複しない。
        head (FiLMTypedDecisionHead): エクスポート元のモデルの決定ヘッド。

    Returns:
        tuple[set[str], set[str]]: ヘッドのノード名と、バックボーンのノード名。
    """
    producers = map_producers(graph)
    initializers = {init.name: init for init in graph.initializer}
    contributing = collect_upstream(graph, TENSOR_LOGITS)
    weights = _graph_layout_weights(head)
    head_matrices = [weights[name] for name in _linear_weight_names(head)]

    head_nodes: set[str] = set()
    backbone_nodes: set[str] = set()
    for node in graph.node:
        if node.op_type not in QUANTIZED_OP_TYPES or node.name not in contributing:
            continue
        weight = _resolve_initializer(node.input[1], initializers, producers)
        if weight is None:
            continue
        value = numpy_helper.to_array(weight)
        if any(np.array_equal(value, matrix) for matrix in head_matrices):
            head_nodes.add(node.name)
        else:
            backbone_nodes.add(node.name)
    return head_nodes, backbone_nodes


def audit_quantized_graph(
    fp32_proto: onnx.ModelProto,
    quantized_proto: onnx.ModelProto,
    head: FiLMTypedDecisionHead,
    excluded_nodes: Sequence[str],
    quantized_nodes: Sequence[str],
) -> list[str]:
    """量子化の対象と除外が、量子化後のグラフに反映されていることを監査する。

    量子化前のグラフの各ノードの出力を、量子化後のグラフで逆にたどって扱いを調べる。
    次の 5 点を満たす必要がある。除外するノードは `find_nodes_to_exclude` が決める。
    ヘッドとバックボーンは、`logits` の計算に使う、重みが定数の MatMul と Gemm を、
    読む重みが `head` の線形層の重みかどうかで分ける。この分け方は、除外の判定に依存しない。

    1. 除外するノードの出力は量子化の演算を経由せずに計算し、読む重みは量子化の前後で変わらない。
    2. ヘッドのノードは、全て除外するノードに含まれる。
    3. バックボーンのノードが 1 つ以上あり、全て `MatMulInteger` で計算する。
    4. `excluded_nodes` が、除外するノードの一覧と一致する。
    5. `quantized_nodes` が、`MatMulInteger` で計算するノードの一覧と一致する。

    契約の入力と版と、ヘッドの全ての重みがグラフにあることは、`audit_exported_graph` で調べる。

    Args:
        fp32_proto (onnx.ModelProto): 量子化前のモデル。
        quantized_proto (onnx.ModelProto): 量子化後のモデル。
        head (FiLMTypedDecisionHead): エクスポート元のモデルの決定ヘッド。
        excluded_nodes (Sequence[str]): 量子化の結果に記録された、除外したノードの名前。
        quantized_nodes (Sequence[str]): 量子化の結果に記録された、INT8 化したノードの名前。

    Returns:
        list[str]: 違反の説明。違反が無ければ空。

    Raises:
        ValueError: 量子化前のグラフから、除外するノードを決められない場合。
            条件は `find_nodes_to_exclude` と同じ。
    """
    excluded = set(find_nodes_to_exclude(fp32_proto))

    fp32 = fp32_proto.graph
    fp32_producers = map_producers(fp32)
    fp32_initializers = {init.name: init for init in fp32.initializer}
    boundary = set(fp32_producers) | {inp.name for inp in fp32.input}

    producers = map_producers(quantized_proto.graph)
    initializers = {init.name: init for init in quantized_proto.graph.initializer}

    violations: list[str] = []
    changed_weights: set[str] = set()
    integer_nodes: set[str] = set()
    for node in fp32.node:
        replacements = {
            output: _trace_replacement(output, producers, boundary)
            for output in node.output
            if output
        }
        if node.op_type in QUANTIZED_OP_TYPES and any(
            replaced.op_type == INTEGER_MATMUL_OP_TYPE
            for nodes in replacements.values()
            for replaced in nodes
        ):
            integer_nodes.add(node.name)

        if node.name not in excluded:
            continue
        for output, nodes in replacements.items():
            if not nodes:
                violations.append(
                    f"除外するノード '{node.name}' の出力 '{output}' を計算するノードが、"
                    "量子化後のグラフにありません。"
                )
                continue
            found = sorted(
                {n.op_type for n in nodes}.intersection(QUANTIZATION_OP_TYPES)
            )
            if found:
                violations.append(
                    f"除外するノード '{node.name}' の計算が FP32 のままではありません: {found}。"
                )
        for name in node.input:
            expected = _resolve_initializer(name, fp32_initializers, fp32_producers)
            if expected is not None and not _is_same_tensor(
                expected, _resolve_initializer(name, initializers, producers)
            ):
                changed_weights.add(name)

    violations.extend(
        f"除外するノードが読む重み '{name}' が、量子化の前後で一致しません。"
        for name in sorted(changed_weights)
    )

    head_nodes, backbone_nodes = _split_weighted_nodes(fp32, head)
    missed = sorted(head_nodes - excluded)
    if missed:
        violations.append(
            f"ヘッドの重みを読むノードが、除外するノードに含まれていません: {missed}。"
        )
    if not backbone_nodes:
        violations.append("バックボーンに、量子化の対象のノードがありません。")
    unquantized = sorted(backbone_nodes - integer_nodes)
    if unquantized:
        violations.append(
            f"バックボーンのノードが INT8 化されていません: {unquantized}。"
        )

    violations.extend(_compare_record("excluded_nodes", excluded_nodes, excluded))
    violations.extend(
        _compare_record("quantized_nodes", quantized_nodes, integer_nodes)
    )
    return violations
