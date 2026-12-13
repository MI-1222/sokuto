"""量子化から除外する決定ヘッドの演算を、ONNX グラフの接続から決めるモジュール。

量子化 (`export.quantize`) と、量子化の前後のグラフの監査 (`export.graph_audit`) の両方が使う。
ノード名はエクスポートの方式で付け方が変わるため、判定には使わない。
"""

from collections import Counter

import onnx

from contract import TENSOR_LOGITS, TENSOR_OP_INDICES, TENSOR_QUESTION_TYPE

HEAD_INITIALIZER_PREFIX: str = "decision_head."
"""決定ヘッドの初期化子の名前の接頭辞。`JevDecisionModel` の属性名に対応する。"""

QUANTIZED_OP_TYPES: tuple[str, ...] = ("MatMul", "Gemm")
"""INT8 化の対象とする演算の種類。"""

SHAPE_ONLY_OP_TYPES: tuple[str, ...] = ("Shape", "Size")
"""入力の値を読まず、形だけを出力する演算の種類。"""


def map_producers(graph: onnx.GraphProto) -> dict[str, onnx.NodeProto]:
    """テンソル名から、それを出力するノードを引く辞書を作る。

    省略した任意の出力 (空文字の名前) は、テンソルではないため含めない。

    Args:
        graph (onnx.GraphProto): 対象のグラフ。

    Returns:
        dict[str, onnx.NodeProto]: テンソル名と生成元のノード。
    """
    return {out: node for node in graph.node for out in node.output if out}


def collect_upstream(graph: onnx.GraphProto, tensor_name: str) -> set[str]:
    """テンソルの計算に使われる全ノードの名前を、生成元を逆にたどって集める。

    Args:
        graph (onnx.GraphProto): 対象のグラフ。ノード名は空でなく、重複しない。
        tensor_name (str): 起点のテンソル名。

    Returns:
        set[str]: 上流のノード名。
    """
    producers = map_producers(graph)
    visited: set[str] = set()
    pending = [tensor_name]
    while pending:
        node = producers.get(pending.pop())
        if node is None or node.name in visited:
            continue
        visited.add(node.name)
        pending.extend(node.input)
    return visited


def collect_downstream(graph: onnx.GraphProto, tensor_name: str) -> set[str]:
    """テンソルの値に直接または間接に依存する全ノードの名前を集める。

    形だけを読む演算 (`SHAPE_ONLY_OP_TYPES`) より先へはたどらない。エクスポートの方式によっては、
    バックボーンの形状計算がバッチサイズを `op_indices` や `question_type` の形から求めるためである。

    Args:
        graph (onnx.GraphProto): 対象のグラフ。ノード名は空でなく、重複しない。
        tensor_name (str): 起点のテンソル名。

    Returns:
        set[str]: 下流のノード名。
    """
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        # 省略した任意の入力 (空文字の名前) は、ほかのノードとつながらない。
        for inp in filter(None, node.input):
            consumers.setdefault(inp, []).append(node)

    visited: set[str] = set()
    pending = [tensor_name]
    while pending:
        for node in consumers.get(pending.pop(), []):
            if node.op_type not in SHAPE_ONLY_OP_TYPES and node.name not in visited:
                visited.add(node.name)
                pending.extend(node.output)
    return visited


def _find_head_weight_nodes(graph: onnx.GraphProto) -> set[str]:
    """決定ヘッドの初期化子の名前から分かる、ヘッドのノードを集める。

    TorchScript のエクスポートでは線形層の重みの初期化子は改名され、バイアスの名前だけが残る。
    このため、バイアスを加算する Add は、値を渡す側の MatMul もヘッドとみなす。

    Args:
        graph (onnx.GraphProto): 対象のグラフ。

    Returns:
        set[str]: ヘッドの初期化子を読むノードと、バイアスを加算される MatMul の名前。
    """
    head_initializers = {
        init.name
        for init in graph.initializer
        if init.name.startswith(HEAD_INITIALIZER_PREFIX)
    }
    producers = map_producers(graph)

    head_nodes: set[str] = set()
    for node in graph.node:
        read = head_initializers.intersection(node.input)
        if not read:
            continue
        head_nodes.add(node.name)
        if node.op_type == "Add" and any(name.endswith(".bias") for name in read):
            head_nodes.update(
                producers[inp].name
                for inp in node.input
                if inp in producers and producers[inp].op_type == "MatMul"
            )
    return head_nodes


def find_nodes_to_exclude(model_proto: onnx.ModelProto) -> list[str]:
    """量子化から除外するノード (決定ヘッド側の演算) を、グラフの接続から決める。

    `logits` の計算に使われるノードのうち、次のいずれかを満たすものを除外する。
    ノード名は、エクスポートの方式で付け方が変わるため、判定に使わない。

    1. `op_indices` か `question_type` の値に依存する (バックボーンはこの 2 つの値を読まない)。
    2. 名前が `decision_head.` で始まる初期化子を読む。
    3. 2 のバイアスを加算する Add に、値を渡す MatMul である。

    候補の抽出 (Gather)、型の FiLM、Set Attention Block、スカラー MLP は 1 に当たる。
    `question_type` の入力を持たない旧契約のグラフにも、同じ規則を使う。

    Args:
        model_proto (onnx.ModelProto): 対象 ONNX モデルプロトコルバッファ。

    Returns:
        list[str]: 量子化から除外するノード名の一覧 (昇順)。

    Raises:
        ValueError: ノード名が空か重複する場合、入力 `op_indices` か出力 `logits` が無い場合、
            または `logits` が `op_indices` に依存しない場合。
    """
    graph = model_proto.graph

    # 除外は名前で指定するため、名前でノードを区別できないグラフは扱えない。
    names = [node.name for node in graph.node]
    if not all(names):
        raise ValueError(
            "名前の無いノードがあるため、量子化から除外するノードを指定できません。"
        )
    duplicated = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicated:
        raise ValueError(
            f"ノードの名前が重複するため、量子化から除外するノードを指定できません: {duplicated}。"
        )

    input_names = [inp.name for inp in graph.input]
    if TENSOR_OP_INDICES not in input_names:
        raise ValueError(
            f"グラフの入力に '{TENSOR_OP_INDICES}' がありません: {input_names}。"
        )
    output_names = [out.name for out in graph.output]
    if TENSOR_LOGITS not in output_names:
        raise ValueError(
            f"グラフの出力に '{TENSOR_LOGITS}' がありません: {output_names}。"
        )

    contributing = collect_upstream(graph, TENSOR_LOGITS)
    candidate_dependent = collect_downstream(graph, TENSOR_OP_INDICES)
    # 依存が無いグラフを通すと、ヘッドが 1 つも除外されないまま量子化される。
    if not contributing & candidate_dependent:
        raise ValueError(
            f"出力 '{TENSOR_LOGITS}' が入力 '{TENSOR_OP_INDICES}' に依存しません。"
        )

    head_nodes = (
        candidate_dependent
        | collect_downstream(graph, TENSOR_QUESTION_TYPE)
        | _find_head_weight_nodes(graph)
    )
    return sorted(head_nodes & contributing)
