"""ONNX グラフエクスポートおよび整合性検証テストスイート。

入出力テンソル契約、動的軸の柔軟性、および PyTorch vs ONNX Runtime の
数値パリティ (誤差 < 1e-5) を網羅的に検証する。
"""

import hashlib
import json
from pathlib import Path
from typing import cast

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedTokenizerFast

from contract import (
    TENSOR_ATTENTION_MASK,
    TENSOR_INPUT_IDS,
    TENSOR_LOGITS,
    TENSOR_OP_INDICES,
    TENSOR_QUESTION_TYPE,
    TOKEN_OPTION_MARKER,
)
from export.bundle import create_artifact_bundle
from export.exporter import build_dummy_inputs, export_onnx_model
from export.validator import validate_onnx_parity
from models.decision_head import (
    QUESTION_TYPE_IDS,
    FiLMTypedDecisionHead,
    JevDecisionModel,
)


@pytest.fixture
def lightweight_model_and_tokenizer(
    tmp_path: Path,
) -> tuple[JevDecisionModel, PreTrainedTokenizerFast]:
    """テスト用の軽量バックボーンを持つ JevDecisionModel とトークナイザーを準備するフィクスチャ。

    Args:
        tmp_path (Path): pytest 提供の一時ディレクトリ。

    Returns:
        tuple[JevDecisionModel, PreTrainedTokenizerFast]: 軽量モデルとトークナイザーのタプル。
    """
    config = AutoConfig.from_pretrained("answerdotai/ModernBERT-base")
    config.num_hidden_layers = 2
    if hasattr(config, "layer_types") and isinstance(config.layer_types, list):
        config.layer_types = config.layer_types[:2]
    config.hidden_size = 64
    config.intermediate_size = 128
    config.num_attention_heads = 4
    config._attn_implementation = "eager"

    raw_tokenizer = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
    assert raw_tokenizer is not None
    tokenizer = cast(PreTrainedTokenizerFast, raw_tokenizer)
    if TOKEN_OPTION_MARKER not in tokenizer.get_vocab():
        tokenizer.add_special_tokens(
            {"additional_special_tokens": [TOKEN_OPTION_MARKER]}
        )

    backbone = AutoModel.from_config(config)
    backbone.resize_token_embeddings(len(tokenizer))

    model = JevDecisionModel(backbone=backbone, mlp_hidden_size=32)
    model.eval()
    model.requires_grad_(False)
    return model, tokenizer


def test_onnx_export_contract_and_topology(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """ONNX エクスポートが契約入出力仕様および静的トポロジーを満たすか検証する。

    検証項目:
    - 指定パスに model.onnx が出力されること。
    - 入力テンソル名が `input_ids`, `attention_mask`, `op_indices`, `question_type` の順であること。
    - 入力の型が全て INT64 で、`question_type` だけが 1 次元 [batch_size]、ほかは 2 次元であること。
    - 出力が `logits` の 1 つで、型が FLOAT32、形状の軸名が [batch_size, num_options] であること。
    - `metadata_props` の `sokuto.contract_version` が `2.0` であること。
    """
    model, _ = lightweight_model_and_tokenizer
    onnx_file = tmp_path / "model.onnx"

    exported_path = export_onnx_model(
        model=model,
        output_path=onnx_file,
        opset_version=17,
    )

    assert exported_path.exists()
    model_proto = onnx.load_model(str(exported_path))

    # 入力テンソル契約の検証
    input_names = [inp.name for inp in model_proto.graph.input]
    assert input_names == [
        TENSOR_INPUT_IDS,
        TENSOR_ATTENTION_MASK,
        TENSOR_OP_INDICES,
        TENSOR_QUESTION_TYPE,
    ]

    for inp in model_proto.graph.input:
        # ONNX TensorProto.INT64 = 7
        assert inp.type.tensor_type.elem_type == 7
        expected_rank = 1 if inp.name == TENSOR_QUESTION_TYPE else 2
        assert len(inp.type.tensor_type.shape.dim) == expected_rank, inp.name

    question_type_dim = model_proto.graph.input[3].type.tensor_type.shape.dim[0]
    assert question_type_dim.dim_param == "batch_size"

    # 出力テンソル契約の検証。定数の変更も検出するため、名前は値を直接書く。
    assert [out.name for out in model_proto.graph.output] == ["logits"]

    logits_type = model_proto.graph.output[0].type.tensor_type
    assert logits_type.elem_type == onnx.TensorProto.FLOAT
    assert [dim.dim_param for dim in logits_type.shape.dim] == [
        "batch_size",
        "num_options",
    ]

    metadata = {prop.key: prop.value for prop in model_proto.metadata_props}
    assert metadata.get("sokuto.contract_version") == "2.0"


@pytest.mark.parametrize(
    ("vocab_size", "batch_size", "seq_len", "num_options"),
    [
        (50368, 3, 16, 3),
        (50368, 5, 32, 4),
        (50368, 3, 16, 2),
        (50368, 3, 4, 3),
        (10, 3, 16, 3),
    ],
    ids=[
        "default",
        "larger_batch",
        "min_options",
        "shortest_sequence",
        "small_vocab",
    ],
)
def test_build_dummy_inputs_mixes_types_and_pads_options(
    vocab_size: int, batch_size: int, seq_len: int, num_options: int
) -> None:
    """ダミー入力が、複数の行、3 つの型の混在、-1 の候補を含むことを検証する。

    検証項目:
    - 4 つのテンソルが int64 で、指定した形であること。
    - 型の番号に 0、1、2 の全てが現れること。
    - `op_indices` に -1 があり、どの行にも有効な候補が残ること。
    - 有効な候補の位置が系列の範囲内で、行内で重複しないこと。
    """
    input_ids, attention_mask, op_indices, question_type = build_dummy_inputs(
        vocab_size, batch_size, seq_len, num_options
    )

    for tensor in (input_ids, attention_mask, op_indices, question_type):
        assert tensor.dtype == torch.long
    assert input_ids.shape == (batch_size, seq_len)
    assert attention_mask.shape == (batch_size, seq_len)
    assert op_indices.shape == (batch_size, num_options)
    assert question_type.shape == (batch_size,)

    assert int(input_ids.min()) >= 0
    assert int(input_ids.max()) < vocab_size
    assert bool((attention_mask == 1).all())
    assert set(question_type.tolist()) == {0, 1, 2}

    assert bool((op_indices == -1).any())
    for row in op_indices.tolist():
        valid = [position for position in row if position != -1]
        assert valid, row
        assert all(0 <= position < seq_len for position in valid), row
        assert len(set(valid)) == len(valid), row


@pytest.mark.parametrize(
    ("batch_size", "seq_len", "num_options", "message"),
    [
        (0, 16, 3, "バッチサイズ"),
        (1, 16, 3, "バッチサイズ"),
        (2, 16, 3, "バッチサイズ"),
        (3, 16, 0, "候補数"),
        (3, 16, 1, "候補数"),
        (3, 0, 3, "系列長"),
        (3, 2, 3, "系列長"),
        (3, 3, 3, "系列長"),
    ],
    ids=[
        "batch_0",
        "batch_1",
        "batch_2",
        "options_0",
        "options_1",
        "sequence_0",
        "sequence_below_options",
        "sequence_equal_options",
    ],
)
def test_build_dummy_inputs_rejects_too_small_dimensions(
    batch_size: int, seq_len: int, num_options: int, message: str
) -> None:
    """型の混在や、系列内の候補とパディングを作れない大きさを、エラーにすることを検証する。"""
    with pytest.raises(ValueError, match=message):
        build_dummy_inputs(50368, batch_size, seq_len, num_options)


def test_export_traces_with_mixed_types_and_padded_options(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """引数を省いたエクスポートが、条件を満たすダミー入力でトレースすることを検証する。

    検証項目:
    - モデルに渡る型の番号に 0、1、2 の全てがあること。
    - モデルに渡る `op_indices` に -1 があること。
    """
    model, _ = lightweight_model_and_tokenizer
    received: list[tuple[object, ...]] = []

    def record_inputs(module: torch.nn.Module, args: tuple[object, ...]) -> None:
        received.append(args)

    handle = model.register_forward_pre_hook(record_inputs)
    try:
        export_onnx_model(model=model, output_path=tmp_path / "model.onnx")
    finally:
        handle.remove()

    assert received
    for args in received:
        op_indices = cast(torch.Tensor, args[2])
        question_type = cast(torch.Tensor, args[3])
        assert op_indices.shape[0] > 1
        assert bool((op_indices == -1).any())
        assert set(question_type.tolist()) == {0, 1, 2}


def test_dynamic_axes_adaptation_and_parity(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """多次元バッチ・系列長・候補数での動的伸縮耐性と PyTorch/ORT 数値パリティを検証する。

    検証項目:
    - バッチサイズ 1, 2, 4 での実行。
    - 系列長 32, 64, 128 での実行。
    - 候補数 2, 5, 8 での実行。
    - 出力テンソル形状が [B, K] と完全一致すること。
    - PyTorch と ORT の最大絶対誤差が 1e-5 未満であること。
    """
    model, _ = lightweight_model_and_tokenizer
    onnx_file = tmp_path / "dynamic_model.onnx"

    export_onnx_model(model=model, output_path=onnx_file)

    test_matrix = [
        ("単一質問最小構成", 1, 32, 2),
        ("標準複数候補", 2, 64, 5),
        ("非対称並列バッチ", 4, 128, 8),
    ]

    val_result = validate_onnx_parity(
        model=model,
        onnx_path=onnx_file,
        test_cases=test_matrix,
        tolerance_atol=1.0e-5,
    )

    assert val_result.passed is True
    assert val_result.max_abs_error < 1.0e-5
    for case in val_result.test_case_results:
        assert case.passed is True
        assert not case.has_nan_or_inf


def test_extreme_boundary_dimensions(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """極端な境界値において squeeze などによる次元消失が発生しないか検証する。

    検証項目:
    - バッチサイズ 1 かつ 候補数 1 (Noul 等の最小境界) において形状 [1, 1] が維持されること。
    - 候補数 64 の多候補において正常に動作すること。
    """
    model, _ = lightweight_model_and_tokenizer
    onnx_file = tmp_path / "boundary_model.onnx"

    export_onnx_model(model=model, output_path=onnx_file)

    boundary_cases = [
        ("単一質問単一候補", 1, 32, 1),
        ("多候補構成", 1, 128, 64),
    ]

    val_result = validate_onnx_parity(
        model=model,
        onnx_path=onnx_file,
        test_cases=boundary_cases,
        tolerance_atol=1.0e-5,
    )

    assert val_result.passed is True
    assert val_result.test_case_results[0].num_options == 1
    assert val_result.test_case_results[1].num_options == 64


def test_exported_graph_computes_each_question_with_its_input_type(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """エクスポートしたグラフが、型付きヘッドを通り、各質問を入力の型で計算することを検証する。

    検証項目:
    - FiLM の埋め込みがグラフの初期化子にあり、外した専用ヘッドの重みが無いこと。
    - トレースと違うバッチサイズと型の組み合わせで、同じ型を指定した PyTorch の出力と一致すること。
    - 型の番号を変えると、どの行の出力も変わること。
    """
    model, _ = lightweight_model_and_tokenizer
    assert isinstance(model.decision_head, FiLMTypedDecisionHead)
    torch.manual_seed(0)
    with torch.no_grad():
        model.decision_head.type_film.weight.normal_(std=0.5)

    onnx_file = tmp_path / "typed_model.onnx"
    # 型の並びと件数をトレース時と変えて推論し、入力の値が定数としてグラフに入らないことを確かめる。
    export_onnx_model(model=model, output_path=onnx_file)

    graph = onnx.load_model(str(onnx_file)).graph
    initializer_names = [i.name for i in graph.initializer]
    assert "decision_head.type_film.weight" in initializer_names
    assert not [
        name
        for name in initializer_names
        if any(old in name for old in ("choice_head", "score_head", "noul_head"))
    ]

    input_ids = torch.randint(0, 1000, (4, 24))
    attention_mask = torch.ones((4, 24), dtype=torch.long)
    op_indices = torch.tensor([[2, 8, 14], [3, 9, -1], [4, 10, 16], [5, 11, 17]])
    session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    type_names = {type_id: q.value for q, type_id in QUESTION_TYPE_IDS.items()}

    outputs: dict[tuple[int, ...], np.ndarray] = {}
    for type_ids in [(0, 0, 0, 0), (0, 1, 2, 0), (1, 2, 0, 1), (2, 0, 1, 2)]:
        onnx_logits = session.run(
            [TENSOR_LOGITS],
            {
                TENSOR_INPUT_IDS: input_ids.numpy(),
                TENSOR_ATTENTION_MASK: attention_mask.numpy(),
                TENSOR_OP_INDICES: op_indices.numpy(),
                TENSOR_QUESTION_TYPE: np.array(type_ids, dtype=np.int64),
            },
        )[0]
        assert isinstance(onnx_logits, np.ndarray)

        with torch.no_grad():
            expected = model(
                input_ids,
                attention_mask,
                op_indices,
                [type_names[type_id] for type_id in type_ids],
            ).numpy()
        np.testing.assert_allclose(onnx_logits, expected, rtol=0.0, atol=1e-5)
        outputs[type_ids] = onnx_logits

    for row in range(4):
        assert not np.allclose(
            outputs[(0, 1, 2, 0)][row],
            outputs[(1, 2, 0, 1)][row],
            rtol=0.0,
            atol=1e-3,
        ), row


def test_parity_validation_feeds_mixed_question_types(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """パリティ検証が、3 つの型を混ぜた同じ型の番号を PyTorch と ORT に渡すことを検証する。

    0 で初期化した FiLM のままでは、ORT に違う番号を渡しても出力が一致するため、乱数にする。
    """
    model, _ = lightweight_model_and_tokenizer
    assert isinstance(model.decision_head, FiLMTypedDecisionHead)
    torch.manual_seed(0)
    with torch.no_grad():
        model.decision_head.type_film.weight.normal_(std=0.5)
    onnx_file = tmp_path / "model.onnx"
    export_onnx_model(model=model, output_path=onnx_file)

    received: list[torch.Tensor] = []

    def record_question_type(module: torch.nn.Module, args: tuple[object, ...]) -> None:
        received.append(cast(torch.Tensor, args[3]))

    handle = model.register_forward_pre_hook(record_question_type)
    try:
        val_result = validate_onnx_parity(
            model=model,
            onnx_path=onnx_file,
            test_cases=[("混在バッチ", 3, 32, 2), ("単一質問", 1, 32, 2)],
        )
    finally:
        handle.remove()

    assert val_result.passed is True
    assert [t.shape for t in received] == [(3,), (1,)]
    assert sorted(received[0].tolist()) == [0, 1, 2]
    # 件数が 1 のケースも、先頭のケースと違う型から始まる。
    assert received[1].tolist() == [1]


def test_artifact_bundle_creation(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """成果物バンドルが完全なファイル一式を生成するか検証する。

    検証項目:
    - model.onnx, tokenizer.json, tokenizer_config.json, config.json, calibration.json, export_metadata.json が存在すること。
    - calibration.json に契約の版と、配置した model.onnx の SHA-256 が記録されていること。
    - export_metadata.json に環境情報および検証サマリーが正しく記録されていること。
    """
    model, tokenizer = lightweight_model_and_tokenizer
    onnx_file = tmp_path / "src_model.onnx"
    export_onnx_model(model=model, output_path=onnx_file)

    val_result = validate_onnx_parity(
        model=model,
        onnx_path=onnx_file,
        test_cases=[("簡易テスト", 1, 32, 2)],
    )

    bundle_dir = tmp_path / "bundle_output"
    create_artifact_bundle(
        output_dir=bundle_dir,
        onnx_path=onnx_file,
        tokenizer=tokenizer,
        backbone=model.backbone,
        calibration_path=None,
        validation_result=val_result,
    )

    expected_files = [
        "model.onnx",
        "tokenizer.json",
        "tokenizer_config.json",
        "config.json",
        "calibration.json",
        "export_metadata.json",
    ]

    for fname in expected_files:
        target_file = bundle_dir / fname
        assert target_file.exists(), f"ファイルが存在しません: {fname}。"

    calibration = json.loads(
        (bundle_dir / "calibration.json").read_text(encoding="utf-8")
    )
    assert calibration["contract_version"] == "2.0"
    assert (
        calibration["model_sha256"]
        == hashlib.sha256((bundle_dir / "model.onnx").read_bytes()).hexdigest()
    )

    metadata_path = bundle_dir / "export_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert "git_commit" in metadata
    assert "environment" in metadata
    assert metadata["validation_summary"]["passed"] is True
