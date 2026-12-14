"""State と質問を分けた構成のエクスポート (`export/export_dual.py`) のテスト。

2 つの ONNX のグラフの入出力と、PyTorch との数値の一致を確かめる。
"""

from pathlib import Path
from typing import cast

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from transformers import PreTrainedTokenizerFast

from contract import (
    TENSOR_ATTENTION_MASK,
    TENSOR_INPUT_IDS,
    TENSOR_OP_INDICES,
    TENSOR_QUERY_IDS,
    TENSOR_QUERY_MASK,
    TENSOR_QUESTION_TYPE,
    TENSOR_STATE_HIDDEN_STATES,
    TENSOR_STATE_MASK,
)
from export.export_dual import export_dual_models
from models.dual_seq import (
    SokutoQueryEvaluator,
    SokutoStateEncoder,
)
from testing.dual_seq import randomize_type_film


def test_export_dual_models_and_parity(
    lightweight_dual_models: tuple[
        SokutoStateEncoder, SokutoQueryEvaluator, PreTrainedTokenizerFast
    ],
    tmp_path: Path,
) -> None:
    """2 つのグラフの ONNX エクスポート、入出力の契約、ORT との数値パリティを検証する。

    検証項目:
    - 質問側の入力が `question_type` (int64、`[batch_size]`) を含む 6 つであること。
    - 質問側の `metadata_props` の `sokuto.contract_version` が `2.0` で、State 側には無いこと。
    - トレースと違うバッチサイズ、系列長、候補数、型の並びで、PyTorch の出力と一致すること。
    - 型の番号を変えると、どの行の出力も変わること。
    """
    state_encoder, query_evaluator, _ = lightweight_dual_models
    # FiLM が 0 のままでは、パリティ検証が ORT に違う型を渡しても出力が一致する。
    randomize_type_film(query_evaluator)
    out_dir = tmp_path / "dual_export"

    state_onnx, query_onnx = export_dual_models(
        state_encoder=state_encoder,
        query_evaluator=query_evaluator,
        output_dir=out_dir,
        opset_version=18,
        dummy_state_seq_len=24,
        dummy_query_seq_len=16,
        dummy_num_options=3,
        verify_parity=True,
        atol=1e-4,
    )

    assert state_onnx.exists()
    assert query_onnx.exists()

    # 1. StateEncoder トポロジー・契約検査
    state_proto = onnx.load_model(str(state_onnx))
    state_inputs = [inp.name for inp in state_proto.graph.input]
    assert TENSOR_INPUT_IDS in state_inputs
    assert TENSOR_ATTENTION_MASK in state_inputs
    state_outputs = [out.name for out in state_proto.graph.output]
    assert TENSOR_STATE_HIDDEN_STATES in state_outputs
    state_metadata = {prop.key: prop.value for prop in state_proto.metadata_props}
    assert "sokuto.contract_version" not in state_metadata

    # 2. QueryEvaluator トポロジー・契約検査。定数の変更も検出するため、名前は値を直接書く。
    query_proto = onnx.load_model(str(query_onnx))
    assert [inp.name for inp in query_proto.graph.input] == [
        "query_ids",
        "query_mask",
        "op_indices",
        "question_type",
        "state_hidden_states",
        "state_mask",
    ]
    question_type_type = query_proto.graph.input[3].type.tensor_type
    assert question_type_type.elem_type == onnx.TensorProto.INT64
    assert [dim.dim_param for dim in question_type_type.shape.dim] == ["batch_size"]

    assert [out.name for out in query_proto.graph.output] == ["logits"]
    logits_type = query_proto.graph.output[0].type.tensor_type
    assert logits_type.elem_type == onnx.TensorProto.FLOAT
    assert [dim.dim_param for dim in logits_type.shape.dim] == [
        "batch_size",
        "num_options",
    ]

    query_metadata = {prop.key: prop.value for prop in query_proto.metadata_props}
    assert query_metadata.get("sokuto.contract_version") == "2.0"

    initializer_names = [i.name for i in query_proto.graph.initializer]
    assert "decision_head.type_film.weight" in initializer_names

    # 3. 動的軸での推論パリティ検証
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    sess_state = ort.InferenceSession(str(state_onnx), sess_options=opts)
    sess_query = ort.InferenceSession(str(query_onnx), sess_options=opts)

    cases = [
        (1, 40, 20, 4, [1]),
        (2, 40, 20, 4, [2, 0]),
        (5, 18, 12, 2, [0, 2, 1, 1, 0]),
    ]
    for batch, state_len, query_len, num_options, type_ids in cases:
        state_ids = torch.randint(0, 100, (batch, state_len), dtype=torch.long)
        state_mask = torch.ones((batch, state_len), dtype=torch.long)
        query_ids = torch.randint(0, 100, (batch, query_len), dtype=torch.long)
        query_mask = torch.ones((batch, query_len), dtype=torch.long)
        op_indices = (torch.arange(num_options) * 2 + 1).repeat(batch, 1)
        op_indices[-1, -1] = -1
        question_type = torch.tensor(type_ids, dtype=torch.long)

        # PyTorch Eager 実行
        with torch.no_grad():
            pt_state_hidden = state_encoder(state_ids, state_mask)
            pt_logits = query_evaluator(
                query_ids,
                query_mask,
                op_indices,
                question_type,
                pt_state_hidden,
                state_mask,
            )

        # ONNX Runtime 実行 (StateEncoder)
        ort_state_out = sess_state.run(
            None,
            {
                TENSOR_INPUT_IDS: state_ids.numpy(),
                TENSOR_ATTENTION_MASK: state_mask.numpy(),
            },
        )[0]
        torch.testing.assert_close(
            pt_state_hidden,
            torch.from_numpy(ort_state_out),
            atol=1e-4,
            rtol=1e-4,
        )

        # ONNX Runtime 実行 (QueryEvaluator)
        query_feed = {
            TENSOR_QUERY_IDS: query_ids.numpy(),
            TENSOR_QUERY_MASK: query_mask.numpy(),
            TENSOR_OP_INDICES: op_indices.numpy(),
            TENSOR_QUESTION_TYPE: question_type.numpy(),
            TENSOR_STATE_HIDDEN_STATES: ort_state_out,
            TENSOR_STATE_MASK: state_mask.numpy(),
        }
        ort_query_out = sess_query.run(None, query_feed)[0]
        assert isinstance(ort_query_out, np.ndarray)
        torch.testing.assert_close(
            pt_logits,
            torch.from_numpy(ort_query_out),
            atol=1e-4,
            rtol=1e-4,
        )

        query_feed[TENSOR_QUESTION_TYPE] = ((question_type + 1) % 3).numpy()
        shifted_out = sess_query.run(None, query_feed)[0]
        assert isinstance(shifted_out, np.ndarray)
        for row in range(batch):
            assert not np.allclose(
                ort_query_out[row], shifted_out[row], rtol=0.0, atol=1e-3
            ), (batch, row)


def test_export_dual_models_traces_with_mixed_types_and_padded_options(
    lightweight_dual_models: tuple[
        SokutoStateEncoder, SokutoQueryEvaluator, PreTrainedTokenizerFast
    ],
    tmp_path: Path,
) -> None:
    """引数を省いたエクスポートが、条件を満たすダミー入力でトレースすることを検証する。

    検証項目:
    - 質問評価エンジンに渡るバッチが 2 行以上であること。
    - 型の番号に 0、1、2 の全てがあること。
    - `op_indices` に -1 があること。
    """
    state_encoder, query_evaluator, _ = lightweight_dual_models
    received: list[tuple[object, ...]] = []

    def record_inputs(module: torch.nn.Module, args: tuple[object, ...]) -> None:
        received.append(args)

    handle = query_evaluator.register_forward_pre_hook(record_inputs)
    try:
        export_dual_models(
            state_encoder=state_encoder,
            query_evaluator=query_evaluator,
            output_dir=tmp_path,
            verify_parity=False,
        )
    finally:
        handle.remove()

    assert received
    for args in received:
        op_indices = cast(torch.Tensor, args[2])
        question_type = cast(torch.Tensor, args[3])
        assert op_indices.shape[0] > 1
        assert bool((op_indices == -1).any())
        assert set(question_type.tolist()) == {0, 1, 2}


@pytest.mark.parametrize(
    ("batch_size", "query_seq_len", "num_options", "message"),
    [
        (1, 16, 3, "バッチサイズ"),
        (2, 16, 3, "バッチサイズ"),
        (3, 16, 1, "候補数"),
        (3, 3, 3, "系列長"),
    ],
    ids=["batch_1", "batch_2", "options_1", "sequence_equal_options"],
)
def test_export_dual_models_rejects_too_small_dummy_inputs(
    lightweight_dual_models: tuple[
        SokutoStateEncoder, SokutoQueryEvaluator, PreTrainedTokenizerFast
    ],
    tmp_path: Path,
    batch_size: int,
    query_seq_len: int,
    num_options: int,
    message: str,
) -> None:
    """型の混在やパディングを作れない大きさをエラーにし、ONNX を 1 つも書き出さないことを検証する。"""
    state_encoder, query_evaluator, _ = lightweight_dual_models

    with pytest.raises(ValueError, match=message):
        export_dual_models(
            state_encoder=state_encoder,
            query_evaluator=query_evaluator,
            output_dir=tmp_path,
            dummy_batch_size=batch_size,
            dummy_query_seq_len=query_seq_len,
            dummy_num_options=num_options,
        )

    assert not list(tmp_path.glob("*.onnx"))
