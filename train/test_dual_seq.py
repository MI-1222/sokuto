"""Dual-Sequence 2セッション分割型アーキテクチャ単体およびエクスポート検証テストスイート。

Cross-Attention、Context-Aware Gating、StateEncoder、QueryEvaluator、および
ONNX デュアルグラフエクスポートと ONNX Runtime パリティ (Atol <= 1e-4) を網羅的に検証する。
"""

import inspect
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedTokenizerFast

from contract import (
    DEFAULT_MASK_VALUE,
    TENSOR_ATTENTION_MASK,
    TENSOR_INPUT_IDS,
    TENSOR_OP_INDICES,
    TENSOR_QUERY_IDS,
    TENSOR_QUERY_MASK,
    TENSOR_QUESTION_TYPE,
    TENSOR_STATE_HIDDEN_STATES,
    TENSOR_STATE_MASK,
    TOKEN_OPTION_MARKER,
)
from export.export_dual import export_dual_models
from models.decision_head import FiLMTypedDecisionHead
from models.dual_seq import (
    AnchorPoolingLayer,
    ContextAwareGating,
    CrossAttentionBlock,
    CrossAttentionStack,
    DualSeqDecisionModel,
    SokutoQueryEvaluator,
    SokutoStateEncoder,
)


@pytest.fixture
def lightweight_dual_models(
    tmp_path: Path,
) -> tuple[SokutoStateEncoder, SokutoQueryEvaluator, PreTrainedTokenizerFast]:
    """テスト用の軽量バックボーンを持つ StateEncoder と QueryEvaluator を準備するフィクスチャ。

    Args:
        tmp_path (Path): pytest 提供の一時ディレクトリ。

    Returns:
        tuple[SokutoStateEncoder, SokutoQueryEvaluator, PreTrainedTokenizerFast]: 軽量モデル群とトークナイザー。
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

    state_encoder = SokutoStateEncoder(backbone=backbone)
    query_evaluator = SokutoQueryEvaluator(
        backbone=backbone,
        hidden_size=64,
        num_cross_heads=4,
        num_cross_layers=2,
        num_sab_heads=4,
        mlp_hidden_size=32,
    )

    state_encoder.eval()
    state_encoder.requires_grad_(False)
    query_evaluator.eval()
    query_evaluator.requires_grad_(False)

    return state_encoder, query_evaluator, tokenizer


def randomize_type_film(query_evaluator: SokutoQueryEvaluator) -> None:
    """型の違いが出力に現れるように、0 で初期化された FiLM の重みを乱数にする。

    Args:
        query_evaluator (SokutoQueryEvaluator): 対象の質問評価エンジン。
    """
    head = query_evaluator.decision_head
    assert isinstance(head, FiLMTypedDecisionHead)
    torch.manual_seed(0)
    with torch.no_grad():
        head.type_film.weight.normal_(std=0.5)


def make_query_inputs(
    state_encoder: SokutoStateEncoder, batch_size: int
) -> dict[str, torch.Tensor]:
    """型の番号を除く、質問評価エンジンの入力を作る。

    末尾の行の最後の候補は -1 (パディング) にする。

    Args:
        state_encoder (SokutoStateEncoder): State の隠れ状態の計算に使うエンコーダ。
        batch_size (int): バッチサイズ。

    Returns:
        dict[str, torch.Tensor]: テンソル名をキーにした入力。
    """
    generator = torch.Generator().manual_seed(1)
    state_ids = torch.randint(0, 100, (batch_size, 24), generator=generator)
    state_mask = torch.ones((batch_size, 24), dtype=torch.long)
    query_ids = torch.randint(0, 100, (batch_size, 16), generator=generator)
    query_mask = torch.ones((batch_size, 16), dtype=torch.long)
    op_indices = torch.tensor([[3, 7, 11]]).repeat(batch_size, 1)
    op_indices[-1, -1] = -1
    with torch.no_grad():
        state_hidden = state_encoder(state_ids, state_mask)
    return {
        TENSOR_QUERY_IDS: query_ids,
        TENSOR_QUERY_MASK: query_mask,
        TENSOR_OP_INDICES: op_indices,
        TENSOR_STATE_HIDDEN_STATES: state_hidden,
        TENSOR_STATE_MASK: state_mask,
    }


def evaluate_query(
    query_evaluator: SokutoQueryEvaluator,
    inputs: dict[str, torch.Tensor],
    question_type: str | list[str] | torch.Tensor,
) -> torch.Tensor:
    """`make_query_inputs` の入力と型の指定で、質問評価エンジンを実行する。

    Args:
        query_evaluator (SokutoQueryEvaluator): 対象の質問評価エンジン。
        inputs (dict[str, torch.Tensor]): テンソル名をキーにした入力。
        question_type (str | list[str] | torch.Tensor): 型の指定。

    Returns:
        torch.Tensor: 候補ロジット `[batch_size, num_options]`。
    """
    with torch.no_grad():
        return query_evaluator(
            inputs[TENSOR_QUERY_IDS],
            inputs[TENSOR_QUERY_MASK],
            inputs[TENSOR_OP_INDICES],
            question_type,
            inputs[TENSOR_STATE_HIDDEN_STATES],
            inputs[TENSOR_STATE_MASK],
        )


def test_cross_attention_block_and_stack() -> None:
    """CrossAttentionBlock および CrossAttentionStack のフォワードと勾配伝播を検証する。"""
    batch_size = 2
    q_len = 8
    s_len = 16
    hidden_size = 32

    block = CrossAttentionBlock(
        hidden_size=hidden_size,
        num_heads=4,
        ffn_dim=64,
        dropout=0.0,
        eps=1e-5,
    )
    stack = CrossAttentionStack(
        hidden_size=hidden_size,
        num_layers=2,
        num_heads=4,
        ffn_dim=64,
        dropout=0.0,
        eps=1e-5,
    )

    q = torch.randn(batch_size, q_len, hidden_size, requires_grad=True)
    kv = torch.randn(batch_size, s_len, hidden_size, requires_grad=True)
    mask = torch.ones(batch_size, s_len, dtype=torch.long)
    mask[:, 10:] = 0

    out_block = block(q, kv, key_mask=mask)
    assert out_block.shape == (batch_size, q_len, hidden_size)
    assert not torch.isnan(out_block).any()

    out_stack = stack(q, kv, key_mask=mask)
    assert out_stack.shape == (batch_size, q_len, hidden_size)
    assert not torch.isnan(out_stack).any()

    loss = out_stack.sum()
    loss.backward()
    assert q.grad is not None
    assert kv.grad is not None


def test_context_aware_gating() -> None:
    """ContextAwareGating の動的融合出力を検証する。"""
    batch_size = 2
    seq_len = 6
    hidden_size = 32

    gating = ContextAwareGating(hidden_size=hidden_size)
    q_h = torch.randn(batch_size, seq_len, hidden_size)
    c_h = torch.randn(batch_size, seq_len, hidden_size)

    fused = gating(q_h, c_h)
    assert fused.shape == (batch_size, seq_len, hidden_size)
    assert not torch.isnan(fused).any()


def test_anchor_pooling_layer() -> None:
    """AnchorPoolingLayer の大域平均射影注入を検証する。"""
    batch_size = 2
    q_len = 8
    s_len = 16
    hidden_size = 32

    layer = AnchorPoolingLayer(hidden_size=hidden_size)
    q_h = torch.randn(batch_size, q_len, hidden_size)
    s_h = torch.randn(batch_size, s_len, hidden_size)
    s_mask = torch.ones(batch_size, s_len, dtype=torch.long)
    s_mask[:, 12:] = 0

    out = layer(q_h, s_h, state_mask=s_mask)
    assert out.shape == (batch_size, q_len, hidden_size)
    assert not torch.isnan(out).any()


def test_dual_seq_e2e_forward(
    lightweight_dual_models: tuple[
        SokutoStateEncoder, SokutoQueryEvaluator, PreTrainedTokenizerFast
    ],
) -> None:
    """StateEncoder と QueryEvaluator の連動フォワードおよびパディング処理を検証する。"""
    state_encoder, query_evaluator, _ = lightweight_dual_models

    batch_size = 2
    state_seq_len = 32
    query_seq_len = 16
    num_options = 3

    state_ids = torch.randint(0, 100, (batch_size, state_seq_len), dtype=torch.long)
    state_mask = torch.ones((batch_size, state_seq_len), dtype=torch.long)
    state_mask[1, 24:] = 0

    query_ids = torch.randint(0, 100, (batch_size, query_seq_len), dtype=torch.long)
    query_mask = torch.ones((batch_size, query_seq_len), dtype=torch.long)

    op_indices = torch.tensor(
        [
            [4, 8, 12],
            [3, 7, -1],
        ],
        dtype=torch.long,
    )

    state_hidden = state_encoder(input_ids=state_ids, attention_mask=state_mask)
    assert state_hidden.shape == (batch_size, state_seq_len, 64)

    logits = query_evaluator(
        query_ids=query_ids,
        query_mask=query_mask,
        op_indices=op_indices,
        question_type=["choice", "score"],
        state_hidden_states=state_hidden,
        state_mask=state_mask,
    )
    assert logits.shape == (batch_size, num_options)
    assert not torch.isnan(logits).any()

    # パディングスロット (-1) が -1e4 でマスクされていることの確認
    assert logits[1, 2].item() == pytest.approx(DEFAULT_MASK_VALUE, rel=1e-3)

    # 統合モデルラッパーの動作確認
    e2e_model = DualSeqDecisionModel(
        state_encoder=state_encoder,
        query_evaluator=query_evaluator,
    )
    e2e_logits = e2e_model(
        state_ids=state_ids,
        state_mask=state_mask,
        query_ids=query_ids,
        query_mask=query_mask,
        op_indices=op_indices,
        question_type=["choice", "score"],
    )
    torch.testing.assert_close(logits, e2e_logits)


def test_query_evaluator_uses_typed_decision_head(
    lightweight_dual_models: tuple[
        SokutoStateEncoder, SokutoQueryEvaluator, PreTrainedTokenizerFast
    ],
) -> None:
    """質問評価エンジンが単一モデルと同じ型付きヘッドを持ち、専用の Choice ヘッドを持たないことを検証する。"""
    _, query_evaluator, _ = lightweight_dual_models

    assert isinstance(query_evaluator.decision_head, FiLMTypedDecisionHead)
    weight_names = list(query_evaluator.state_dict())
    assert "decision_head.type_film.weight" in weight_names
    assert not [n for n in weight_names if n.startswith(("sab.", "choice_head."))]


def test_query_evaluator_requires_question_type(
    lightweight_dual_models: tuple[
        SokutoStateEncoder, SokutoQueryEvaluator, PreTrainedTokenizerFast
    ],
) -> None:
    """型を省略した呼び出しがエラーになることを検証する。"""
    state_encoder, query_evaluator, _ = lightweight_dual_models
    inputs = make_query_inputs(state_encoder, batch_size=2)
    forward = cast(Callable[..., torch.Tensor], query_evaluator)

    with pytest.raises(TypeError, match="state_mask"):
        forward(
            inputs[TENSOR_QUERY_IDS],
            inputs[TENSOR_QUERY_MASK],
            inputs[TENSOR_OP_INDICES],
            inputs[TENSOR_STATE_HIDDEN_STATES],
            inputs[TENSOR_STATE_MASK],
        )


@pytest.mark.parametrize(
    ("question_type", "message"),
    [
        (None, "choice, score, noul"),
        ("", "choice, score, noul"),
        ([None, "choice"], "choice, score, noul"),
        ("unknown", "choice, score, noul"),
        (["choice"], "バッチサイズ"),
        (["choice", "score", "noul"], "バッチサイズ"),
        (torch.tensor([0.0, 1.0]), "int64"),
        (torch.tensor([0]), "int64"),
    ],
    ids=[
        "none",
        "empty",
        "list_with_none",
        "unknown_name",
        "short_list",
        "long_list",
        "float_tensor",
        "short_tensor",
    ],
)
def test_query_evaluator_rejects_invalid_question_type(
    lightweight_dual_models: tuple[
        SokutoStateEncoder, SokutoQueryEvaluator, PreTrainedTokenizerFast
    ],
    question_type: object,
    message: str,
) -> None:
    """未知の型や、件数と dtype の違う型の指定がエラーになることを検証する。"""
    state_encoder, query_evaluator, _ = lightweight_dual_models
    inputs = make_query_inputs(state_encoder, batch_size=2)

    with pytest.raises(ValueError, match=message):
        evaluate_query(query_evaluator, inputs, cast(torch.Tensor, question_type))


def test_query_evaluator_computes_each_row_with_its_type(
    lightweight_dual_models: tuple[
        SokutoStateEncoder, SokutoQueryEvaluator, PreTrainedTokenizerFast
    ],
) -> None:
    """型が混ざったバッチの各行を、その行の型で計算することを検証する。

    検証項目:
    - 型名のリストと、型の番号のテンソルの出力が一致すること。
    - 各行が、その行だけを同じ型で推論した結果と一致すること。
    - 型の並びを変えると、どの行の出力も変わること。
    """
    state_encoder, query_evaluator, _ = lightweight_dual_models
    randomize_type_film(query_evaluator)
    inputs = make_query_inputs(state_encoder, batch_size=3)
    type_names = ["choice", "score", "noul"]

    logits = evaluate_query(query_evaluator, inputs, type_names)
    torch.testing.assert_close(
        logits, evaluate_query(query_evaluator, inputs, torch.tensor([0, 1, 2]))
    )

    for row, type_name in enumerate(type_names):
        single = {name: tensor[row : row + 1] for name, tensor in inputs.items()}
        torch.testing.assert_close(
            logits[row : row + 1],
            evaluate_query(query_evaluator, single, type_name),
            rtol=0.0,
            atol=1e-5,
        )

    rotated = evaluate_query(query_evaluator, inputs, ["score", "noul", "choice"])
    for row in range(3):
        assert not torch.allclose(logits[row], rotated[row], rtol=0.0, atol=1e-3), row


def test_dual_seq_model_passes_question_type(
    lightweight_dual_models: tuple[
        SokutoStateEncoder, SokutoQueryEvaluator, PreTrainedTokenizerFast
    ],
) -> None:
    """統合モデルが、指定した型を質問評価エンジンに渡すことを検証する。"""
    state_encoder, query_evaluator, _ = lightweight_dual_models
    randomize_type_film(query_evaluator)
    model = DualSeqDecisionModel(
        state_encoder=state_encoder, query_evaluator=query_evaluator
    )
    state_ids = torch.randint(0, 100, (3, 24))
    state_mask = torch.ones((3, 24), dtype=torch.long)
    query_ids = torch.randint(0, 100, (3, 16))
    query_mask = torch.ones((3, 16), dtype=torch.long)
    op_indices = torch.tensor([[3, 7, 11]]).repeat(3, 1)
    type_names = ["noul", "choice", "score"]

    with torch.no_grad():
        logits = model(
            state_ids, state_mask, query_ids, query_mask, op_indices, type_names
        )
        expected = query_evaluator(
            query_ids,
            query_mask,
            op_indices,
            type_names,
            state_encoder(state_ids, state_mask),
            state_mask,
        )

    torch.testing.assert_close(logits, expected)


@pytest.mark.parametrize(
    "model_class",
    [SokutoQueryEvaluator, DualSeqDecisionModel],
    ids=["query_evaluator", "dual_seq_model"],
)
def test_dual_seq_forward_question_type_has_no_default(
    model_class: type[SokutoQueryEvaluator] | type[DualSeqDecisionModel],
) -> None:
    """分離構成の forward の `question_type` に既定値が無いことを検証する。"""
    parameter = inspect.signature(model_class.forward).parameters["question_type"]

    assert parameter.default is inspect.Parameter.empty


def test_dual_seq_model_rejects_omitted_question_type(
    lightweight_dual_models: tuple[
        SokutoStateEncoder, SokutoQueryEvaluator, PreTrainedTokenizerFast
    ],
) -> None:
    """統合モデルで、型を省略した呼び出しがエラーになることを検証する。"""
    state_encoder, query_evaluator, _ = lightweight_dual_models
    model = DualSeqDecisionModel(
        state_encoder=state_encoder, query_evaluator=query_evaluator
    )
    inputs = make_query_inputs(state_encoder, batch_size=2)
    forward = cast(Callable[..., torch.Tensor], model)

    with pytest.raises(TypeError, match="question_type"):
        forward(
            torch.randint(0, 100, (2, 24)),
            torch.ones((2, 24), dtype=torch.long),
            inputs[TENSOR_QUERY_IDS],
            inputs[TENSOR_QUERY_MASK],
            inputs[TENSOR_OP_INDICES],
        )


@pytest.mark.parametrize(
    "question_type",
    [None, "", [None, "choice"]],
    ids=["none", "empty", "list_with_none"],
)
def test_dual_seq_model_rejects_unspecified_question_type(
    lightweight_dual_models: tuple[
        SokutoStateEncoder, SokutoQueryEvaluator, PreTrainedTokenizerFast
    ],
    question_type: object,
) -> None:
    """統合モデルで、型を指定していない値が、Choice に読み替えられずエラーになることを検証する。"""
    state_encoder, query_evaluator, _ = lightweight_dual_models
    model = DualSeqDecisionModel(
        state_encoder=state_encoder, query_evaluator=query_evaluator
    )
    inputs = make_query_inputs(state_encoder, batch_size=2)
    forward = cast(Callable[..., torch.Tensor], model)

    with pytest.raises(ValueError, match="choice, score, noul"):
        forward(
            torch.randint(0, 100, (2, 24)),
            torch.ones((2, 24), dtype=torch.long),
            inputs[TENSOR_QUERY_IDS],
            inputs[TENSOR_QUERY_MASK],
            inputs[TENSOR_OP_INDICES],
            question_type,
        )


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
