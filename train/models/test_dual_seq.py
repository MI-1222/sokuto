"""State と質問を分けた構成のモデル (`models/dual_seq.py`) のテスト。

交差注意、文脈によるゲート、アンカーのプーリング、State の符号化器と質問の評価器、
質問の型の受け渡しを確かめる。
"""

import inspect
from collections.abc import Callable
from typing import cast

import pytest
import torch
from transformers import PreTrainedTokenizerFast

from contract import (
    DEFAULT_MASK_VALUE,
    TENSOR_OP_INDICES,
    TENSOR_QUERY_IDS,
    TENSOR_QUERY_MASK,
    TENSOR_STATE_HIDDEN_STATES,
    TENSOR_STATE_MASK,
)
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
from testing.dual_seq import randomize_type_film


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
