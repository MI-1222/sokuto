"""デシジョンヘッドおよび Jev 統合モデルの単体テストモジュール。"""

import inspect
import warnings
from collections.abc import Callable
from itertools import combinations
from pathlib import Path
from typing import Any, cast

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, ModernBertConfig, ModernBertModel

from contract import DEFAULT_MASK_VALUE
from data.schema import QuestionType
from export.exporter import DEFAULT_OPSET_VERSION
from models.decision_head import (
    NUM_QUESTION_TYPES,
    QUESTION_TYPE_IDS,
    ChoiceHead,
    FiLMTypedDecisionHead,
    JevDecisionModel,
    OptionGatherLayer,
    PerTypeDecisionHead,
    SetAttentionBlock,
    TypedDecisionHead,
)


def test_option_gather_layer() -> None:
    """OptionGatherLayer が指定インデックスのベクトルを正確に抽出するか検証する。

    検証項目:
    - 隠れ状態テンソル `[batch_size, seq_len, hidden_size]` から、
      `op_indices` で指定された位置のベクトルが漏れなく抽出されること。
    - `-1` のパディング位置がゼロベクトルでマスクされること。
    """
    gather_layer = OptionGatherLayer()

    batch_size = 2
    seq_len = 5
    hidden_size = 4

    hidden_states = torch.arange(
        batch_size * seq_len * hidden_size, dtype=torch.float32
    ).view(batch_size, seq_len, hidden_size)

    op_indices = torch.tensor([[1, 4, -1], [0, 3, 2]], dtype=torch.long)
    extracted = gather_layer(hidden_states, op_indices)

    assert extracted.shape == (2, 3, 4)
    assert torch.equal(extracted[0, 0], hidden_states[0, 1])
    assert torch.equal(extracted[0, 1], hidden_states[0, 4])
    # -1 の位置はゼロベクトル
    assert torch.equal(extracted[0, 2], torch.zeros(4))
    assert torch.equal(extracted[1, 0], hidden_states[1, 0])
    assert torch.equal(extracted[1, 1], hidden_states[1, 3])
    assert torch.equal(extracted[1, 2], hidden_states[1, 2])


def test_set_attention_block_permutation_equivariance() -> None:
    """SetAttentionBlock が提示順序に対して置換同変性 (Permutation Equivariance) を保持するか検証する。

    Mathematical Specification:
    任意の置換 $\\Pi$ に対し、$\\text{SAB}(\\Pi X) = \\Pi \\text{SAB}(X)$ が厳密に成立すること。
    """
    hidden_size = 64
    sab = SetAttentionBlock(hidden_size=hidden_size, num_heads=4, dropout=0.0)
    sab.eval()

    batch_size = 2
    num_options = 5
    option_vectors = torch.randn(batch_size, num_options, hidden_size)

    # 置換インデックスの作成 (例: [3, 0, 4, 1, 2])
    perm = torch.tensor([3, 0, 4, 1, 2])
    perm_vectors = option_vectors[:, perm, :]

    with torch.no_grad():
        out_orig = sab(option_vectors)
        out_perm = sab(perm_vectors)

    # 元の出力の置換と、置換入力の出力が一致するか確認
    out_orig_permuted = out_orig[:, perm, :]
    assert torch.allclose(out_orig_permuted, out_perm, atol=1e-5, rtol=1e-5)


def test_set_attention_block_padding_mask() -> None:
    """SetAttentionBlock が無効パディング候補を安全に遮断し、NaN を生じさせないか検証する。"""
    hidden_size = 32
    sab = SetAttentionBlock(hidden_size=hidden_size, num_heads=2)
    sab.eval()

    batch_size = 2
    num_options = 4
    option_vectors = torch.randn(batch_size, num_options, hidden_size)
    op_mask = torch.tensor(
        [[True, True, False, False], [True, True, True, False]], dtype=torch.bool
    )

    out = sab(option_vectors, op_mask=op_mask)
    assert out.shape == (batch_size, num_options, hidden_size)
    assert not torch.isnan(out).any()

    # 無効位置はゼロベクトル
    assert torch.equal(out[0, 2], torch.zeros(hidden_size))
    assert torch.equal(out[0, 3], torch.zeros(hidden_size))
    assert torch.equal(out[1, 3], torch.zeros(hidden_size))


def test_decision_head_shape() -> None:
    """ChoiceHead / DecisionHead が `[batch_size, num_options]` のロジットを出力するか検証する。"""
    hidden_size = 64
    head = ChoiceHead(hidden_size=hidden_size, mlp_hidden_size=32)

    batch_size = 3
    num_options = 4
    option_vectors = torch.randn(batch_size, num_options, hidden_size)

    logits = head(option_vectors)
    assert logits.shape == (batch_size, num_options)


def test_jev_decision_model_forward_and_backward() -> None:
    """軽量バックボーンを用いた JevDecisionModel のフォワード・バックワード検証。

    検証項目:
    - 出力テンソル形状が `[batch_size, num_options]` となること。
    - Choice, Score, Noul の各タスクで正常にフォワード計算できること。
    - 損失のスカラーサムからバックワードを実行した際に、ヘッドおよびバックボーンに勾配が正常に逆伝播すること。
    """
    config = AutoConfig.from_pretrained("answerdotai/ModernBERT-base")
    config.num_hidden_layers = 2
    config.hidden_size = 128
    config.intermediate_size = 256
    config.num_attention_heads = 4

    backbone = AutoModel.from_config(config)
    model = JevDecisionModel(backbone=backbone, mlp_hidden_size=64)

    batch_size = 2
    seq_len = 16
    num_options = 3

    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
    op_indices = torch.tensor([[2, 6, 10], [1, 5, -1]], dtype=torch.long)

    # 1. Choice タスク
    logits_choice = model(input_ids, attention_mask, op_indices, question_type="choice")
    assert logits_choice.shape == (batch_size, num_options)
    # パディング位置のマスク値確認 (-1e4)
    assert logits_choice[1, 2].item() <= -9999.0

    # 2. Score タスク。
    logits_score = model(input_ids, attention_mask, op_indices, question_type="score")
    assert logits_score.shape == (batch_size, num_options)

    # 3. Noul タスク
    logits_noul = model(
        input_ids, attention_mask, op_indices[:, :2], question_type="noul"
    )
    assert logits_noul.shape == (batch_size, 2)

    # バックワード勾配伝播の検証
    loss = logits_choice.sum() + logits_score.sum() + logits_noul.sum()
    loss.backward()

    assert isinstance(model.decision_head, FiLMTypedDecisionHead)
    assert model.decision_head.type_film.weight.grad is not None
    assert model.decision_head.option_scorer.dense.weight.grad is not None
    assert model.decision_head.sab.q_proj.weight.grad is not None
    assert backbone.embeddings.tok_embeddings.weight.grad is not None


def test_jev_decision_model_mixed_batch_forward_and_backward() -> None:
    """混在バッチ (Choice, Score, Noul) に対する JevDecisionModel の計算および勾配伝播を検証する。

    検証項目:
    - 異なる質問種別が混在するリストが渡された際、形状 `[batch_size, max_options]` でロジットが出力されること。
    - パディング領域が正しく負の無限大代替値でマスクされること。
    - バックワード時に、FiLM の埋め込みの 3 つの型の行と、SAB、MLP に勾配が流れること。
    """
    config = AutoConfig.from_pretrained("answerdotai/ModernBERT-base")
    config.num_hidden_layers = 2
    config.hidden_size = 64
    config.intermediate_size = 128
    config.num_attention_heads = 4

    backbone = AutoModel.from_config(config)
    model = JevDecisionModel(backbone=backbone, mlp_hidden_size=32)

    batch_size = 3
    seq_len = 16
    max_options = 4

    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
    # サンプル0: Choice (4候補), サンプル1: Score (3段階, 4つ目はパディング), サンプル2: Noul (2候補, 3,4つ目はパディング)
    op_indices = torch.tensor(
        [
            [1, 3, 5, 7],
            [2, 4, 6, -1],
            [1, 5, -1, -1],
        ],
        dtype=torch.long,
    )
    op_mask = op_indices != -1
    question_types = ["choice", "score", "noul"]

    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        op_indices=op_indices,
        op_mask=op_mask,
        question_type=question_types,
    )

    assert logits.shape == (batch_size, max_options)

    # パディング位置のマスク値確認
    assert logits[1, 3].item() <= -9999.0
    assert logits[2, 2].item() <= -9999.0
    assert logits[2, 3].item() <= -9999.0

    # 勾配逆伝播の検証
    valid_logits_sum = logits[0, :4].sum() + logits[1, :3].sum() + logits[2, :2].sum()
    valid_logits_sum.backward()

    assert isinstance(model.decision_head, FiLMTypedDecisionHead)
    film_grad = model.decision_head.type_film.weight.grad
    assert film_grad is not None
    assert (film_grad.abs().sum(dim=1) > 0).all()
    assert model.decision_head.option_scorer.dense.weight.grad is not None
    assert model.decision_head.sab.q_proj.weight.grad is not None
    assert backbone.embeddings.tok_embeddings.weight.grad is not None


@pytest.fixture(scope="module")
def tiny_model() -> JevDecisionModel:
    """型の指定の検査に使う、層を減らしたランダム初期化のモデル。

    設定をローカルで組み立てるため、Hugging Face Hub への接続やキャッシュは要らない。
    """
    config = ModernBertConfig(
        num_hidden_layers=1,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
    )

    model = JevDecisionModel(backbone=ModernBertModel(config), mlp_hidden_size=16)
    return model.eval()


def _tiny_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """2 件分の入力 (`input_ids`, `attention_mask`, `op_indices`) を作る。"""
    input_ids = torch.arange(32).reshape(2, 16)
    attention_mask = torch.ones((2, 16), dtype=torch.long)
    op_indices = torch.tensor([[2, 6, 10], [1, 5, -1]], dtype=torch.long)
    return input_ids, attention_mask, op_indices


def test_jev_decision_model_question_type_has_no_default() -> None:
    """forward の `question_type` に既定値が無く、省略できないことを検証する。"""
    parameter = inspect.signature(JevDecisionModel.forward).parameters["question_type"]

    assert parameter.default is inspect.Parameter.empty


def test_jev_decision_model_rejects_omitted_question_type(
    tiny_model: JevDecisionModel,
) -> None:
    """`question_type` を省略した呼び出しがエラーになることを検証する。"""
    with pytest.raises(TypeError, match="question_type"):
        tiny_model(*_tiny_inputs())


@pytest.mark.parametrize(
    "question_type",
    [
        None,
        "",
        "unknown",
        " choice",
        0,
        [None, "choice"],
        ["choice", "unknown"],
        ("score", ""),
    ],
    ids=[
        "none",
        "empty",
        "unknown",
        "leading_space",
        "integer",
        "list_with_none",
        "list_with_unknown",
        "tuple_with_empty",
    ],
)
def test_jev_decision_model_rejects_invalid_question_type(
    tiny_model: JevDecisionModel,
    question_type: Any,
) -> None:
    """型として解釈できない値が、Choice に読み替えられずエラーになることを検証する。"""
    with pytest.raises(ValueError, match="質問の型"):
        tiny_model(*_tiny_inputs(), question_type)


@pytest.mark.parametrize(
    "question_type",
    [None, ["choice"]],
    ids=["invalid_value", "length_mismatch"],
)
def test_jev_decision_model_rejects_question_type_before_backbone(
    tiny_model: JevDecisionModel,
    question_type: Any,
) -> None:
    """型の指定が誤っている場合に、バックボーンを呼ぶ前にエラーになることを検証する。"""
    calls: list[nn.Module] = []

    def record_call(module: nn.Module, args: Any) -> None:
        calls.append(module)

    handle = tiny_model.backbone.register_forward_pre_hook(record_call)
    try:
        with pytest.raises(ValueError):
            tiny_model(*_tiny_inputs(), question_type)
        assert calls == []

        # 正しい指定では呼ばれることを確かめ、記録の仕組みが働いていることを保証する。
        with torch.no_grad():
            tiny_model(*_tiny_inputs(), "choice")
        assert len(calls) == 1
    finally:
        handle.remove()


@pytest.mark.parametrize(
    "question_types",
    [[], ["choice"], ["choice", "score", "noul"]],
    ids=["empty", "shorter", "longer"],
)
def test_jev_decision_model_rejects_question_type_length_mismatch(
    tiny_model: JevDecisionModel,
    question_types: list[str],
) -> None:
    """型のリストの件数がバッチサイズと違う場合にエラーになることを検証する。"""
    with pytest.raises(ValueError, match="バッチサイズ"):
        tiny_model(*_tiny_inputs(), question_types)


@pytest.mark.parametrize("question_type", list(QuestionType), ids=lambda q: q.value)
def test_jev_decision_model_accepts_question_type_spellings(
    tiny_model: JevDecisionModel,
    question_type: QuestionType,
) -> None:
    """列挙値、小文字と大文字の文字列、リストの指定が同じロジットになることを検証する。"""
    input_ids, attention_mask, op_indices = _tiny_inputs()
    # Noul は 2 候補のため、全ての型で比べられるように候補を 2 つにする。
    op_indices = op_indices[:, :2]

    with torch.no_grad():
        expected = tiny_model(input_ids, attention_mask, op_indices, question_type)
        spellings: list[Any] = [
            question_type.value,
            question_type.value.upper(),
            [question_type, question_type.value],
            (question_type.value, question_type),
        ]
        for spelling in spellings:
            actual = tiny_model(input_ids, attention_mask, op_indices, spelling)
            assert torch.allclose(actual, expected, atol=1e-5), spelling


def _build_type_sensitive_model(
    num_hidden_layers: int = 1,
    local_attention: int = 512,
) -> JevDecisionModel:
    """FiLM の埋め込みを乱数にし、型ごとに出力が変わるようにした小さなモデルを作る。

    0 で初期化した FiLM のままでは、型の渡し間違いがロジットに現れないためである。

    Args:
        num_hidden_layers (int): バックボーンの層数。2 層目以降には局所注意の層が入る。
        local_attention (int): 局所注意の窓の幅 (トークン数)。

    Returns:
        JevDecisionModel: 評価モードのモデル。
    """
    torch.manual_seed(0)
    config = ModernBertConfig(
        num_hidden_layers=num_hidden_layers,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        local_attention=local_attention,
    )
    model = JevDecisionModel(backbone=ModernBertModel(config), mlp_hidden_size=16)
    assert isinstance(model.decision_head, FiLMTypedDecisionHead)
    with torch.no_grad():
        model.decision_head.type_film.weight.normal_(std=0.5)
    return model.eval()


def test_jev_decision_model_declares_question_type_input() -> None:
    """ONNX の入力名と動的軸に、質問の型の番号が含まれることを検証する。"""
    assert JevDecisionModel.get_input_names() == [
        "input_ids",
        "attention_mask",
        "op_indices",
        "question_type",
    ]
    assert JevDecisionModel.get_dynamic_axes()["question_type"] == {0: "batch_size"}


def test_jev_decision_model_accepts_question_type_id_tensor() -> None:
    """型の番号のテンソルを渡したロジットが、型名のリストを渡した場合と一致することを検証する。"""
    model = _build_type_sensitive_model()
    input_ids = torch.arange(48).reshape(3, 16)
    attention_mask = torch.ones((3, 16), dtype=torch.long)
    op_indices = torch.tensor([[2, 6, 10], [1, 5, -1], [3, 9, -1]])

    with torch.no_grad():
        expected = model(
            input_ids, attention_mask, op_indices, ["noul", "choice", "score"]
        )
        actual = model(input_ids, attention_mask, op_indices, torch.tensor([2, 0, 1]))
        other = model(input_ids, attention_mask, op_indices, torch.tensor([0, 1, 2]))

    assert torch.equal(actual, expected)
    for row in range(3):
        assert not torch.allclose(other[row], expected[row], atol=1e-3), row


@pytest.mark.parametrize(
    "question_type",
    [
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([0.0, 1.0]),
        torch.tensor([True, False]),
        torch.tensor([[0], [1]]),
        torch.tensor(0),
        torch.tensor([0]),
        torch.tensor([0, 1, 2]),
    ],
    ids=["int32", "float", "bool", "two_dims", "scalar", "shorter", "longer"],
)
def test_jev_decision_model_rejects_invalid_question_type_tensor(
    tiny_model: JevDecisionModel,
    question_type: Tensor,
) -> None:
    """型の番号のテンソルは、int64 の `[batch_size]` でなければエラーになることを検証する。"""
    with pytest.raises(ValueError, match="型の番号のテンソル"):
        tiny_model(*_tiny_inputs(), question_type)


@pytest.mark.parametrize("type_id", [-1, NUM_QUESTION_TYPES], ids=["negative", "over"])
def test_jev_decision_model_rejects_out_of_range_question_type_id(
    tiny_model: JevDecisionModel,
    type_id: int,
) -> None:
    """範囲外の型の番号が、別の型として計算されずエラーになることを検証する。"""
    with pytest.raises(IndexError):
        tiny_model(*_tiny_inputs(), torch.tensor([0, type_id]))


def test_jev_decision_model_computes_options_only_through_typed_head(
    tiny_model: JevDecisionModel,
) -> None:
    """モデルの学習パラメータが、バックボーンと型付きヘッドだけであることを検証する。"""
    top_level_names = {name.split(".")[0] for name, _ in tiny_model.named_parameters()}
    state_names = {name.split(".")[0] for name in tiny_model.state_dict()}

    assert isinstance(tiny_model.decision_head, FiLMTypedDecisionHead)
    assert top_level_names == {"backbone", "decision_head"}
    assert state_names == {"backbone", "decision_head"}


@pytest.mark.parametrize(
    ("question_type", "expected_ids"),
    [
        ("choice", [0, 0, 0]),
        (QuestionType.SCORE, [1, 1, 1]),
        ("NOUL", [2, 2, 2]),
        (["noul", "choice", "score"], [2, 0, 1]),
        ((QuestionType.SCORE, "noul", QuestionType.CHOICE), [1, 2, 0]),
    ],
    ids=["choice", "score", "noul", "mixed_list", "mixed_tuple"],
)
def test_jev_decision_model_passes_question_type_ids_to_head(
    question_type: Any,
    expected_ids: list[int],
) -> None:
    """質問の型が、サンプルごとの型の番号としてヘッドに渡ることを検証する。"""
    model = _build_type_sensitive_model()
    input_ids = torch.arange(48).reshape(3, 16)
    attention_mask = torch.ones((3, 16), dtype=torch.long)
    op_indices = torch.tensor([[2, 6, 10], [1, 5, -1], [3, 9, -1]])
    received: list[Tensor] = []

    def record_type_ids(module: nn.Module, args: Any) -> None:
        received.append(args[2])

    handle = model.decision_head.register_forward_pre_hook(record_type_ids)
    try:
        with torch.no_grad():
            logits = model(input_ids, attention_mask, op_indices, question_type)
    finally:
        handle.remove()

    assert len(received) == 1
    assert received[0].dtype == torch.long
    assert received[0].tolist() == expected_ids

    with torch.no_grad():
        hidden = model.backbone(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        expected = model.decision_head(
            model.gather_layer(hidden, op_indices),
            op_indices != -1,
            torch.tensor(expected_ids),
        )
    torch.testing.assert_close(logits, expected)


def test_jev_decision_model_mixed_batch_matches_single_type_forward() -> None:
    """型が混ざるバッチの各行が、その型だけを指定した計算と一致し、型で確率が変わることを検証する。"""
    model = _build_type_sensitive_model()
    input_ids = torch.arange(48).reshape(3, 16)
    attention_mask = torch.ones((3, 16), dtype=torch.long)
    op_indices = torch.tensor([[2, 6, 10], [1, 5, -1], [3, 9, -1]])
    question_types = [QuestionType.CHOICE, QuestionType.SCORE, QuestionType.NOUL]

    with torch.no_grad():
        mixed = model(input_ids, attention_mask, op_indices, question_types)
        by_type = {
            q: model(input_ids, attention_mask, op_indices, q) for q in question_types
        }

    for row, q in enumerate(question_types):
        torch.testing.assert_close(mixed[row], by_type[q][row])
    # どの行も有効候補が 2 つ以上あり、型を変えると確率が変わる。
    for first, second in combinations(question_types, 2):
        diff = by_type[first].softmax(dim=-1) - by_type[second].softmax(dim=-1)
        row_diff = diff.abs().amax(dim=-1)
        assert torch.all(row_diff > 1e-3), (first, second, row_diff.tolist())


def test_jev_decision_model_uses_explicit_op_mask(
    tiny_model: JevDecisionModel,
) -> None:
    """指定した `op_mask` の無効候補が、`op_indices` が有効でもマスク値になることを検証する。"""
    input_ids, attention_mask, op_indices = _tiny_inputs()
    op_mask = torch.tensor([[True, True, False], [True, True, False]])

    with torch.no_grad():
        logits = tiny_model(
            input_ids, attention_mask, op_indices, "score", op_mask=op_mask
        )

    assert (logits[~op_mask] == DEFAULT_MASK_VALUE).all()
    assert (logits[op_mask] != DEFAULT_MASK_VALUE).all()


def test_jev_decision_model_returns_gathered_option_vectors(
    tiny_model: JevDecisionModel,
) -> None:
    """`return_features` の候補表現が、ヘッドに入る前の Gather の出力であることを検証する。"""
    input_ids, attention_mask, op_indices = _tiny_inputs()

    with torch.no_grad():
        logits, state_repr, option_vectors = tiny_model(
            input_ids, attention_mask, op_indices, "score", return_features=True
        )
        plain = tiny_model(input_ids, attention_mask, op_indices, "score")
        hidden = tiny_model.backbone(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state

    torch.testing.assert_close(logits, plain)
    torch.testing.assert_close(state_repr, hidden.mean(dim=1))
    torch.testing.assert_close(
        option_vectors, tiny_model.gather_layer(hidden, op_indices)
    )


def test_jev_decision_model_padding_does_not_affect_probabilities() -> None:
    """系列と候補のパディングが、有効候補の確率を変えないことを検証する。

    系列長と候補数の違う質問を 1 つのバッチにまとめ、パディング無しの 1 件ずつの推論と比べる。
    バックボーンは全体注意と局所注意の両方の層を持ち、局所注意の窓より長い系列とパディングを使う。
    パディング位置には乱数のトークンを置き、`attention_mask` だけで除外されることを確かめる。
    候補のパディングは、末尾のほかに先頭と中間にも置く。
    """
    model = _build_type_sensitive_model(num_hidden_layers=4, local_attention=4)
    layer_types = set(cast(list[str], model.backbone.config.layer_types))
    assert layer_types == {"full_attention", "sliding_attention"}
    question_types = [QuestionType.CHOICE, QuestionType.SCORE, QuestionType.NOUL]
    sequence_lengths = [32, 20, 8]
    padded_length = 48

    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, 1000, (3, padded_length), generator=generator)
    lengths = torch.tensor(sequence_lengths).unsqueeze(1)
    attention_mask = (torch.arange(padded_length) < lengths).long()
    op_indices = torch.tensor(
        [
            [2, 12, 21, 30, -1, -1],
            [-1, 1, 9, -1, 16, -1],
            [3, -1, 6, -1, -1, -1],
        ]
    )

    with torch.no_grad():
        batched = model(input_ids, attention_mask, op_indices, question_types)
        probs = batched.softmax(dim=-1)
        # パディングをトークンとして扱った場合の確率。比較に検出力があることの対照にする。
        unmasked = model(
            input_ids, torch.ones_like(attention_mask), op_indices, question_types
        ).softmax(dim=-1)

        for row, length in enumerate(sequence_lengths):
            valid = op_indices[row] != -1
            single = model(
                input_ids[row : row + 1, :length],
                attention_mask[row : row + 1, :length],
                op_indices[row][valid].unsqueeze(0),
                question_types[row],
            ).softmax(dim=-1)[0]

            assert torch.all(probs[row][~valid] == 0), row
            assert torch.allclose(probs[row][valid], single, rtol=0, atol=1e-6), row
            assert not torch.allclose(
                unmasked[row][valid], single, rtol=0, atol=1e-5
            ), row


TYPED_HIDDEN_SIZE = 16

TYPED_HEAD_CLASSES: list[type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead]] = [
    FiLMTypedDecisionHead,
    PerTypeDecisionHead,
]
"""型の番号を受け取るヘッドの実装。同じ引数で差し替えられることを共通のテストで確かめる。"""

for_each_typed_head = pytest.mark.parametrize(
    "head_class", TYPED_HEAD_CLASSES, ids=["film", "per_type"]
)


def _make_film_head(seed: int = 0) -> FiLMTypedDecisionHead:
    """乱数の種を固定し、ドロップアウト無しの小さな FiLM ヘッドを評価モードで作る。"""
    torch.manual_seed(seed)
    head = FiLMTypedDecisionHead(hidden_size=TYPED_HIDDEN_SIZE, mlp_hidden_size=8)
    head.eval()
    return head


def _make_per_type_head(seed: int = 0) -> PerTypeDecisionHead:
    """乱数の種を固定し、ドロップアウト無しの小さな型別 MLP ヘッドを評価モードで作る。"""
    torch.manual_seed(seed)
    head = PerTypeDecisionHead(hidden_size=TYPED_HIDDEN_SIZE, mlp_hidden_size=8)
    head.eval()
    return head


def _make_type_dependent_head(
    head_class: type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead],
) -> TypedDecisionHead:
    """型ごとに出力が違う状態の小さなヘッドを作る。

    FiLM ヘッドは初期状態では型によらず同じ出力になるため、FiLM の埋め込みを乱数で埋める。
    型別 MLP ヘッドは、初期化の時点で MLP の重みが型ごとに違う。
    """
    if head_class is PerTypeDecisionHead:
        return _make_per_type_head()
    head = _make_film_head()
    with torch.no_grad():
        nn.init.normal_(head.type_film.weight, std=0.5)
    return head


def _typed_head_inputs() -> tuple[Tensor, Tensor]:
    """候補数の違う 3 件の質問の候補表現と有効候補のマスクを作る。"""
    torch.manual_seed(1)
    option_vectors = torch.randn(3, 4, TYPED_HIDDEN_SIZE)
    op_mask = torch.tensor(
        [[True, True, True, False], [True, True, False, False], [True] * 4]
    )
    # Gather 層と同じく、無効候補の表現は 0 にする。
    option_vectors = option_vectors * op_mask.unsqueeze(-1)
    return option_vectors, op_mask


def test_question_type_ids_use_fixed_numbering() -> None:
    """型の番号が 0: Choice、1: Score、2: Noul に固定されていることを検証する。"""
    assert QUESTION_TYPE_IDS == {
        QuestionType.CHOICE: 0,
        QuestionType.SCORE: 1,
        QuestionType.NOUL: 2,
    }
    assert NUM_QUESTION_TYPES == 3


def test_film_typed_decision_head_starts_as_identity_modulation() -> None:
    """初期状態の FiLM が型によらず恒等変換 (γ=1、β=0) になることを検証する。"""
    head = _make_film_head()
    assert head.type_film.weight.shape == (NUM_QUESTION_TYPES, 2 * TYPED_HIDDEN_SIZE)
    assert torch.count_nonzero(head.type_film.weight) == 0

    option_vectors, op_mask = _typed_head_inputs()
    with torch.no_grad():
        expected = head.option_scorer(
            head.sab(option_vectors, op_mask=op_mask), op_mask=op_mask
        )
        for type_id in range(NUM_QUESTION_TYPES):
            question_type_ids = torch.full((3,), type_id, dtype=torch.long)
            actual = head(option_vectors, op_mask, question_type_ids)
            assert torch.equal(actual, expected), type_id


@for_each_typed_head
def test_typed_decision_head_output_changes_with_question_type(
    head_class: type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead],
) -> None:
    """型ごとに出力が違う状態のヘッドで、同じ入力でも型ごとにロジットが変わることを検証する。"""
    head = _make_type_dependent_head(head_class)
    option_vectors, op_mask = _typed_head_inputs()

    with torch.no_grad():
        logits_by_type = [
            head(option_vectors, op_mask, torch.full((3,), type_id, dtype=torch.long))
            for type_id in range(NUM_QUESTION_TYPES)
        ]

    for first in range(NUM_QUESTION_TYPES):
        for second in range(first + 1, NUM_QUESTION_TYPES):
            diff = (logits_by_type[first] - logits_by_type[second])[op_mask].abs()
            assert diff.max() > 1e-3, (first, second)


@for_each_typed_head
def test_typed_decision_head_probabilities_change_with_question_type(
    head_class: type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead],
) -> None:
    """同じ入力でも型を変えると、どの行の確率も変わることを検証する。

    型の違いが行の中で一定の加算だけになると、ロジットは変わっても確率は変わらないため、確率で比べる。
    確率は、学習と較正と同じく、無効候補をマスク値にしたロジットの softmax である。
    """
    head = _make_type_dependent_head(head_class)
    option_vectors, op_mask = _typed_head_inputs()

    with torch.no_grad():
        probs_by_type = [
            head(
                option_vectors, op_mask, torch.full((3,), type_id, dtype=torch.long)
            ).softmax(dim=-1)
            for type_id in range(NUM_QUESTION_TYPES)
        ]

    for first, second in combinations(range(NUM_QUESTION_TYPES), 2):
        diff = (probs_by_type[first] - probs_by_type[second]).abs().amax(dim=-1)
        assert torch.all(diff > 1e-3), (first, second, diff.tolist())


@for_each_typed_head
def test_typed_decision_head_mixed_batch_matches_single_rows(
    head_class: type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead],
) -> None:
    """型が混ざったバッチの各行が、その行を単独で推論した結果と一致することを検証する。"""
    head = _make_type_dependent_head(head_class)
    option_vectors, op_mask = _typed_head_inputs()
    question_type_ids = torch.tensor([2, 0, 1], dtype=torch.long)

    with torch.no_grad():
        mixed = head(option_vectors, op_mask, question_type_ids)
        for row in range(3):
            single = head(
                option_vectors[row : row + 1],
                op_mask[row : row + 1],
                question_type_ids[row : row + 1],
            )
            assert torch.allclose(mixed[row], single[0], atol=1e-6), row


@for_each_typed_head
def test_typed_decision_head_padding_does_not_affect_valid_logits(
    head_class: type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead],
) -> None:
    """無効候補の表現と候補数のパディングが、有効候補のロジットを変えないことを検証する。

    無効候補の影響は、SAB のキーから外すことで遮断している (FiLM の β は無効候補にも足される)。
    """
    head = _make_type_dependent_head(head_class)
    option_vectors, op_mask = _typed_head_inputs()
    question_type_ids = torch.tensor([0, 1, 2], dtype=torch.long)

    # 無効候補に大きな値を入れ、さらに無効な候補を 3 つ足す。
    noisy_vectors = torch.where(
        op_mask.unsqueeze(-1), option_vectors, torch.full_like(option_vectors, 50.0)
    )
    padded_vectors = torch.cat(
        [noisy_vectors, torch.randn(3, 3, TYPED_HIDDEN_SIZE) * 50.0], dim=1
    )
    padded_mask = torch.cat([op_mask, torch.zeros(3, 3, dtype=torch.bool)], dim=1)

    with torch.no_grad():
        expected = head(option_vectors, op_mask, question_type_ids)
        actual = head(padded_vectors, padded_mask, question_type_ids)

    assert torch.allclose(actual[:, :4][op_mask], expected[op_mask], atol=1e-5)
    assert torch.all(actual[~padded_mask] == DEFAULT_MASK_VALUE)


@for_each_typed_head
def test_typed_decision_head_is_permutation_equivariant(
    head_class: type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead],
) -> None:
    """候補を並べ替えると、ロジットも同じ並びで入れ替わることを検証する。"""
    head = _make_type_dependent_head(head_class)
    torch.manual_seed(2)
    option_vectors = torch.randn(2, 5, TYPED_HIDDEN_SIZE)
    op_mask = torch.ones(2, 5, dtype=torch.bool)
    question_type_ids = torch.tensor([1, 2], dtype=torch.long)
    perm = torch.tensor([3, 0, 4, 1, 2])

    with torch.no_grad():
        original = head(option_vectors, op_mask, question_type_ids)
        permuted = head(option_vectors[:, perm], op_mask[:, perm], question_type_ids)

    assert torch.allclose(original[:, perm], permuted, atol=1e-5)


def test_film_typed_decision_head_film_receives_gradient_from_zero_init() -> None:
    """0 で初期化した FiLM の埋め込みに、最初の逆伝播から勾配が流れることを検証する。

    勾配はバッチに現れた型の行にだけ流れ、現れない型の行は 0 のままになる。
    """
    head = _make_film_head()
    head.train()
    option_vectors, op_mask = _typed_head_inputs()
    question_type_ids = torch.tensor([0, 2, 0], dtype=torch.long)

    logits = head(option_vectors, op_mask, question_type_ids)
    loss = -torch.log_softmax(logits, dim=-1)[:, 0].sum()
    loss.backward()

    grad = head.type_film.weight.grad
    assert grad is not None
    choice_id = QUESTION_TYPE_IDS[QuestionType.CHOICE]
    score_id = QUESTION_TYPE_IDS[QuestionType.SCORE]
    noul_id = QUESTION_TYPE_IDS[QuestionType.NOUL]
    for type_id in (choice_id, noul_id):
        gamma_delta_grad, beta_grad = grad[type_id].chunk(2)
        assert gamma_delta_grad.abs().sum() > 0, type_id
        assert beta_grad.abs().sum() > 0, type_id
    assert torch.count_nonzero(grad[score_id]) == 0


AUTOCAST_DEVICES = [
    "cpu",
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="MPS が使えない環境"
        ),
    ),
]
"""bf16 の autocast を試すデバイス。MPS は使える環境でだけ実行する。"""


@pytest.mark.parametrize("device", AUTOCAST_DEVICES)
def test_film_typed_decision_head_computes_in_fp32_under_bf16_autocast(
    device: str,
) -> None:
    """学習ループの bf16 混合精度 (Accelerate の autocast) の下でも、FP32 で計算することを検証する。

    γ の Δ=1e-3 は、bf16 では 1.0 との和が 1.0 に丸められる大きさである。
    FP32 で計算していれば、Δ を持つ型と持たない型のロジットに差が出る。
    """
    delta = 1e-3
    assert torch.tensor(1.0, dtype=torch.bfloat16) + delta == 1.0

    head = _make_film_head().to(device)
    score_id = QUESTION_TYPE_IDS[QuestionType.SCORE]
    with torch.no_grad():
        head.type_film.weight[score_id, :TYPED_HIDDEN_SIZE] = delta

    torch.manual_seed(3)
    # autocast の下のバックボーンは bf16 の隠れ状態を返すため、入力も bf16 にする。
    row = torch.randn(1, 4, TYPED_HIDDEN_SIZE).to(torch.bfloat16)
    option_vectors = row.expand(2, -1, -1).to(device)
    op_mask = torch.ones(2, 4, dtype=torch.bool, device=device)
    choice_id = QUESTION_TYPE_IDS[QuestionType.CHOICE]
    question_type_ids = torch.tensor([choice_id, score_id], device=device)

    with torch.no_grad():
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            actual = head(option_vectors, op_mask, question_type_ids)
        expected = head(option_vectors.float(), op_mask, question_type_ids)

    assert actual.dtype == torch.float32
    assert torch.allclose(actual, expected, atol=1e-6)
    assert (actual[1] - actual[0]).abs().max() > 1e-5


@pytest.mark.parametrize("device", AUTOCAST_DEVICES)
def test_film_typed_decision_head_backward_in_fp32_under_bf16_autocast(
    device: str,
) -> None:
    """bf16 の autocast の下の逆伝播でも、FiLM の勾配が FP32 の計算と一致することを検証する。

    学習の 1 ステップと同じく、autocast の中で順伝播と損失を計算してから逆伝播する。
    """
    torch.manual_seed(4)
    row_vectors = torch.randn(3, 4, TYPED_HIDDEN_SIZE).to(torch.bfloat16).to(device)
    op_mask = torch.ones(3, 4, dtype=torch.bool, device=device)
    question_type_ids = torch.tensor([0, 1, 2], device=device)

    def film_grad(use_autocast: bool) -> Tensor:
        head = _make_film_head().to(device)
        head.train()
        with torch.autocast(
            device_type=device, dtype=torch.bfloat16, enabled=use_autocast
        ):
            inputs = row_vectors if use_autocast else row_vectors.float()
            logits = head(inputs, op_mask, question_type_ids)
            loss = -torch.log_softmax(logits, dim=-1)[:, 0].sum()
        loss.backward()
        grad = head.type_film.weight.grad
        assert grad is not None
        return grad

    actual = film_grad(use_autocast=True)
    expected = film_grad(use_autocast=False)

    assert actual.dtype == torch.float32
    assert torch.count_nonzero(actual) > 0
    assert torch.allclose(actual, expected, atol=1e-6)


@for_each_typed_head
def test_typed_decision_head_all_invalid_row_returns_mask_value(
    head_class: type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead],
) -> None:
    """有効な候補が 1 つも無い行は全候補がマスク値になり、NaN にならず、ほかの行も変えないことを検証する。"""
    head = _make_type_dependent_head(head_class)
    option_vectors, op_mask = _typed_head_inputs()
    question_type_ids = torch.tensor([0, 1, 2], dtype=torch.long)
    empty_mask = op_mask.clone()
    empty_mask[1] = False

    with torch.no_grad():
        expected = head(option_vectors, op_mask, question_type_ids)
        actual = head(option_vectors, empty_mask, question_type_ids)

    assert not torch.isnan(actual).any()
    assert torch.all(actual[1] == DEFAULT_MASK_VALUE)
    for row in (0, 2):
        assert torch.allclose(actual[row], expected[row], atol=1e-6), row


@for_each_typed_head
@pytest.mark.parametrize(
    "question_type_ids",
    [
        torch.tensor([0], dtype=torch.long),
        torch.tensor([0, 1], dtype=torch.long),
        torch.tensor([[0], [1], [2]], dtype=torch.long),
    ],
    ids=["single", "short", "two_dims"],
)
def test_typed_decision_head_rejects_mismatched_question_type_ids(
    head_class: type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead],
    question_type_ids: Tensor,
) -> None:
    """型の番号の形が `[batch_size]` でない場合にエラーになることを検証する。

    件数が 1 の番号は、検査が無いと全サンプルへ黙ってブロードキャストされる。
    """
    head = _make_type_dependent_head(head_class)
    option_vectors, op_mask = _typed_head_inputs()
    with pytest.raises(ValueError, match="batch_size"):
        head(option_vectors, op_mask, question_type_ids)


@for_each_typed_head
@pytest.mark.parametrize(
    ("vectors_shape", "mask_shape", "message"),
    [
        ((3, 4, TYPED_HIDDEN_SIZE), (3, 1), "op_mask"),
        ((3, 4, TYPED_HIDDEN_SIZE), (3, 4, 1), "op_mask"),
        ((3, 4, TYPED_HIDDEN_SIZE), (2, 4), "op_mask"),
        ((4, TYPED_HIDDEN_SIZE), (3, 4), "option_vectors"),
    ],
    ids=[
        "mask_single_option",
        "mask_three_dims",
        "mask_short_batch",
        "vectors_two_dims",
    ],
)
def test_typed_decision_head_rejects_mismatched_option_shapes(
    head_class: type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead],
    vectors_shape: tuple[int, ...],
    mask_shape: tuple[int, ...],
    message: str,
) -> None:
    """候補表現とマスクの形が合わない場合にエラーになることを検証する。

    候補数が 1 のマスクは、検査が無いと全候補へ黙ってブロードキャストされる。
    """
    head = _make_type_dependent_head(head_class)
    option_vectors = torch.randn(*vectors_shape)
    op_mask = torch.ones(*mask_shape, dtype=torch.bool)
    question_type_ids = torch.zeros(3, dtype=torch.long)
    with pytest.raises(ValueError, match=message):
        head(option_vectors, op_mask, question_type_ids)


def _padded_op_indices_inputs() -> tuple[Tensor, Tensor]:
    """隠れ状態と、-1 のパディングの位置が違う 4 件分の `op_indices` を作る。

    行ごとのパディングの位置は、順に末尾、先頭と中間、末尾 (系列の位置 0 が有効候補)、全候補である。
    """
    torch.manual_seed(5)
    hidden_states = torch.randn(4, 8, TYPED_HIDDEN_SIZE)
    op_indices = torch.tensor(
        [
            [1, 4, 6, -1, -1],
            [-1, 2, -1, 5, 7],
            [0, 3, -1, -1, -1],
            [-1, -1, -1, -1, -1],
        ],
        dtype=torch.long,
    )
    return hidden_states, op_indices


def _gather_and_score(
    head: TypedDecisionHead,
    hidden_states: Tensor,
    op_indices: Tensor,
    question_type_ids: Tensor,
) -> Tensor:
    """`JevDecisionModel` と同じく、Gather 層と `op_indices != -1` のマスクを通してロジットを計算する。"""
    option_vectors = OptionGatherLayer()(hidden_states, op_indices)
    return head(option_vectors, op_indices != -1, question_type_ids)


@for_each_typed_head
@pytest.mark.parametrize("question_type", list(QuestionType), ids=lambda q: q.value)
def test_typed_decision_head_fills_op_indices_padding_with_mask_value(
    head_class: type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead],
    question_type: QuestionType,
) -> None:
    """`op_indices` が -1 の候補だけが、どの型でもロジットのマスク値になることを検証する。"""
    head = _make_type_dependent_head(head_class)
    hidden_states, op_indices = _padded_op_indices_inputs()
    question_type_ids = torch.full(
        (4,), QUESTION_TYPE_IDS[question_type], dtype=torch.long
    )

    with torch.no_grad():
        logits = _gather_and_score(head, hidden_states, op_indices, question_type_ids)

    padding = op_indices == -1
    assert logits.shape == op_indices.shape
    assert torch.isfinite(logits).all()
    assert torch.all(logits[padding] == DEFAULT_MASK_VALUE)
    assert torch.all(logits[~padding] > DEFAULT_MASK_VALUE)


@for_each_typed_head
def test_typed_decision_head_op_indices_padding_matches_unpadded_rows(
    head_class: type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead],
) -> None:
    """-1 を含む行の有効候補のロジットが、-1 を取り除いた単独の推論と一致することを検証する。"""
    head = _make_type_dependent_head(head_class)
    hidden_states, op_indices = _padded_op_indices_inputs()
    question_type_ids = torch.tensor([0, 1, 2, 0], dtype=torch.long)

    with torch.no_grad():
        batched = _gather_and_score(head, hidden_states, op_indices, question_type_ids)
        # 全候補がパディングの行は、取り除くと候補が残らないため比べない。
        for row in range(3):
            valid = op_indices[row] != -1
            unpadded = _gather_and_score(
                head,
                hidden_states[row : row + 1],
                op_indices[row][valid].unsqueeze(0),
                question_type_ids[row : row + 1],
            )
            assert torch.allclose(batched[row][valid], unpadded[0], atol=1e-5), row


@for_each_typed_head
def test_typed_decision_head_op_indices_padding_ignores_position_zero(
    head_class: type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead],
) -> None:
    """-1 を 0 に丸めて読んだ系列の位置 0 が、ロジットにも勾配にも影響しないことを検証する。

    位置 0 を有効候補として指す行では、ロジットが変わり勾配も流れる。
    パディングを含む全てのロジットから逆伝播しても、勾配は有限になる。
    """
    head = _make_type_dependent_head(head_class)
    hidden_states, op_indices = _padded_op_indices_inputs()
    question_type_ids = torch.tensor([0, 1, 2, 0], dtype=torch.long)
    uses_position_zero = (op_indices == 0).any(dim=1)

    changed_states = hidden_states.clone()
    changed_states[:, 0] = 50.0

    with torch.no_grad():
        expected = _gather_and_score(head, hidden_states, op_indices, question_type_ids)
        actual = _gather_and_score(head, changed_states, op_indices, question_type_ids)

    assert torch.allclose(
        actual[~uses_position_zero], expected[~uses_position_zero], atol=1e-6
    )
    valid_in_position_zero_rows = op_indices[uses_position_zero] != -1
    diff = actual[uses_position_zero] - expected[uses_position_zero]
    assert diff[valid_in_position_zero_rows].abs().max() > 1e-3

    states = hidden_states.clone().requires_grad_()
    logits = _gather_and_score(head, states, op_indices, question_type_ids)
    # パディングの候補を通る漏れも調べるため全ロジットを使い、勾配の打ち消し合いを避けるため二乗和にする。
    logits.square().sum().backward()

    assert states.grad is not None
    assert torch.isfinite(states.grad).all()
    for name, parameter in head.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    position_zero_grad = states.grad[:, 0].abs().sum(dim=-1)
    assert torch.all(position_zero_grad[~uses_position_zero] == 0)
    assert torch.all(position_zero_grad[uses_position_zero] > 0)


@for_each_typed_head
@pytest.mark.parametrize("question_type", list(QuestionType), ids=lambda q: q.value)
@pytest.mark.parametrize("extra_padding", [0, 20], ids=["as_is", "longer"])
def test_typed_decision_head_op_indices_padding_does_not_affect_probabilities(
    head_class: type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead],
    question_type: QuestionType,
    extra_padding: int,
) -> None:
    """-1 の候補の確率が 0 になり、有効候補の確率が -1 を取り除いた推論と一致することを検証する。

    候補数のパディングを長くした場合も確かめる。
    全候補がパディングの行は、確率を比べる候補が無いため対象にしない。
    """
    head = _make_type_dependent_head(head_class)
    hidden_states, op_indices = _padded_op_indices_inputs()
    padding_columns = torch.full((4, extra_padding), -1, dtype=torch.long)
    padded_indices = torch.cat([op_indices, padding_columns], dim=1)
    question_type_ids = torch.full(
        (4,), QUESTION_TYPE_IDS[question_type], dtype=torch.long
    )

    with torch.no_grad():
        probs = _gather_and_score(
            head, hidden_states, padded_indices, question_type_ids
        ).softmax(dim=-1)
        for row in range(3):
            valid = padded_indices[row] != -1
            unpadded = _gather_and_score(
                head,
                hidden_states[row : row + 1],
                padded_indices[row][valid].unsqueeze(0),
                question_type_ids[row : row + 1],
            ).softmax(dim=-1)[0]

            assert torch.all(probs[row][~valid] == 0), row
            assert torch.allclose(probs[row][valid], unpadded, rtol=0, atol=1e-6), row


@for_each_typed_head
def test_typed_decision_head_question_type_ids_has_no_default(
    head_class: type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead],
) -> None:
    """forward の `question_type_ids` に既定値が無いことを検証する。"""
    parameter = inspect.signature(head_class.forward).parameters["question_type_ids"]

    assert parameter.default is inspect.Parameter.empty


@for_each_typed_head
def test_typed_decision_head_rejects_omitted_question_type_ids(
    head_class: type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead],
) -> None:
    """型の番号を省略した呼び出しがエラーになることを検証する。"""
    head = _make_type_dependent_head(head_class)
    forward = cast(Callable[..., Tensor], head)

    with pytest.raises(TypeError, match="question_type_ids"):
        forward(*_typed_head_inputs())


@for_each_typed_head
def test_typed_decision_head_rejects_none_question_type_ids(
    head_class: type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead],
) -> None:
    """型の番号に `None` を渡した呼び出しが、既定の型で計算されずにエラーになることを検証する。"""
    head = _make_type_dependent_head(head_class)
    forward = cast(Callable[..., Tensor], head)

    # ヘッドは `None` の専用の検査を持たないため、属性の参照で失敗する。
    with pytest.raises(AttributeError, match="NoneType"):
        forward(*_typed_head_inputs(), None)


@for_each_typed_head
@pytest.mark.parametrize(
    "invalid_id", [NUM_QUESTION_TYPES, -1], ids=["over", "negative"]
)
def test_typed_decision_head_rejects_out_of_range_question_type_id(
    head_class: type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead],
    invalid_id: int,
) -> None:
    """範囲外の型の番号が、別の型として計算されずにエラーになることを検証する。"""
    head = _make_type_dependent_head(head_class)
    option_vectors, op_mask = _typed_head_inputs()
    question_type_ids = torch.tensor([0, invalid_id, 1], dtype=torch.long)
    # 例外の型は実装で違う (`IndexError` または `RuntimeError`) ため、メッセージで絞り込む。
    with pytest.raises((IndexError, RuntimeError), match="out of (range|bounds)"):
        head(option_vectors, op_mask, question_type_ids)


def test_per_type_decision_head_selects_scorer_of_each_row() -> None:
    """各行のロジットが、その行の型の MLP の出力になることを検証する。"""
    head = _make_per_type_head()
    assert len(head.type_scorers) == NUM_QUESTION_TYPES
    option_vectors, op_mask = _typed_head_inputs()
    question_type_ids = torch.tensor([2, 0, 1], dtype=torch.long)

    with torch.no_grad():
        actual = head(option_vectors, op_mask, question_type_ids)
        mixed = head.sab(option_vectors, op_mask=op_mask)
        logits_by_type = [
            scorer(mixed, op_mask=op_mask) for scorer in head.type_scorers
        ]

    for row, type_id in enumerate(question_type_ids.tolist()):
        assert torch.equal(actual[row], logits_by_type[type_id][row]), row


@pytest.mark.parametrize("question_type", list(QuestionType), ids=lambda q: q.value)
def test_per_type_decision_head_scorer_change_affects_only_its_type(
    question_type: QuestionType,
) -> None:
    """ある型の MLP の重みを変えても、ほかの型の行のロジットが変わらないことを検証する。"""
    head = _make_per_type_head()
    option_vectors, op_mask = _typed_head_inputs()
    question_type_ids = torch.tensor([0, 1, 2], dtype=torch.long)
    changed_row = QUESTION_TYPE_IDS[question_type]

    with torch.no_grad():
        before = head(option_vectors, op_mask, question_type_ids)
        for parameter in head.type_scorers[changed_row].parameters():
            parameter.add_(0.5)
        after = head(option_vectors, op_mask, question_type_ids)

    for row in range(3):
        if row == changed_row:
            assert not torch.allclose(after[row], before[row], atol=1e-3), row
        else:
            assert torch.equal(after[row], before[row]), row


def test_per_type_decision_head_gradient_reaches_only_present_types() -> None:
    """バッチに現れた型の MLP と共有の SAB にだけ、0 でない勾配が流れることを検証する。"""
    head = _make_per_type_head()
    head.train()
    option_vectors, op_mask = _typed_head_inputs()
    choice_id = QUESTION_TYPE_IDS[QuestionType.CHOICE]
    score_id = QUESTION_TYPE_IDS[QuestionType.SCORE]
    noul_id = QUESTION_TYPE_IDS[QuestionType.NOUL]
    question_type_ids = torch.tensor([choice_id, noul_id, choice_id])

    logits = head(option_vectors, op_mask, question_type_ids)
    loss = -torch.log_softmax(logits, dim=-1)[:, 0].sum()
    loss.backward()

    def grad_norm(module: nn.Module) -> float:
        total = 0.0
        for name, parameter in module.named_parameters():
            assert parameter.grad is not None, name
            total += float(parameter.grad.abs().sum())
        return total

    assert grad_norm(head.type_scorers[choice_id]) > 0
    assert grad_norm(head.type_scorers[noul_id]) > 0
    assert grad_norm(head.type_scorers[score_id]) == 0
    assert grad_norm(head.sab) > 0


@pytest.mark.parametrize("device", AUTOCAST_DEVICES)
def test_per_type_decision_head_computes_in_fp32_under_bf16_autocast(
    device: str,
) -> None:
    """bf16 の autocast の下でも、FiLM ヘッドと同じく FP32 で計算することを検証する。"""
    head = _make_per_type_head().to(device)
    torch.manual_seed(3)
    option_vectors = torch.randn(3, 4, TYPED_HIDDEN_SIZE).to(torch.bfloat16).to(device)
    op_mask = torch.ones(3, 4, dtype=torch.bool, device=device)
    question_type_ids = torch.tensor([0, 1, 2], device=device)

    with torch.no_grad():
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            actual = head(option_vectors, op_mask, question_type_ids)
        expected = head(option_vectors.float(), op_mask, question_type_ids)

    assert actual.dtype == torch.float32
    assert torch.allclose(actual, expected, atol=1e-6)


@for_each_typed_head
def test_typed_decision_head_uses_custom_mask_value(
    head_class: type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead],
) -> None:
    """コンストラクタで指定したマスク値が、無効候補のロジットに入ることを検証する。"""
    torch.manual_seed(0)
    head = head_class(hidden_size=TYPED_HIDDEN_SIZE, mask_value=-123.0).eval()
    option_vectors, op_mask = _typed_head_inputs()

    with torch.no_grad():
        logits = head(option_vectors, op_mask, torch.tensor([0, 1, 2]))

    assert torch.all(logits[~op_mask] == -123.0)
    assert torch.all(logits[op_mask] != -123.0)


def test_typed_decision_head_base_class_requires_score_options() -> None:
    """ロジットの計算を持たない基底クラスの順伝播が、未実装のエラーになることを検証する。"""
    head = TypedDecisionHead(hidden_size=TYPED_HIDDEN_SIZE)
    option_vectors, op_mask = _typed_head_inputs()
    with pytest.raises(NotImplementedError):
        head(option_vectors, op_mask, torch.tensor([0, 1, 2]))


@for_each_typed_head
@pytest.mark.parametrize("device", AUTOCAST_DEVICES)
def test_typed_decision_head_gradients_match_fp32_under_bf16_autocast(
    head_class: type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead],
    device: str,
) -> None:
    """bf16 の autocast の下の逆伝播で得る全パラメータの勾配が、FP32 の計算と一致することを検証する。"""
    torch.manual_seed(4)
    row_vectors = torch.randn(3, 4, TYPED_HIDDEN_SIZE).to(torch.bfloat16).to(device)
    op_mask = torch.ones(3, 4, dtype=torch.bool, device=device)
    question_type_ids = torch.tensor([0, 1, 2], device=device)

    def parameter_grads(use_autocast: bool) -> dict[str, Tensor]:
        head = _make_type_dependent_head(head_class).to(device)
        head.train()
        with torch.autocast(
            device_type=device, dtype=torch.bfloat16, enabled=use_autocast
        ):
            inputs = row_vectors if use_autocast else row_vectors.float()
            logits = head(inputs, op_mask, question_type_ids)
            loss = -torch.log_softmax(logits, dim=-1)[:, 0].sum()
        loss.backward()
        grads: dict[str, Tensor] = {}
        for name, parameter in head.named_parameters():
            assert parameter.grad is not None, name
            grads[name] = parameter.grad
        return grads

    actual = parameter_grads(use_autocast=True)
    expected = parameter_grads(use_autocast=False)

    assert any(torch.count_nonzero(grad) > 0 for grad in expected.values())
    for name, grad in expected.items():
        assert actual[name].dtype == torch.float32, name
        assert torch.allclose(actual[name], grad, atol=1e-6), name


@for_each_typed_head
def test_typed_decision_head_onnx_export_keeps_contract_and_matches_pytorch(
    head_class: type[FiLMTypedDecisionHead] | type[PerTypeDecisionHead],
    tmp_path: Path,
) -> None:
    """ONNX へのエクスポートで入出力が保たれ、別の形の入力でも PyTorch と一致することを検証する。

    型の番号が入力に残ること、制御フローの演算を含まないこと、ヘッドがトレースの警告を出さないことも確かめる。
    """
    head = _make_type_dependent_head(head_class)
    option_vectors, op_mask = _typed_head_inputs()
    input_names = ["option_vectors", "op_mask", "question_type_ids"]
    onnx_path = tmp_path / "typed_head.onnx"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.onnx.export(
            head,
            (option_vectors, op_mask, torch.tensor([0, 1, 2])),
            str(onnx_path),
            input_names=input_names,
            output_names=["logits"],
            dynamic_axes={
                "option_vectors": {0: "batch_size", 1: "num_options"},
                "op_mask": {0: "batch_size", 1: "num_options"},
                "question_type_ids": {0: "batch_size"},
                "logits": {0: "batch_size", 1: "num_options"},
            },
            opset_version=DEFAULT_OPSET_VERSION,
            dynamo=False,
        )
    tracer_warnings = [
        str(w.message)
        for w in caught
        if issubclass(w.category, torch.jit.TracerWarning)
    ]
    assert tracer_warnings == []

    graph = onnx.load(str(onnx_path)).graph
    assert [value.name for value in graph.input] == input_names
    assert [value.name for value in graph.output] == ["logits"]
    assert {node.op_type for node in graph.node}.isdisjoint({"If", "Loop", "Scan"})

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    torch.manual_seed(6)
    for batch_size, num_options in [(1, 2), (5, 7)]:
        vectors = torch.randn(batch_size, num_options, TYPED_HIDDEN_SIZE)
        mask = torch.ones(batch_size, num_options, dtype=torch.bool)
        mask[0, -1] = False
        # 型の番号は末尾の型から並べ、バッチサイズ 1 でも先頭の型以外を通す。
        type_ids = (torch.arange(batch_size) + 2) % NUM_QUESTION_TYPES
        with torch.no_grad():
            expected = head(vectors, mask, type_ids).numpy()
        actual = np.asarray(
            session.run(
                ["logits"],
                {
                    "option_vectors": vectors.numpy(),
                    "op_mask": mask.numpy(),
                    "question_type_ids": type_ids.numpy(),
                },
            )[0]
        )
        assert actual.shape == (batch_size, num_options)
        np.testing.assert_allclose(actual, expected, atol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__])
