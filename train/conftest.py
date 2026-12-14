"""`train/` のテストで共有するフィクスチャ。"""

from typing import cast

import pytest
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedTokenizerFast

from contract import TOKEN_OPTION_MARKER
from models.decision_head import JevDecisionModel
from models.dual_seq import SokutoQueryEvaluator, SokutoStateEncoder

LIGHTWEIGHT_BACKBONE_SOURCE: str = "answerdotai/ModernBERT-base"
"""軽量バックボーンの設定とトークナイザーの取得元。重みは読まず、設定から乱数で初期化する。"""

LIGHTWEIGHT_HIDDEN_SIZE: int = 64
"""軽量バックボーンの隠れ層の次元。"""


@pytest.fixture
def lightweight_backbone_and_tokenizer() -> tuple[nn.Module, PreTrainedTokenizerFast]:
    """2 層で隠れ層が 64 次元の ModernBERT と、`[OP]` を足したトークナイザーを用意する。

    重みは、フィクスチャを作る時点のグローバルな乱数の状態で決まる。

    Returns:
        tuple[nn.Module, PreTrainedTokenizerFast]: 軽量バックボーンとトークナイザー。
    """
    config = AutoConfig.from_pretrained(LIGHTWEIGHT_BACKBONE_SOURCE)
    config.num_hidden_layers = 2
    if hasattr(config, "layer_types") and isinstance(config.layer_types, list):
        config.layer_types = config.layer_types[:2]
    config.hidden_size = LIGHTWEIGHT_HIDDEN_SIZE
    config.intermediate_size = 128
    config.num_attention_heads = 4
    config._attn_implementation = "eager"

    raw_tokenizer = AutoTokenizer.from_pretrained(LIGHTWEIGHT_BACKBONE_SOURCE)
    assert raw_tokenizer is not None
    tokenizer = cast(PreTrainedTokenizerFast, raw_tokenizer)
    if TOKEN_OPTION_MARKER not in tokenizer.get_vocab():
        tokenizer.add_special_tokens(
            {"additional_special_tokens": [TOKEN_OPTION_MARKER]}
        )

    backbone = AutoModel.from_config(config)
    backbone.resize_token_embeddings(len(tokenizer))
    return backbone, tokenizer


@pytest.fixture
def lightweight_model_and_tokenizer(
    lightweight_backbone_and_tokenizer: tuple[nn.Module, PreTrainedTokenizerFast],
) -> tuple[JevDecisionModel, PreTrainedTokenizerFast]:
    """軽量バックボーンに決定ヘッドを付けた推論用の決定モデルと、トークナイザーを用意する。

    Args:
        lightweight_backbone_and_tokenizer (tuple[nn.Module, PreTrainedTokenizerFast]):
            軽量バックボーンとトークナイザー。

    Returns:
        tuple[JevDecisionModel, PreTrainedTokenizerFast]: 評価モードで勾配を持たない決定モデルと、トークナイザー。
    """
    backbone, tokenizer = lightweight_backbone_and_tokenizer
    model = JevDecisionModel(backbone=backbone, mlp_hidden_size=32)
    model.eval()
    model.requires_grad_(False)
    return model, tokenizer


@pytest.fixture
def lightweight_dual_models(
    lightweight_backbone_and_tokenizer: tuple[nn.Module, PreTrainedTokenizerFast],
) -> tuple[SokutoStateEncoder, SokutoQueryEvaluator, PreTrainedTokenizerFast]:
    """軽量バックボーンを共有する State の符号化器と質問の評価器、トークナイザーを用意する。

    Args:
        lightweight_backbone_and_tokenizer (tuple[nn.Module, PreTrainedTokenizerFast]):
            軽量バックボーンとトークナイザー。

    Returns:
        tuple[SokutoStateEncoder, SokutoQueryEvaluator, PreTrainedTokenizerFast]:
            評価モードで勾配を持たない符号化器と評価器、トークナイザー。
    """
    backbone, tokenizer = lightweight_backbone_and_tokenizer
    state_encoder = SokutoStateEncoder(backbone=backbone)
    query_evaluator = SokutoQueryEvaluator(
        backbone=backbone,
        hidden_size=LIGHTWEIGHT_HIDDEN_SIZE,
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
