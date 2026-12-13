"""長系列拡張の単体テスト。

YaRN による選択的 RoPE スケーリング (局所窓保護) の動作と数理的整合性を検証する。
"""

import math

import torch
import torch.nn.functional as F
from transformers import ModernBertConfig, ModernBertModel

from models.decision_head import JevDecisionModel
from models.long_context import (
    YaRNScaledRotaryEmbedding,
    apply_yarn_to_modernbert,
)


def test_yarn_scaled_rotary_embedding_math() -> None:
    """YaRN RoPE スケーリングの数理特性 (高周波保護と低周波補間) を検証する。"""
    dim = 64
    original_max = 8192
    target_max = 16384
    scale = 2.0

    yarn = YaRNScaledRotaryEmbedding(
        dim=dim,
        original_max_position=original_max,
        target_max_position=target_max,
        base=160000.0,
        alpha=1.0,
        beta=32.0,
    )

    # 温度補正係数の検証
    expected_mscale = 0.1 * math.log(scale) + 1.0
    assert abs(yarn.mscale - expected_mscale) < 1e-6

    # 出力テンソル形状と有限性の検証
    seq_len = 1024
    device = torch.device("cpu")
    cos, sin = yarn(seq_len=seq_len, device=device)

    assert cos.shape == (seq_len, dim)
    assert sin.shape == (seq_len, dim)
    assert torch.isfinite(cos).all()
    assert torch.isfinite(sin).all()

    # 最高周波数 (pos=0) は未補間 (gamma=1) であるため元の周波数と一致するはず
    original_inv_freq_0 = 1.0
    yarn_inv_freq = yarn.inv_freq
    assert isinstance(yarn_inv_freq, torch.Tensor)
    assert abs(yarn_inv_freq[0].item() - original_inv_freq_0) < 1e-5

    # 最低周波数 (pos=dim-2) は低周波帯域 (gamma=0) で 1/scale 倍に補間されるはず
    base = 160000.0
    pos_last = (dim - 2) / dim
    orig_inv_freq_last = 1.0 / (base**pos_last)
    expected_yarn_last = orig_inv_freq_last / scale
    assert abs(yarn_inv_freq[-1].item() - expected_yarn_last) < 1e-5


def test_apply_yarn_to_modernbert_sliding_window_protection() -> None:
    """ModernBERT の大域層のみに YaRN が適用され、局所スライディング窓層が固定保護されることを検証する。"""
    config = ModernBertConfig(
        hidden_size=64,
        num_attention_heads=4,
        num_hidden_layers=3,
        intermediate_size=128,
        max_position_embeddings=8192,
        local_attention=128,
        layer_types=["full_attention", "sliding_attention", "sliding_attention"],
        rope_parameters={
            "full_attention": {"rope_theta": 160000.0, "rope_type": "default"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    )
    model = ModernBertModel(config)
    rotary_emb = model.rotary_emb

    sliding_freq = rotary_emb.sliding_attention_inv_freq
    full_freq = rotary_emb.full_attention_inv_freq
    assert isinstance(sliding_freq, torch.Tensor)
    assert isinstance(full_freq, torch.Tensor)

    # 適用前の局所層および大域層の周波数を記録
    orig_sliding_inv_freq = sliding_freq.clone()
    orig_full_inv_freq = full_freq.clone()

    # YaRN スケーリングを適用 (8192 -> 16384)
    apply_yarn_to_modernbert(model, target_max_position=16384)

    # 1. 局所層の周波数は一切変更されていないこと (最重要要件)
    assert torch.equal(sliding_freq, orig_sliding_inv_freq)

    # 2. 大域層の周波数は YaRN スケーリングされて変更されていること
    assert not torch.equal(full_freq, orig_full_inv_freq)

    # 3. 大域層の attention_scaling に温度補正係数が設定されていること
    expected_mscale = 0.1 * math.log(2.0) + 1.0
    scaling_attr = rotary_emb.full_attention_attention_scaling
    assert isinstance(scaling_attr, (float, int, torch.Tensor))
    actual_scaling = float(
        scaling_attr.item() if isinstance(scaling_attr, torch.Tensor) else scaling_attr
    )
    assert abs(actual_scaling - expected_mscale) < 1e-5

    # 4. config の max_position_embeddings が更新されていること
    assert model.config.max_position_embeddings == 16384


def test_yarn_applied_model_runs_forward_and_backward() -> None:
    """YaRN を適用したバックボーンで、決定モデルの順伝播と逆伝播が有限の値で通ることを検証する。

    大域注意層の周波数だけがインプレースで変わり、局所窓層の周波数は変わらないことも確かめる。
    """
    config = ModernBertConfig(
        hidden_size=64,
        num_attention_heads=4,
        num_hidden_layers=3,
        intermediate_size=128,
        max_position_embeddings=8192,
        local_attention=128,
        layer_types=["full_attention", "sliding_attention", "sliding_attention"],
        rope_parameters={
            "full_attention": {"rope_theta": 160000.0, "rope_type": "default"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    )
    torch.manual_seed(0)
    backbone = ModernBertModel(config)
    model = JevDecisionModel(backbone=backbone, mlp_hidden_size=64)
    sliding_freq = backbone.rotary_emb.sliding_attention_inv_freq
    full_freq = backbone.rotary_emb.full_attention_inv_freq
    assert isinstance(sliding_freq, torch.Tensor)
    assert isinstance(full_freq, torch.Tensor)
    orig_sliding_freq = sliding_freq.clone()
    orig_full_freq = full_freq.clone()

    apply_yarn_to_modernbert(backbone, target_max_position=16384)

    assert torch.equal(sliding_freq, orig_sliding_freq)
    assert not torch.equal(full_freq, orig_full_freq)

    input_ids = torch.randint(10, 1000, (2, 80))
    attention_mask = torch.ones((2, 80), dtype=torch.long)
    op_indices = torch.tensor([[10, 20, 30, 40], [15, 25, 35, 45]])
    op_mask = torch.ones((2, 4), dtype=torch.bool)
    logits = model(input_ids, attention_mask, op_indices, "choice", op_mask=op_mask)
    assert isinstance(logits, torch.Tensor)
    loss = F.cross_entropy(logits, torch.tensor([1, 2]))
    loss.backward()

    assert torch.isfinite(loss)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(grad).all() for grad in grads)
