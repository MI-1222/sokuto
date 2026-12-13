"""長文向けの学習 (`training/long_context_trainer.py`) のテスト。

YaRN、Late Chunking、InSeNT を組み合わせたステップ損失の計算と、型の番号の受け渡しを確かめる。
"""

from typing import Any

import pytest
import torch
from torch import nn
from transformers import ModernBertConfig, ModernBertModel

from models.decision_head import JevDecisionModel
from models.long_context import (
    apply_yarn_to_modernbert,
)
from training.long_context_config import LongContextConfig
from training.long_context_trainer import LongContextTrainer


def test_long_context_pipeline_e2e() -> None:
    """YaRN、Late Chunking、および InSeNT を統合した End-to-End パイプラインを検証する。"""
    hidden_size = 64
    num_heads = 4
    num_layers = 3
    num_options = 4

    config = ModernBertConfig(
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_hidden_layers=num_layers,
        intermediate_size=128,
        max_position_embeddings=8192,
        local_attention=128,
        layer_types=["full_attention", "sliding_attention", "sliding_attention"],
        rope_parameters={
            "full_attention": {"rope_theta": 160000.0, "rope_type": "default"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    )

    backbone = ModernBertModel(config)
    model = JevDecisionModel(backbone=backbone, mlp_hidden_size=64)

    sliding_freq = backbone.rotary_emb.sliding_attention_inv_freq
    assert isinstance(sliding_freq, torch.Tensor)
    orig_sliding_freq = sliding_freq.clone()
    apply_yarn_to_modernbert(backbone, target_max_position=16384)

    # 局所層が不変であることを再確認
    assert torch.equal(sliding_freq, orig_sliding_freq)

    # 2. LongContextTrainer の初期化
    long_config = LongContextConfig(
        use_yarn=True,
        original_max_position=8192,
        target_max_position=16384,
        pooling_strategy="mean",
        top_k_chunks=3,
        use_insent=True,
        lambda_seq=0.2,
        lambda_insent=0.15,
        insent_temperature=0.05,
    )
    trainer = LongContextTrainer(config=long_config, model=model)

    # 3. ダミーバッチ入力の作成
    batch_size = 2
    seq_len = 80
    input_ids = torch.randint(10, 1000, (batch_size, seq_len))
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
    op_indices = torch.tensor([[10, 20, 30, 40], [15, 25, 35, 45]])
    op_mask = torch.ones((batch_size, num_options), dtype=torch.bool)
    labels = torch.tensor([1, 2], dtype=torch.long)

    # 各サンプルの条項スパン (各サンプル 3 チャンク)
    chunk_spans = [
        [(0, 25), (26, 50), (51, 79)],
        [(0, 20), (21, 45), (46, 79)],
    ]
    target_chunk_indices = torch.tensor([0, 1], dtype=torch.long)

    # 4. ステップ損失計算の実行
    total_loss, metrics = trainer.compute_step_loss(
        input_ids=input_ids,
        attention_mask=attention_mask,
        op_indices=op_indices,
        op_mask=op_mask,
        labels=labels,
        chunk_spans=chunk_spans,
        target_chunk_indices=target_chunk_indices,
    )

    # 検証
    assert total_loss.item() > 0.0
    assert torch.isfinite(total_loss)
    assert "total_loss" in metrics
    assert "loss_choice" in metrics
    assert "loss_insent" in metrics
    assert "loss_seq" in metrics
    assert "loss_batch" in metrics
    assert metrics["loss_insent"] > 0.0

    # 勾配逆伝播の検証
    total_loss.backward()
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all()


@pytest.mark.parametrize(
    ("question_types", "expected_ids"),
    [
        (["score", "noul"], [1, 2]),
        (None, [0, 0]),
    ],
    ids=["specified", "omitted"],
)
def test_long_context_trainer_passes_question_type_ids_to_head(
    question_types: list[str] | None,
    expected_ids: list[int],
) -> None:
    """ステップ損失の計算が、サンプルの型をヘッドに渡し、省略時は Choice にすることを検証する。"""
    config = ModernBertConfig(
        num_hidden_layers=1,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
    )
    model = JevDecisionModel(backbone=ModernBertModel(config), mlp_hidden_size=16)
    trainer = LongContextTrainer(
        config=LongContextConfig(use_yarn=False, use_insent=False), model=model
    )
    received: list[torch.Tensor] = []

    def record_type_ids(module: nn.Module, args: Any) -> None:
        received.append(args[2])

    handle = model.decision_head.register_forward_pre_hook(record_type_ids)
    try:
        total_loss, _ = trainer.compute_step_loss(
            input_ids=torch.arange(32).reshape(2, 16),
            attention_mask=torch.ones((2, 16), dtype=torch.long),
            op_indices=torch.tensor([[2, 6], [1, 5]]),
            op_mask=torch.ones((2, 2), dtype=torch.bool),
            labels=torch.tensor([0, 1]),
            question_types=question_types,
        )
    finally:
        handle.remove()

    assert [ids.tolist() for ids in received] == [expected_ids]
    assert torch.isfinite(total_loss)
