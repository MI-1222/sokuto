"""オプティマイザのパラメータのグループ分け (`training/sft/optim.py`) のテスト。"""

from typing import Any, cast

import torch
from torch import nn
from transformers import ModernBertConfig, ModernBertModel

from models.decision_head import FiLMTypedDecisionHead, JevDecisionModel
from testing.training_doubles import DummyBackboneConfig
from training.sft.optim import get_optimizer_grouped_parameters


def test_get_optimizer_grouped_parameters_differential_lr() -> None:
    """3系統 Differential LR (Backbone, Embed, Head) および Weight Decay 分離の検証。"""

    class MockEmbeddings(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok_embeddings = nn.Embedding(50, 16)

    class MockLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(16, 16)
            self.norm = nn.LayerNorm(16)

    class MockBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = DummyBackboneConfig()
            self.embeddings = MockEmbeddings()
            self.layer = MockLayer()

    backbone = MockBackbone()
    model = JevDecisionModel(backbone=backbone, mlp_hidden_size=16)  # type: ignore[arg-type]

    lr_backbone = 2e-5
    lr_embed = 5e-5
    lr_head = 2e-4
    weight_decay = 0.01
    head_weight_decay = 0.001

    groups = get_optimizer_grouped_parameters(
        model=model,
        lr_backbone=lr_backbone,
        lr_embed=lr_embed,
        lr_head=lr_head,
        weight_decay=weight_decay,
        head_weight_decay=head_weight_decay,
    )

    # backbone、embed、head の各グループが、少なくとも 1 つずつある。
    lrs = {g["lr"] for g in groups}
    assert lrs == {lr_backbone, lr_embed, lr_head}, (
        f"期待される学習率 {lr_backbone, lr_embed, lr_head} に対し、{lrs} が返されました。"
    )

    # weight_decay の値は、0.0 か、指定した減衰率である。
    for g in groups:
        assert g["weight_decay"] in {0.0, weight_decay, head_weight_decay}
        assert len(g["params"]) > 0


def test_optimizer_parameter_assertion() -> None:
    """get_optimizer_grouped_parameters で全可変パラメータが分類されることの検証。"""

    class DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone_layer = nn.Linear(4, 4)
            self.embeddings = nn.Embedding(10, 4)
            self.decision_head = nn.Linear(4, 1)

    model = DummyModel()
    groups = get_optimizer_grouped_parameters(
        model=cast(JevDecisionModel, model),
        lr_backbone=1e-5,
        lr_embed=3e-5,
        lr_head=1e-4,
        weight_decay=0.01,
    )
    total_grouped = sum(len(g["params"]) for g in groups)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    assert total_grouped == len(trainable_params)


def test_optimizer_parameter_groups_exclude_film_from_weight_decay() -> None:
    """FiLM の埋め込みがヘッドの学習率で重み減衰 0 のグループに入り、ヘッドのほかの重みは減衰することの検証。"""

    class ModelWithFiLMHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone_layer = nn.Linear(16, 16)
            self.decision_head = FiLMTypedDecisionHead(hidden_size=16)

    model = ModelWithFiLMHead()
    lr_head = 1e-4
    head_weight_decay = 0.001
    groups = get_optimizer_grouped_parameters(
        model=cast(JevDecisionModel, model),
        lr_backbone=1e-5,
        lr_embed=3e-5,
        lr_head=lr_head,
        weight_decay=0.01,
        head_weight_decay=head_weight_decay,
    )

    def group_of(param: torch.Tensor) -> dict[str, Any]:
        matched = [g for g in groups if any(p is param for p in g["params"])]
        assert len(matched) == 1
        return matched[0]

    head = model.decision_head
    film_group = group_of(head.type_film.weight)
    assert film_group["weight_decay"] == 0.0
    assert film_group["lr"] == lr_head
    scorer_group = group_of(head.option_scorer.dense.weight)
    assert scorer_group["weight_decay"] == head_weight_decay
    assert scorer_group["lr"] == lr_head


def test_optimizer_parameter_groups_give_jev_model_head_the_head_learning_rate() -> (
    None
):
    """`JevDecisionModel` のヘッドの全パラメータが、ヘッドの学習率のグループに入ることの検証。"""
    config = ModernBertConfig(
        num_hidden_layers=1,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
    )
    model = JevDecisionModel(backbone=ModernBertModel(config), mlp_hidden_size=16)
    lr_head = 1e-4
    groups = get_optimizer_grouped_parameters(
        model=model,
        lr_backbone=1e-5,
        lr_embed=3e-5,
        lr_head=lr_head,
        weight_decay=0.01,
    )
    lr_by_param = {id(p): g["lr"] for g in groups for p in g["params"]}

    head_params = list(model.decision_head.parameters())
    assert head_params
    assert all(lr_by_param[id(p)] == lr_head for p in head_params)
    assert all(lr_by_param[id(p)] != lr_head for p in model.backbone.parameters())
