"""SFT 学習モジュール (config, loss, metrics, trainer) の単体テスト。

設定シリアライズ、マスク付き損失計算の数値妥当性、
多面的メトリクス集計、および小規模学習ループの統合動作を検証する。
"""

import dataclasses
import random
from collections import Counter
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from accelerate import Accelerator
from torch import nn
from torch.utils.data import DataLoader, Dataset, SequentialSampler
from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

from data.formatter import format_prompt
from data.length_grouping import (
    LengthGroupedBatchSampler,
    compute_padding_ratio,
)
from data.schema import QuestionType, UnifiedSample
from data.type_sampler import TypeTemperatureSampler
from models.backbone import DEFAULT_MODERNBERT_MODEL_ID, prepare_backbone_and_tokenizer
from models.decision_head import FiLMTypedDecisionHead, JevDecisionModel
from training import trainer
from training.config import SFTConfig
from training.loss import (
    AsymmetricBCELoss,
    AsymmetricLoss,
    EarthMoverDistanceLoss,
    JevMultiTaskLoss,
    LabelSmoothedFocalLoss,
    MaskedCrossEntropyLoss,
    RankedProbabilityScoreLoss,
)
from training.metrics import MetricsTracker
from training.trainer import (
    SFTDataset,
    SFTTrainer,
    get_optimizer_grouped_parameters,
    sft_collate_fn,
)


def test_sft_config_yaml_json_serialization(tmp_path: Path) -> None:
    """SFTConfig の YAML および JSON 双方向シリアライズの検証。"""
    config = SFTConfig(
        model_name_or_path="test/model-id",
        batch_size=8,
        learning_rate_backbone=1e-5,
        learning_rate_embed=3e-5,
        learning_rate_head=5e-4,
        num_epochs=5,
        early_stopping_patience=2,
        eval_metric="choice_accuracy",
        seed=123,
        output_dir=str(tmp_path / "runs"),
    )

    # 1. YAML の検証
    yaml_path = tmp_path / "config.yaml"
    config.save_yaml(yaml_path)
    loaded_yaml = SFTConfig.from_yaml(yaml_path)
    assert loaded_yaml.model_name_or_path == "test/model-id"
    assert loaded_yaml.batch_size == 8
    assert loaded_yaml.learning_rate_embed == 3e-5
    assert loaded_yaml.learning_rate_head == 5e-4
    assert loaded_yaml.early_stopping_patience == 2
    assert loaded_yaml.eval_metric == "choice_accuracy"
    assert loaded_yaml.seed == 123

    # 2. JSON の検証
    json_path = tmp_path / "config.json"
    config.save_json(json_path)
    loaded_json = SFTConfig.from_json(json_path)
    assert loaded_json.num_epochs == 5
    assert loaded_json.learning_rate_embed == 3e-5
    assert loaded_json.output_dir == str(tmp_path / "runs")

    # 3. 自動判別 save() の検証
    auto_yaml = tmp_path / "auto.yml"
    config.save(auto_yaml)
    assert auto_yaml.exists()
    assert SFTConfig.from_yaml(auto_yaml).batch_size == 8


def test_sft_config_score_loss_type_defaults_to_rps_and_roundtrips(
    tmp_path: Path,
) -> None:
    """`score_loss_type` の既定が `rps` で、YAML と JSON を経由しても保たれることを確かめる。

    旧い設定ファイル (キー無し) は既定の `rps` として読み込まれる。
    """
    assert SFTConfig().score_loss_type == "rps"

    config = SFTConfig(score_loss_type="emd")
    yaml_path = tmp_path / "config.yaml"
    config.save_yaml(yaml_path)
    assert SFTConfig.from_yaml(yaml_path).score_loss_type == "emd"
    json_path = tmp_path / "config.json"
    config.save_json(json_path)
    assert SFTConfig.from_json(json_path).score_loss_type == "emd"

    legacy = SFTConfig.from_dict({"batch_size": 8})
    assert legacy.score_loss_type == "rps"


@pytest.mark.parametrize(
    ("score_loss_type", "expected_class"),
    [("rps", RankedProbabilityScoreLoss), ("emd", EarthMoverDistanceLoss)],
)
def test_sft_trainer_passes_score_loss_type_to_loss_fn(
    tmp_path: Path, score_loss_type: str, expected_class: type[nn.Module]
) -> None:
    """設定の `score_loss_type` が、`SFTTrainer` の損失に届くことを確かめる。"""
    config = SFTConfig(
        score_loss_type=score_loss_type,
        output_dir=str(tmp_path / "runs"),
    )
    model = JevDecisionModel(
        backbone=DummyBackbone(vocab_size=50, hidden_size=16),  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    trainer = SFTTrainer(
        config=config,
        model=model,
        tokenizer=cast(PreTrainedTokenizerFast, DummyTokenizer()),
        op_token_id=99,
    )
    assert isinstance(trainer.loss_fn, JevMultiTaskLoss)
    assert type(trainer.loss_fn.score_loss_fn) is expected_class


def test_sft_config_label_smoothing_default_and_roundtrip(tmp_path: Path) -> None:
    """`label_smoothing` の既定と、YAML、JSON を経由した保持を確かめる。

    既定は平滑化の無い CE である。旧い設定ファイル (キー無し) は既定で読み込まれる。
    """
    assert SFTConfig().label_smoothing == 0.0

    config = SFTConfig(label_smoothing=0.01)
    yaml_path = tmp_path / "config.yaml"
    config.save_yaml(yaml_path)
    assert SFTConfig.from_yaml(yaml_path).label_smoothing == 0.01
    json_path = tmp_path / "config.json"
    config.save_json(json_path)
    assert SFTConfig.from_json(json_path).label_smoothing == 0.01

    assert SFTConfig.from_dict({"batch_size": 8}).label_smoothing == 0.0


@pytest.mark.parametrize("label_smoothing", [0.0, 0.01], ids=["e0", "e001"])
def test_sft_trainer_passes_label_smoothing_to_choice_loss_fn(
    tmp_path: Path, label_smoothing: float
) -> None:
    """設定の `label_smoothing` が、`SFTTrainer` の Choice の損失に届くことを確かめる。"""
    config = SFTConfig(
        label_smoothing=label_smoothing,
        output_dir=str(tmp_path / "runs"),
    )
    model = JevDecisionModel(
        backbone=DummyBackbone(vocab_size=50, hidden_size=16),  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    trainer = SFTTrainer(
        config=config,
        model=model,
        tokenizer=cast(PreTrainedTokenizerFast, DummyTokenizer()),
        op_token_id=99,
    )
    assert isinstance(trainer.loss_fn, JevMultiTaskLoss)
    choice_loss_fn = trainer.loss_fn.choice_loss_fn
    assert isinstance(choice_loss_fn, LabelSmoothedFocalLoss)
    assert choice_loss_fn.label_smoothing == label_smoothing


def test_sft_config_noul_loss_fields_default_and_roundtrip(tmp_path: Path) -> None:
    """`noul_loss_type` と `noul_label_smoothing` の既定と、YAML、JSON を経由した保持を確かめる。

    既定は平滑化の無い BCE である。旧い設定ファイル (キー無し) は既定で読み込まれる。
    """
    default = SFTConfig()
    assert default.noul_loss_type == "bce"
    assert default.noul_label_smoothing == 0.0

    config = SFTConfig(noul_loss_type="asl", noul_label_smoothing=0.05)
    yaml_path = tmp_path / "config.yaml"
    config.save_yaml(yaml_path)
    loaded_yaml = SFTConfig.from_yaml(yaml_path)
    assert loaded_yaml.noul_loss_type == "asl"
    assert loaded_yaml.noul_label_smoothing == 0.05
    json_path = tmp_path / "config.json"
    config.save_json(json_path)
    loaded_json = SFTConfig.from_json(json_path)
    assert loaded_json.noul_loss_type == "asl"
    assert loaded_json.noul_label_smoothing == 0.05

    legacy = SFTConfig.from_dict({"batch_size": 8})
    assert legacy.noul_loss_type == "bce"
    assert legacy.noul_label_smoothing == 0.0


@pytest.mark.parametrize(
    ("noul_loss_type", "expected_class"),
    [("bce", AsymmetricBCELoss), ("asl", AsymmetricLoss)],
)
def test_sft_trainer_passes_noul_loss_type_to_loss_fn(
    tmp_path: Path, noul_loss_type: str, expected_class: type[nn.Module]
) -> None:
    """設定の `noul_loss_type` が、`SFTTrainer` の損失に届くことを確かめる。"""
    config = SFTConfig(
        noul_loss_type=noul_loss_type,
        output_dir=str(tmp_path / "runs"),
    )
    model = JevDecisionModel(
        backbone=DummyBackbone(vocab_size=50, hidden_size=16),  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    trainer = SFTTrainer(
        config=config,
        model=model,
        tokenizer=cast(PreTrainedTokenizerFast, DummyTokenizer()),
        op_token_id=99,
    )
    assert isinstance(trainer.loss_fn, JevMultiTaskLoss)
    assert type(trainer.loss_fn.noul_loss_fn) is expected_class


def test_sft_trainer_passes_noul_label_smoothing_to_loss_fn(tmp_path: Path) -> None:
    """設定の `noul_label_smoothing` が、`SFTTrainer` の Noul の損失に届くことを確かめる。"""
    config = SFTConfig(
        noul_label_smoothing=0.05,
        output_dir=str(tmp_path / "runs"),
    )
    model = JevDecisionModel(
        backbone=DummyBackbone(vocab_size=50, hidden_size=16),  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    trainer = SFTTrainer(
        config=config,
        model=model,
        tokenizer=cast(PreTrainedTokenizerFast, DummyTokenizer()),
        op_token_id=99,
    )
    assert isinstance(trainer.loss_fn, JevMultiTaskLoss)
    noul_loss_fn = trainer.loss_fn.noul_loss_fn
    assert isinstance(noul_loss_fn, AsymmetricBCELoss)
    assert noul_loss_fn.label_smoothing == 0.05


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

    # 少なくとも backbone, embed, head の各グループが存在すること
    lrs = {g["lr"] for g in groups}
    assert lrs == {lr_backbone, lr_embed, lr_head}, (
        f"期待される学習率 {lr_backbone, lr_embed, lr_head} に対し、{lrs} が返されました。"
    )

    # weight_decay の値が 0.0 または指定された減衰率であること
    for g in groups:
        assert g["weight_decay"] in {0.0, weight_decay, head_weight_decay}
        assert len(g["params"]) > 0


def test_masked_cross_entropy_loss_padding_immunity() -> None:
    """パディング候補のロジットが損失計算に影響を与えないことの検証。

    有効候補のみの損失値と、パディング候補に極端な値(巨大な正の値)を
    代入したマスク付き損失値が一致することを確認する。
    """
    # サンプル0は2択、サンプル1は3択
    op_mask = torch.tensor(
        [
            [True, True, False, False],
            [True, True, True, False],
        ],
        dtype=torch.bool,
    )
    labels = torch.tensor([1, 0], dtype=torch.long)

    # 基準ロジット
    logits_base = torch.tensor(
        [
            [1.0, 2.0, -100.0, -100.0],
            [3.0, 1.0, 0.5, -100.0],
        ],
        dtype=torch.float32,
    )

    # 無効候補にノイズや極端に大きなロジットを入れたテンソル
    logits_noisy = logits_base.clone()
    logits_noisy[0, 2:] = 999.0  # 本来なら Softmax を歪ませる巨大な値
    logits_noisy[1, 3] = 999.0

    loss_fn = MaskedCrossEntropyLoss(mask_value=-1e4)

    loss_base = loss_fn(logits_base, labels, op_mask)
    loss_noisy = loss_fn(logits_noisy, labels, op_mask)

    # マスクにより無効候補の値が遮断され、損失が完全に一致すること
    assert torch.isclose(loss_base, loss_noisy, atol=1e-5), (
        f"損失が一致しません: base={loss_base.item()}, noisy={loss_noisy.item()}。"
    )


def test_metrics_tracker_aggregation() -> None:
    """MetricsTracker の多面的集計(Choice, Score MAE, Noul, 合成ネガティブ)の検証。"""
    tracker = MetricsTracker()

    logits = torch.tensor(
        [
            [2.0, 0.5, -10.0],  # sample 0: pred=0, label=0 (正解), 2択
            [0.1, 1.8, 0.2],  # sample 1: pred=1, label=2 (不正解), 3択
            [3.0, 0.1, -10.0],  # sample 2: pred=0 (true), label=0, 2択
        ],
        dtype=torch.float32,
    )
    labels = torch.tensor([0, 2, 0], dtype=torch.long)
    op_mask = torch.tensor(
        [
            [True, True, False],
            [True, True, True],
            [True, True, False],
        ],
        dtype=torch.bool,
    )
    question_types = [
        QuestionType.CHOICE.value,
        QuestionType.SCORE.value,
        QuestionType.NOUL.value,
    ]
    is_negatives = [False, True, False]

    tracker.update(
        loss=0.5,
        logits=logits,
        labels=labels,
        op_mask=op_mask,
        question_types=question_types,
        is_negatives=is_negatives,
    )

    metrics = tracker.compute()

    # 全体精度: 3サンプル中2正解 -> 2/3 = 0.6667
    assert metrics["total_samples"] == 3
    assert metrics["accuracy"] == pytest.approx(0.6667, abs=1e-3)

    # タイプ別
    assert metrics["choice_accuracy"] == 1.0
    assert metrics["score_accuracy"] == 0.0
    assert "score_mae" in metrics
    assert metrics["noul_accuracy"] == 1.0

    # バケット別 (2択が2件、3択が1件)
    assert metrics["bucket_2_total"] == 2
    assert metrics["bucket_2_accuracy"] == 1.0
    assert metrics["bucket_3_5_total"] == 1
    assert metrics["bucket_3_5_accuracy"] == 0.0


class DummyBackboneConfig:
    """ダミーのバックボーン設定。"""

    hidden_size: int = 16


class DummyBackbone(nn.Module):
    """単体テスト用の軽量ダミーバックボーン。"""

    def __init__(self, vocab_size: int = 100, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = DummyBackboneConfig()
        self.embedding = nn.Embedding(vocab_size, hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
        class Output:
            def __init__(self, hidden_state: torch.Tensor) -> None:
                self.last_hidden_state = hidden_state

        emb = self.embedding(input_ids)
        return Output(emb)


class DummyTokenizer:
    """単体テスト用のモックトークナイザー。"""

    pad_token_id: int = 0

    def save_pretrained(self, output_dir: Path | str) -> None:
        p = Path(output_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "tokenizer.json").write_text("{}", encoding="utf-8")


def test_sft_trainer_dry_run(tmp_path: Path) -> None:
    """SFTTrainer のドライランと成果物保存(config, metadata, metrics)の検証。"""
    config = SFTConfig(
        num_epochs=1,
        batch_size=2,
        seed=42,
        output_dir=str(tmp_path / "runs"),
    )

    dummy_backbone = DummyBackbone(vocab_size=50, hidden_size=16)
    dummy_model = JevDecisionModel(
        backbone=dummy_backbone,  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    dummy_tokenizer = DummyTokenizer()

    trainer = SFTTrainer(
        config=config,
        model=dummy_model,
        tokenizer=cast(PreTrainedTokenizerFast, dummy_tokenizer),
        op_token_id=99,
    )

    # 成果物ディレクトリが生成されていること
    assert trainer.run_dir.exists()

    # モック DataLoader の用意
    batch = {
        "input_ids": torch.randint(1, 40, (2, 8), dtype=torch.long),
        "attention_mask": torch.ones((2, 8), dtype=torch.long),
        "op_indices": torch.tensor([[2, 5], [1, 4]], dtype=torch.long),
        "op_mask": torch.tensor([[True, True], [True, True]], dtype=torch.bool),
        "labels": torch.tensor([0, 1], dtype=torch.long),
        "question_types": ["choice", "choice"],
        "is_negatives": torch.tensor([False, False], dtype=torch.bool),
    }

    # evaluate の動作確認
    eval_metrics = trainer.evaluate(
        dummy_model, cast(DataLoader[dict[str, Any]], [batch])
    )
    assert "accuracy" in eval_metrics
    assert "loss" in eval_metrics

    # チェックポイント保存の動作確認
    ckpt_dir = trainer.save_checkpoint(dummy_model, eval_metrics, is_best=True)
    assert (ckpt_dir / "model.pt").exists()
    assert (ckpt_dir / "tokenizer" / "tokenizer.json").exists()
    assert (ckpt_dir / "metrics.json").exists()

    # train() 全体フローの動作確認 (モックデータローダーを使用)
    sample_dataset = SFTDataset(
        samples=[],
        tokenizer=cast(PreTrainedTokenizerFast, dummy_tokenizer),
        op_token_id=99,
    )
    mock_loader = [batch]
    loader_typed = cast(DataLoader[dict[str, Any]], mock_loader)

    class DummyTrainer(SFTTrainer):
        """テスト用のモックデータ供給 Trainer。"""

        def prepare_data(
            self,
        ) -> tuple[DataLoader[dict[str, Any]], DataLoader[dict[str, Any]], SFTDataset]:
            return loader_typed, loader_typed, sample_dataset

    test_trainer = DummyTrainer(
        config=config,
        model=dummy_model,
        tokenizer=cast(PreTrainedTokenizerFast, dummy_tokenizer),
        op_token_id=99,
    )

    summary = test_trainer.train()
    assert "best_accuracy" in summary
    assert "run_dir" in summary
    assert (test_trainer.run_dir / "config.yaml").exists()
    assert (test_trainer.run_dir / "config.json").exists()
    assert (test_trainer.run_dir / "run_metadata.json").exists()
    assert (test_trainer.run_dir / "metrics_history.json").exists()
    assert (test_trainer.run_dir / "final_summary.md").exists()


def test_run_sft_cli_argument_parsing(tmp_path: Path) -> None:
    """run_sft の CLI 引数解析および設定上書きの動作検証。"""
    from training.run_sft import build_config_from_args, parse_args

    # 1. デフォルト設定の検証
    args = parse_args([])
    config = build_config_from_args(args)
    assert config.learning_rate_backbone == 2e-5
    assert config.learning_rate_embed == 5e-5
    assert config.learning_rate_head == 2e-4
    assert config.num_epochs == 5

    # 2. CLI 引数による上書きの検証
    cli_args = [
        "--model-name-or-path",
        "custom/model",
        "--dataset-names",
        "jglue_jnli",
        "jglue_jsts",
        "--lr-backbone",
        "1e-5",
        "--lr-embed",
        "3e-5",
        "--lr-head",
        "1e-4",
        "--num-epochs",
        "10",
        "--batch-size",
        "32",
        "--output-dir",
        str(tmp_path / "custom_run"),
    ]
    parsed = parse_args(cli_args)
    custom_config = build_config_from_args(parsed)
    assert custom_config.model_name_or_path == "custom/model"
    assert custom_config.dataset_names == ["jglue_jnli", "jglue_jsts"]
    assert custom_config.learning_rate_backbone == 1e-5
    assert custom_config.learning_rate_embed == 3e-5
    assert custom_config.learning_rate_head == 1e-4
    assert custom_config.num_epochs == 10
    assert custom_config.batch_size == 32
    assert custom_config.output_dir == str(tmp_path / "custom_run")


def test_composite_metric_calculation() -> None:
    """MetricsTracker における複合評価指標 (composite_metric) 算出の検証。"""
    tracker = MetricsTracker()

    # Choice, Score, Noul の3サンプルを投入
    # sample 0: Choice 正解 (acc=1.0)
    # sample 1: Score 誤差 0.5 (mae=0.5 -> score_component = 1.0 - 0.5 = 0.5)
    # sample 2: Noul 正解 (acc=1.0)
    logits = torch.tensor(
        [
            [2.0, 0.0],
            [0.0, 2.0],
            [2.0, 0.0],
        ],
        dtype=torch.float32,
    )
    labels = torch.tensor([0, 1, 0], dtype=torch.long)
    op_mask = torch.tensor([[True, True], [True, True], [True, True]], dtype=torch.bool)
    question_types = [
        QuestionType.CHOICE.value,
        QuestionType.SCORE.value,
        QuestionType.NOUL.value,
    ]

    tracker.update(
        loss=0.3,
        logits=logits,
        labels=labels,
        op_mask=op_mask,
        question_types=question_types,
    )

    metrics = tracker.compute()
    assert "composite_metric" in metrics
    # composite_score = 0.50 * 1.0 + 0.25 * (1.0 - 0.5) + 0.25 * 1.0
    # 期待値: 0.50 + 0.125 + 0.25 = 0.875 -> 0.875
    expected_composite = (
        0.50 * 1.0 + 0.25 * (1.0 - min(metrics["score_mae"], 1.0)) + 0.25 * 1.0
    )
    assert metrics["composite_metric"] == pytest.approx(
        round(expected_composite, 4), abs=1e-3
    )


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


def test_evaluate_position_bias(tmp_path: Path) -> None:
    """SFTTrainer.evaluate_position_bias による選択肢順序シャッフル不変性の検証。"""
    config = SFTConfig(
        output_dir=str(tmp_path / "runs"),
        evaluate_position_bias=True,
    )

    class DummyModelWithForward(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy_param = nn.Parameter(torch.zeros(1))

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            op_indices: torch.Tensor,
            question_type: QuestionType,
        ) -> torch.Tensor:
            assert question_type == QuestionType.CHOICE
            # 常に第1候補(インデックス0)に高いロジットを出力するモデル (強い位置バイアスを持つ)
            batch_size, num_options = op_indices.shape
            logits = torch.zeros((batch_size, num_options))
            logits[:, 0] = 5.0
            return logits

    from models.backbone import (
        DEFAULT_MODERNBERT_MODEL_ID,
        prepare_backbone_and_tokenizer,
    )

    _, tokenizer, op_token_id = prepare_backbone_and_tokenizer(
        DEFAULT_MODERNBERT_MODEL_ID
    )

    trainer = SFTTrainer(
        config=config,
        model=cast(JevDecisionModel, DummyModelWithForward()),
        tokenizer=tokenizer,
        op_token_id=op_token_id,
    )

    sample = UnifiedSample(
        sample_id="choice_01",
        dataset_name="test_dataset",
        question_type=QuestionType.CHOICE,
        state="ユーザーの問い合わせです。",
        instructions="カテゴリを選択してください。",
        criteria={"hw": "ハードウェア障害", "sw": "ソフトウェア障害"},
        target="hw",
    )

    bias_result = trainer.evaluate_position_bias(
        model=trainer.model,
        val_samples=[sample],
        threshold=0.03,
    )

    assert "position_bias_max_delta" in bias_result
    assert "position_bias_mean_delta" in bias_result
    assert "position_bias_pass_rate" in bias_result
    assert bias_result["position_bias_evaluated_samples"] == 1


def test_save_checkpoint_includes_backbone_config(tmp_path: Path) -> None:
    """save_checkpoint がバックボーンの Hugging Face 設定を保存することの検証。"""
    config = SFTConfig(
        output_dir=str(tmp_path / "runs"),
    )

    class MockConfig:
        hidden_size: int = 4

        def save_pretrained(self, save_dir: Path | str) -> None:
            p = Path(save_dir)
            p.mkdir(parents=True, exist_ok=True)
            (p / "config.json").write_text(
                '{"model_type": "modernbert"}', encoding="utf-8"
            )

    class MockBackboneWithConfig(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = MockConfig()
            self.linear = nn.Linear(4, 4)

    dummy_model = JevDecisionModel(
        backbone=cast(Any, MockBackboneWithConfig()),
        mlp_hidden_size=4,
    )
    dummy_tokenizer = DummyTokenizer()

    trainer = SFTTrainer(
        config=config,
        model=dummy_model,
        tokenizer=cast(PreTrainedTokenizerFast, dummy_tokenizer),
        op_token_id=99,
    )

    ckpt_dir = trainer.save_checkpoint(dummy_model, {"loss": 0.5}, is_best=True)
    assert (ckpt_dir / "config.json").exists()
    assert (ckpt_dir / "model.pt").exists()
    assert (ckpt_dir / "tokenizer" / "tokenizer.json").exists()


def test_sft_config_description_bias_weight_default_and_roundtrip(
    tmp_path: Path,
) -> None:
    """`description_bias_weight` の既定が 0 (無効) で、YAML、JSON を経由しても保たれることを確かめる。

    旧い設定ファイル (キー無し) は既定の 0 として読み込まれる。
    """
    assert SFTConfig().description_bias_weight == 0.0

    config = SFTConfig(description_bias_weight=0.03)
    yaml_path = tmp_path / "config.yaml"
    config.save_yaml(yaml_path)
    assert SFTConfig.from_yaml(yaml_path).description_bias_weight == 0.03
    json_path = tmp_path / "config.json"
    config.save_json(json_path)
    assert SFTConfig.from_json(json_path).description_bias_weight == 0.03

    assert SFTConfig.from_dict({"batch_size": 8}).description_bias_weight == 0.0


@pytest.mark.parametrize("weight", [0.0, 0.03], ids=["off", "on"])
def test_sft_trainer_passes_description_bias_weight_to_loss_fn(
    tmp_path: Path, weight: float
) -> None:
    """設定の `description_bias_weight` が、`SFTTrainer` の損失に届くことを確かめる。"""
    config = SFTConfig(
        description_bias_weight=weight,
        output_dir=str(tmp_path / "runs"),
    )
    model = JevDecisionModel(
        backbone=DummyBackbone(vocab_size=50, hidden_size=16),  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    trainer = SFTTrainer(
        config=config,
        model=model,
        tokenizer=cast(PreTrainedTokenizerFast, DummyTokenizer()),
        op_token_id=99,
    )
    assert isinstance(trainer.loss_fn, JevMultiTaskLoss)
    assert trainer.loss_fn.description_bias_weight == weight


def _collate_item(num_options: int, flags: list[bool] | None) -> dict[str, Any]:
    """`sft_collate_fn` へ渡す、1 サンプル分の辞書を作る。

    Args:
        num_options (int): 候補数。
        flags (list[bool] | None): 説明文の有無。`None` なら `has_description` を含めない。

    Returns:
        dict[str, Any]: 単一サンプルの辞書。
    """
    item: dict[str, Any] = {
        "input_ids": torch.arange(1, 7, dtype=torch.long),
        "attention_mask": torch.ones(6, dtype=torch.long),
        "op_indices": torch.arange(num_options, dtype=torch.long),
        "label": torch.tensor(0, dtype=torch.long),
        "question_type": "choice",
        "is_negative": False,
    }
    if flags is not None:
        item["has_description"] = torch.tensor(flags, dtype=torch.bool)
    return item


def test_sft_collate_fn_pads_has_description_with_false() -> None:
    """`has_description` が `[batch_size, max_options]` になり、不足する位置は `False` で埋まることを確かめる。"""
    batch = [
        _collate_item(4, [True, False, True, False]),
        _collate_item(2, [False, True]),
    ]

    collated = sft_collate_fn(batch, pad_token_id=0)

    flags = collated["has_description"]
    assert flags.dtype == torch.bool
    assert flags.tolist() == [[True, False, True, False], [False, True, False, False]]
    assert flags.shape == collated["op_mask"].shape


def test_sft_collate_fn_omits_has_description_when_any_item_lacks_it() -> None:
    """一部でも `has_description` が無い場合は、推測で埋めずに出力から省くことを確かめる。"""
    batch = [_collate_item(2, [True, False]), _collate_item(2, None)]

    collated = sft_collate_fn(batch, pad_token_id=0)

    assert "has_description" not in collated


def test_sft_dataset_item_has_description_follows_shuffled_candidates() -> None:
    """`SFTDataset` の出力が、並べ替えの後の順の `has_description` を含むことを確かめる。"""
    _, tokenizer, op_token_id = prepare_backbone_and_tokenizer(
        DEFAULT_MODERNBERT_MODEL_ID
    )
    criteria = {
        "activate_my_card": "新しく届いたカードを有効にする",
        "lost_or_stolen": "",
        "card_arrival": "カードの配送状況",
        "pin_blocked": "",
    }
    sample = UnifiedSample(
        dataset_name="banking77",
        sample_id="b_dataset_flags",
        question_type=QuestionType.CHOICE,
        state="I lost my card.",
        instructions="カテゴリを選択せよ。",
        criteria=criteria,
        target="lost_or_stolen",
    )
    dataset = SFTDataset(
        samples=[sample], tokenizer=tokenizer, op_token_id=op_token_id, is_train=True
    )

    orders: list[list[str]] = []
    for epoch in range(4):
        dataset.set_epoch(epoch)
        item = dataset[0]
        # `JevDataset` と同じ式で並べ替えのシードを求め、期待する候補の順を再現する。
        seed = (dataset.base_seed + epoch * 1_000_003 + 0) & 0xFFFFFFFF
        _, option_keys = format_prompt(sample, shuffle_options=True, seed=seed)
        orders.append(option_keys)
        expected = [bool(criteria[key].strip()) for key in option_keys]
        assert item["has_description"].tolist() == expected
        assert option_keys[int(item["label"])] == "lost_or_stolen"
    # 並べ替えが毎回恒等では、追従の検査にならない。
    assert any(order != list(criteria) for order in orders)


def test_sft_trainer_train_epoch_passes_has_description_to_loss_fn(
    tmp_path: Path,
) -> None:
    """学習と検証の損失の呼び出しが、バッチの `has_description` をそのまま渡すことを確かめる。"""

    class SpyLoss(JevMultiTaskLoss):
        """`has_description` を記録する損失。"""

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.received: list[torch.Tensor | None] = []

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            self.received.append(kwargs.get("has_description"))
            return super().forward(*args, **kwargs)

    config = SFTConfig(
        num_epochs=1,
        batch_size=2,
        description_bias_weight=0.03,
        output_dir=str(tmp_path / "runs"),
    )
    model = JevDecisionModel(
        backbone=DummyBackbone(vocab_size=50, hidden_size=16),  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    tokenizer = cast(PreTrainedTokenizerFast, DummyTokenizer())
    flags = torch.tensor([[True, False], [False, True]], dtype=torch.bool)
    batch = {
        "input_ids": torch.randint(1, 40, (2, 8), dtype=torch.long),
        "attention_mask": torch.ones((2, 8), dtype=torch.long),
        "op_indices": torch.tensor([[2, 5], [1, 4]], dtype=torch.long),
        "op_mask": torch.ones((2, 2), dtype=torch.bool),
        "labels": torch.tensor([0, 1], dtype=torch.long),
        "question_types": ["choice", "choice"],
        "is_negatives": torch.tensor([False, False], dtype=torch.bool),
        "has_description": flags,
    }
    loader = cast(DataLoader[dict[str, Any]], [batch])
    dataset = SFTDataset(samples=[], tokenizer=tokenizer, op_token_id=99)

    class DummyTrainer(SFTTrainer):
        """モックのデータを供給する Trainer。"""

        def prepare_data(
            self,
        ) -> tuple[DataLoader[dict[str, Any]], DataLoader[dict[str, Any]], SFTDataset]:
            return loader, loader, dataset

    trainer = DummyTrainer(
        config=config, model=model, tokenizer=tokenizer, op_token_id=99
    )
    spy = SpyLoss(description_bias_weight=0.03)
    trainer.loss_fn = spy

    trainer.train()

    # 学習と検証の両方の呼び出しが、同じフラグを受け取る。
    assert len(spy.received) >= 2
    for received in spy.received:
        assert received is not None
        assert received.tolist() == flags.tolist()


def test_sft_config_type_sampling_alpha_default_and_roundtrip(tmp_path: Path) -> None:
    """`type_sampling_alpha` の既定が 0.5 で、YAML、JSON を経由しても保たれることを確かめる。"""
    assert SFTConfig().type_sampling_alpha == 0.5

    config = SFTConfig(type_sampling_alpha=1.0)
    yaml_path = config.save_yaml(tmp_path / "config.yaml")
    assert SFTConfig.from_yaml(yaml_path).type_sampling_alpha == 1.0
    json_path = config.save_json(tmp_path / "config.json")
    assert SFTConfig.from_json(json_path).type_sampling_alpha == 1.0

    # キーが無い旧い設定は、既定値で読み込まれる。
    assert SFTConfig.from_dict({"batch_size": 8}).type_sampling_alpha == 0.5


@pytest.mark.parametrize("alpha", [-0.5, float("nan"), float("inf")])
def test_sft_trainer_rejects_invalid_type_sampling_alpha(
    tmp_path: Path, alpha: float
) -> None:
    """不正な `type_sampling_alpha` は、データを読む前の構築の時点で `ValueError` になることを確かめる。"""
    config = SFTConfig(type_sampling_alpha=alpha, output_dir=str(tmp_path / "runs"))
    model = JevDecisionModel(
        backbone=DummyBackbone(vocab_size=50, hidden_size=16),  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    with pytest.raises(ValueError, match="alpha"):
        SFTTrainer(
            config=config,
            model=model,
            tokenizer=cast(PreTrainedTokenizerFast, DummyTokenizer()),
            op_token_id=99,
        )


def _typed_sample(index: int, question_type: QuestionType) -> UnifiedSample:
    """型ごとの最小のサンプルを作る。"""
    criteria = {
        QuestionType.CHOICE: ({"a": "候補 A", "b": "候補 B"}, "a"),
        QuestionType.SCORE: ({"0": "低い", "1": "高い"}, "0"),
        QuestionType.NOUL: ({"true": "真", "false": "偽"}, "true"),
    }[question_type]
    return UnifiedSample(
        dataset_name="fake",
        sample_id=f"{question_type.value}_{index}",
        question_type=question_type,
        state="入力文。",
        instructions="判定せよ。",
        criteria=criteria[0],
        target=criteria[1],
    )


class _FakeNegativeInjector:
    """注入した合成負例 (Choice) を末尾に足す、テスト用の注入器。"""

    def inject(self, samples: list[UnifiedSample], split: str) -> list[UnifiedSample]:
        return [*samples, _typed_sample(900, QuestionType.CHOICE)]


class _FakeBuilder:
    """型の偏ったサンプルを返す、テスト用のデータセット構築器。"""

    def __init__(self, seed: int, negative_ratio: float) -> None:
        self.negative_injector = _FakeNegativeInjector()

    def stream_samples(
        self,
        dataset_names: list[str] | None,
        split: str,
        max_samples_per_dataset: int | None,
    ) -> list[UnifiedSample]:
        counts = {
            QuestionType.CHOICE: 40,
            QuestionType.SCORE: 9,
            QuestionType.NOUL: 16,
        }
        samples: list[UnifiedSample] = []
        for question_type, count in counts.items():
            samples.extend(_typed_sample(i, question_type) for i in range(count))
        return samples


def _build_trainer_with_fake_builder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    alpha: float,
    **config_overrides: Any,
) -> SFTTrainer:
    """データセット構築器を差し替えた `SFTTrainer` を作る。

    `DummyTokenizer` はトークナイズできないため、既定では長さ順のバッチ化を無効にして、
    型の温度サンプラーだけを確かめる。長さ順のバッチ化を確かめるテストは、有効にして、
    トークン長の算出を差し替える。
    """
    monkeypatch.setattr("training.trainer.UnifiedDatasetBuilder", _FakeBuilder)
    overrides: dict[str, Any] = {"length_grouping": False, **config_overrides}
    config = SFTConfig(
        type_sampling_alpha=alpha,
        batch_size=4,
        seed=13,
        output_dir=str(tmp_path / "runs"),
        **overrides,
    )
    model = JevDecisionModel(
        backbone=DummyBackbone(vocab_size=50, hidden_size=16),  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    return SFTTrainer(
        config=config,
        model=model,
        tokenizer=cast(PreTrainedTokenizerFast, DummyTokenizer()),
        op_token_id=99,
    )


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_sft_trainer_prepare_data_uses_type_temperature_sampler_for_train(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alpha: float
) -> None:
    """訓練 `DataLoader` が温度サンプラーを使い、設定の α とシードが届くことを確かめる。"""
    trainer = _build_trainer_with_fake_builder(tmp_path, monkeypatch, alpha=alpha)
    train_loader, _, _ = trainer.prepare_data()

    sampler = train_loader.sampler
    assert isinstance(sampler, TypeTemperatureSampler)
    assert sampler.alpha == alpha
    assert sampler.seed == 13
    assert trainer.train_sampler is sampler
    # 1 エポックの件数は、合成負例を含む全件数 (40 + 9 + 16 + 1) のまま。
    assert len(sampler) == 66
    assert len(train_loader) == 17


def test_sft_trainer_prepare_data_counts_synthetic_negatives_as_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """合成負例が Choice の件数に数えられ、割当が手計算と一致することを確かめる。"""
    trainer = _build_trainer_with_fake_builder(tmp_path, monkeypatch, alpha=0.5)
    train_loader, _, train_dataset = trainer.prepare_data()
    sampler = cast(TypeTemperatureSampler, train_loader.sampler)

    # 件数は Choice 41 (負例を含む)、Noul 16、Score 9。重みは √ で 6.403 : 4 : 3。
    # 総数 66 に対する理想値は 30.5、19.1、14.4 で、床の 30、19、14 に端数 3 件が付く。
    # 小数部は Choice 0.5、Noul 0.1、Score 0.4 のため、Choice、Score、Noul の順に付く。
    drawn = Counter(train_dataset.samples[i].question_type.value for i in sampler)
    assert dict(drawn) == {"choice": 31, "noul": 20, "score": 15}


def test_sft_trainer_prepare_data_keeps_validation_sequential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """検証 `DataLoader` が、全件を同じ順で読む逐次サンプラーのままであることを確かめる。"""
    trainer = _build_trainer_with_fake_builder(tmp_path, monkeypatch, alpha=0.5)
    _, val_loader, _ = trainer.prepare_data()
    assert isinstance(val_loader.sampler, SequentialSampler)


def test_sft_trainer_train_epoch_updates_sampler_epoch(tmp_path: Path) -> None:
    """`train_epoch` がサンプラーのエポックを更新することを確かめる。

    エポック番号は 1 始まりで、Accelerate が反復回数 (0 始まり) で上書きする値にそろえるため、
    1 を引いて渡す。
    """
    config = SFTConfig(batch_size=2, output_dir=str(tmp_path / "runs"))
    model = JevDecisionModel(
        backbone=DummyBackbone(vocab_size=50, hidden_size=16),  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    tokenizer = cast(PreTrainedTokenizerFast, DummyTokenizer())
    trainer = SFTTrainer(
        config=config, model=model, tokenizer=tokenizer, op_token_id=99
    )
    sampler = TypeTemperatureSampler(["choice", "noul"], alpha=0.5, seed=0)
    trainer.train_sampler = sampler

    dataset = SFTDataset(samples=[], tokenizer=tokenizer, op_token_id=99)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    trainer.train_epoch(
        epoch=3,
        model=model,
        train_loader=cast(DataLoader[dict[str, Any]], []),
        train_dataset=dataset,
        optimizer=optimizer,
        lr_scheduler=None,
    )
    assert sampler.epoch == 2


def test_accelerate_prepare_drives_type_sampler_epoch_from_iteration_count() -> None:
    """`accelerator.prepare` 後の `DataLoader` が、反復ごとにサンプラーのエポックを 0 から進めることを確かめる。

    `train_epoch` が 1 始まりのエポック番号から 1 を引いて渡す根拠である。
    """
    types = ["choice"] * 12 + ["noul"] * 4 + ["score"] * 3
    sampler = TypeTemperatureSampler(types, alpha=0.5, seed=21)
    dataset = cast(Dataset[int], list(range(len(types))))
    loader: DataLoader[int] = DataLoader(dataset, sampler=sampler, batch_size=4)
    prepared = Accelerator().prepare(loader)

    def flatten(source: Any) -> list[int]:
        return [int(i) for batch in source for i in batch]

    def order_at(epoch: int) -> list[int]:
        fresh = TypeTemperatureSampler(types, alpha=0.5, seed=21)
        fresh.set_epoch(epoch)
        return list(fresh)

    first = flatten(prepared)
    second = flatten(prepared)
    assert first == order_at(0)
    assert second == order_at(1)
    assert first != second


def test_sft_config_type_diagnostics_fields_default_and_roundtrip(
    tmp_path: Path,
) -> None:
    """型ごとの勾配ノルムの間隔と、確信を持った誤りの閾値の既定、保存、旧い設定の読み込みを確かめる。"""
    default = SFTConfig()
    assert default.type_grad_norm_interval == 100
    assert default.confident_wrong_threshold == 0.05

    config = SFTConfig(type_grad_norm_interval=7, confident_wrong_threshold=0.2)
    yaml_path = config.save_yaml(tmp_path / "config.yaml")
    restored_yaml = SFTConfig.from_yaml(yaml_path)
    assert restored_yaml.type_grad_norm_interval == 7
    assert restored_yaml.confident_wrong_threshold == 0.2
    json_path = config.save_json(tmp_path / "config.json")
    restored_json = SFTConfig.from_json(json_path)
    assert restored_json.type_grad_norm_interval == 7
    assert restored_json.confident_wrong_threshold == 0.2

    # キーが無い旧い設定は、既定値で読み込まれる。
    legacy = SFTConfig.from_dict({"batch_size": 8})
    assert legacy.type_grad_norm_interval == 100
    assert legacy.confident_wrong_threshold == 0.05


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"type_grad_norm_interval": -1}, "type_grad_norm_interval"),
        ({"confident_wrong_threshold": 0.0}, "confident_wrong_threshold"),
        ({"confident_wrong_threshold": -0.1}, "confident_wrong_threshold"),
        ({"confident_wrong_threshold": 1.5}, "confident_wrong_threshold"),
        ({"confident_wrong_threshold": float("nan")}, "confident_wrong_threshold"),
    ],
    ids=[
        "negative-interval",
        "zero-threshold",
        "negative-threshold",
        "threshold-above-one",
        "nan-threshold",
    ],
)
def test_sft_trainer_rejects_invalid_type_diagnostics_settings(
    tmp_path: Path, overrides: dict[str, Any], message: str
) -> None:
    """不正な診断の設定は、データを読む前の構築の時点で `ValueError` になることを確かめる。"""
    config = SFTConfig(output_dir=str(tmp_path / "runs"), **overrides)
    model = JevDecisionModel(
        backbone=DummyBackbone(vocab_size=50, hidden_size=16),  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    with pytest.raises(ValueError, match=message):
        SFTTrainer(
            config=config,
            model=model,
            tokenizer=cast(PreTrainedTokenizerFast, DummyTokenizer()),
            op_token_id=99,
        )


class _LayeredDummyBackbone(DummyBackbone):
    """`layers` を持つ、単体テスト用の軽量バックボーン (最終層まで勾配が流れる)。"""

    def __init__(self, vocab_size: int = 100, hidden_size: int = 16) -> None:
        super().__init__(vocab_size=vocab_size, hidden_size=hidden_size)
        self.layers = nn.ModuleList(
            [nn.Linear(hidden_size, hidden_size), nn.Linear(hidden_size, hidden_size)]
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
        class Output:
            def __init__(self, hidden_state: torch.Tensor) -> None:
                self.last_hidden_state = hidden_state

        hidden = self.embedding(input_ids)
        for layer in self.layers:
            hidden = torch.tanh(layer(hidden))
        return Output(hidden)


def _mixed_type_train_batch(question_types: list[str], seed: int = 0) -> dict[str, Any]:
    """型の混ざった、最大 3 候補の学習バッチを作る。Noul は 2 候補、他は 3 候補にする。"""
    generator = torch.Generator().manual_seed(seed)
    batch_size = len(question_types)
    op_mask = torch.ones((batch_size, 3), dtype=torch.bool)
    for row, question_type in enumerate(question_types):
        if question_type == "noul":
            op_mask[row, 2] = False
    return {
        "input_ids": torch.randint(1, 40, (batch_size, 8), generator=generator),
        "attention_mask": torch.ones((batch_size, 8), dtype=torch.long),
        "op_indices": torch.tensor([[1, 3, 5]] * batch_size, dtype=torch.long),
        "op_mask": op_mask,
        # 正解の位置を行ごとに変える (確率の取り出しが位置に依存することを確かめるため)。
        "labels": torch.tensor(
            [row % (2 if qt == "noul" else 3) for row, qt in enumerate(question_types)],
            dtype=torch.long,
        ),
        "question_types": list(question_types),
        "is_negatives": torch.zeros(batch_size, dtype=torch.bool),
    }


def _build_diagnostics_trainer(
    tmp_path: Path, **config_overrides: Any
) -> tuple[SFTTrainer, JevDecisionModel, SFTDataset]:
    """診断の検証用に、`layers` を持つ小さなモデルと Trainer を作る。"""
    config = SFTConfig(
        batch_size=2,
        gradient_accumulation_steps=1,
        output_dir=str(tmp_path / "runs"),
        **config_overrides,
    )
    model = JevDecisionModel(
        backbone=_LayeredDummyBackbone(vocab_size=50, hidden_size=16),  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    tokenizer = cast(PreTrainedTokenizerFast, DummyTokenizer())
    trainer = SFTTrainer(
        config=config, model=model, tokenizer=tokenizer, op_token_id=99
    )
    dataset = SFTDataset(samples=[], tokenizer=tokenizer, op_token_id=99)
    return trainer, model, dataset


def _run_train_epoch(
    trainer: SFTTrainer,
    model: JevDecisionModel,
    dataset: SFTDataset,
    batches: list[dict[str, Any]],
    learning_rate: float = 0.0,
) -> dict[str, Any]:
    """与えたバッチで 1 エポックを回し、訓練の指標を返す。"""
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    return trainer.train_epoch(
        epoch=1,
        model=model,
        train_loader=cast(DataLoader[dict[str, Any]], batches),
        train_dataset=dataset,
        optimizer=optimizer,
        lr_scheduler=scheduler,
    )


def test_sft_trainer_train_epoch_reports_count_weighted_type_losses(
    tmp_path: Path,
) -> None:
    """エポックの指標に、型ごとの損失が、サンプル数で重みを付けた平均で入ることを確かめる。

    学習率 0 のため、重みはエポックの間変わらない。期待値は、同じ重みで型別の損失を直接求めた値である。
    """
    trainer, model, dataset = _build_diagnostics_trainer(
        tmp_path, type_grad_norm_interval=0
    )
    batches = [
        _mixed_type_train_batch(["choice", "choice", "score"], seed=1),
        _mixed_type_train_batch(["choice", "noul"], seed=2),
    ]
    assert isinstance(trainer.loss_fn, JevMultiTaskLoss)

    expected_sums: dict[str, float] = {}
    expected_counts: dict[str, int] = {}
    with torch.no_grad():
        for batch in batches:
            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                op_indices=batch["op_indices"],
                op_mask=batch["op_mask"],
                question_type=batch["question_types"],
            )
            _, type_losses = trainer.loss_fn(
                logits=logits,
                labels=batch["labels"],
                op_mask=batch["op_mask"],
                question_types=batch["question_types"],
                return_type_losses=True,
            )  # type: ignore[misc]
            for key, mean in type_losses.means.items():
                count = type_losses.counts[key]
                expected_sums[key] = expected_sums.get(key, 0.0) + mean.item() * count
                expected_counts[key] = expected_counts.get(key, 0) + count

    metrics = _run_train_epoch(trainer, model, dataset, batches)

    assert expected_counts == {"choice": 3, "score": 1, "noul": 1}
    for key in ("choice", "score", "noul"):
        assert metrics[f"loss_{key}"] == pytest.approx(
            expected_sums[key] / expected_counts[key], abs=1e-5
        )


def test_sft_trainer_train_epoch_omits_loss_of_absent_types(tmp_path: Path) -> None:
    """エポックに現れなかった型の損失は、0 と偽らず指標から省くことを確かめる。"""
    trainer, model, dataset = _build_diagnostics_trainer(
        tmp_path, type_grad_norm_interval=0
    )

    metrics = _run_train_epoch(
        trainer, model, dataset, [_mixed_type_train_batch(["choice", "choice"])]
    )

    assert "loss_choice" in metrics
    assert "loss_score" not in metrics
    assert "loss_noul" not in metrics


def test_sft_trainer_train_epoch_measures_grad_norms_at_the_configured_interval(
    tmp_path: Path,
) -> None:
    """型ごとの勾配ノルムを、設定した間隔のバッチごとに測り、記録することを確かめる。

    間隔 2、バッチ 5 個なら、2 個目と 4 個目で測る (位置は 1 始まりのバッチ番号)。
    """
    trainer, model, dataset = _build_diagnostics_trainer(
        tmp_path, type_grad_norm_interval=2
    )
    batches = [
        _mixed_type_train_batch(["choice", "score", "noul"], seed=seed)
        for seed in range(5)
    ]

    metrics = _run_train_epoch(trainer, model, dataset, batches)

    records = metrics["type_grad_norms"]
    assert [record["step"] for record in records] == [2, 4]
    for record in records:
        assert record["epoch"] == 1
        for key in ("choice", "score", "noul"):
            assert record[key] > 0.0, key


def test_sft_trainer_train_epoch_skips_grad_norms_when_interval_is_zero(
    tmp_path: Path,
) -> None:
    """間隔が 0 なら勾配ノルムを測らず、記録が空になることを確かめる。"""
    trainer, model, dataset = _build_diagnostics_trainer(
        tmp_path, type_grad_norm_interval=0
    )
    batches = [_mixed_type_train_batch(["choice", "score"], seed=s) for s in range(3)]

    metrics = _run_train_epoch(trainer, model, dataset, batches)

    assert metrics["type_grad_norms"] == []


@pytest.mark.parametrize("question_type", ["choice", "score", "noul"])
def test_sft_trainer_train_epoch_grad_norm_matches_independent_computation(
    tmp_path: Path, question_type: str
) -> None:
    """記録した型ごとの勾配ノルムが、独立に求めた値と一致することを確かめる。

    単一の型のバッチでは、総損失はその型の平均損失と同じである。更新の前の重みの複製で
    総損失を逆伝播し、決定ヘッドとバックボーン最終層の勾配のノルムを求めて比べる。
    """
    trainer, model, dataset = _build_diagnostics_trainer(
        tmp_path, type_grad_norm_interval=1
    )
    batch = _mixed_type_train_batch([question_type] * 3, seed=3)
    reference_backbone = _LayeredDummyBackbone(vocab_size=50, hidden_size=16)
    reference = JevDecisionModel(
        backbone=reference_backbone,  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    reference.load_state_dict(model.state_dict())
    logits = reference(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        op_indices=batch["op_indices"],
        op_mask=batch["op_mask"],
        question_type=batch["question_types"],
    )
    assert isinstance(trainer.loss_fn, JevMultiTaskLoss)
    total = trainer.loss_fn(
        logits=logits,
        labels=batch["labels"],
        op_mask=batch["op_mask"],
        question_types=batch["question_types"],
    )
    assert isinstance(total, torch.Tensor)
    total.backward()
    shared = list(reference.decision_head.parameters()) + list(
        reference_backbone.layers[-1].parameters()
    )
    grads = [p.grad for p in shared if p.grad is not None]
    assert len(grads) == len(shared)
    expected = torch.sqrt(torch.stack([g.pow(2).sum() for g in grads]).sum()).item()
    assert expected > 0.0

    metrics = _run_train_epoch(trainer, model, dataset, [batch])

    assert metrics["type_grad_norms"][0][question_type] == pytest.approx(
        expected, rel=1e-4
    )


def _modernbert_diagnostics_trainer(
    tmp_path: Path, gradient_checkpointing: bool
) -> tuple[SFTTrainer, JevDecisionModel, SFTDataset]:
    """層を減らした ModernBERT を使う、診断の検証用の Trainer を作る。重みは固定のシードで決める。"""
    config = SFTConfig(
        batch_size=3,
        gradient_accumulation_steps=1,
        gradient_checkpointing=gradient_checkpointing,
        type_grad_norm_interval=1,
        output_dir=str(tmp_path / "runs"),
    )
    torch.manual_seed(0)
    backbone = ModernBertModel(
        ModernBertConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            max_position_embeddings=64,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            cls_token_id=1,
            sep_token_id=2,
        )
    )
    model = JevDecisionModel(backbone=backbone, mlp_hidden_size=16)
    # 型付きヘッドの FiLM は 0 で初期化されるため、型ごとの経路の差が出るよう乱数にする。
    nn.init.normal_(model.decision_head.type_film.weight, std=0.1)
    tokenizer = cast(PreTrainedTokenizerFast, DummyTokenizer())
    trainer = SFTTrainer(
        config=config, model=model, tokenizer=tokenizer, op_token_id=63
    )
    dataset = SFTDataset(samples=[], tokenizer=tokenizer, op_token_id=63)
    return trainer, model, dataset


def test_sft_trainer_train_epoch_grad_norms_with_modernbert_backbone_ignore_checkpointing(
    tmp_path: Path,
) -> None:
    """実際の ModernBERT (層を減らしたもの) で型ごとの勾配ノルムを測れ、勾配チェックポインティングの有無で値が変わらないことを確かめる。

    リエントラント版のチェックポイントでは、最終層のパラメータへの勾配が `autograd.grad` で
    得られず、黙って 0 として数えられる。ヘッドの寄与だけでノルムは正になるため、
    正であることではなく、チェックポインティング無しの値との一致で確かめる。
    """
    batch = _mixed_type_train_batch(["choice", "score", "noul"], seed=5)
    records: dict[bool, dict[str, Any]] = {}
    for gradient_checkpointing in (False, True):
        trainer, model, dataset = _modernbert_diagnostics_trainer(
            tmp_path / f"gc{gradient_checkpointing}", gradient_checkpointing
        )
        metrics = _run_train_epoch(trainer, model, dataset, [batch])
        (records[gradient_checkpointing],) = metrics["type_grad_norms"]

    for key in ("choice", "score", "noul"):
        assert records[False][key] > 0.0, key
        assert records[True][key] == pytest.approx(records[False][key], rel=1e-4), key


def test_sft_trainer_train_epoch_grad_norm_measurement_does_not_change_training(
    tmp_path: Path,
) -> None:
    """勾配ノルムの測定が、学習の結果 (更新後の重み) を変えないことを確かめる。"""
    batches = [
        _mixed_type_train_batch(["choice", "score", "noul"], seed=s) for s in range(3)
    ]
    final_weights: list[dict[str, torch.Tensor]] = []
    for interval in (0, 1):
        trainer, model, dataset = _build_diagnostics_trainer(
            tmp_path / f"interval{interval}", type_grad_norm_interval=interval
        )
        torch.manual_seed(0)
        for parameter in model.parameters():
            nn.init.normal_(parameter, std=0.1)
        _run_train_epoch(trainer, model, dataset, batches, learning_rate=0.05)
        final_weights.append({k: v.clone() for k, v in model.state_dict().items()})

    for key, value in final_weights[0].items():
        assert torch.equal(value, final_weights[1][key]), key


def test_sft_trainer_train_epoch_records_confident_wrong_scores_next_to_grad_norms(
    tmp_path: Path,
) -> None:
    """確信を持って誤った Score の件数を、エポックの指標と、勾配ノルムの測定結果に並べて記録することを確かめる。

    閾値 1.0 は、確率が 1 未満の Score を全て数え、閾値の下限に近い値は 1 件も数えない。
    """
    batches = [
        _mixed_type_train_batch(["score", "choice", "score"], seed=s) for s in range(2)
    ]

    all_wrong, model, dataset = _build_diagnostics_trainer(
        tmp_path / "all", type_grad_norm_interval=1, confident_wrong_threshold=1.0
    )
    metrics = _run_train_epoch(all_wrong, model, dataset, batches)
    assert metrics["score_samples"] == 4
    assert metrics["score_confident_wrong"] == 4
    assert metrics["score_confident_wrong_rate"] == pytest.approx(1.0)
    assert [r["score_confident_wrong"] for r in metrics["type_grad_norms"]] == [2, 2]
    assert [r["score_samples"] for r in metrics["type_grad_norms"]] == [2, 2]

    none_wrong, model, dataset = _build_diagnostics_trainer(
        tmp_path / "none", type_grad_norm_interval=1, confident_wrong_threshold=1e-9
    )
    metrics = _run_train_epoch(none_wrong, model, dataset, batches)
    assert metrics["score_samples"] == 4
    assert metrics["score_confident_wrong"] == 0
    assert [r["score_confident_wrong"] for r in metrics["type_grad_norms"]] == [0, 0]


def test_sft_trainer_train_epoch_resets_type_diagnostics_each_epoch(
    tmp_path: Path,
) -> None:
    """型ごとの診断が、エポックをまたいで累積せず、エポックごとに始まることを確かめる。"""
    trainer, model, dataset = _build_diagnostics_trainer(
        tmp_path, type_grad_norm_interval=1, confident_wrong_threshold=1.0
    )
    batches = [_mixed_type_train_batch(["score", "choice"], seed=0)]

    first = _run_train_epoch(trainer, model, dataset, batches)
    second = _run_train_epoch(trainer, model, dataset, batches)

    assert first["score_samples"] == second["score_samples"] == 1
    assert len(first["type_grad_norms"]) == len(second["type_grad_norms"]) == 1


def test_sft_trainer_evaluate_reports_type_losses(tmp_path: Path) -> None:
    """検証の指標にも、型ごとの損失が入ることを確かめる (`metrics.json` に残る値)。"""
    trainer, model, _ = _build_diagnostics_trainer(tmp_path, type_grad_norm_interval=0)
    batch = _mixed_type_train_batch(["choice", "score", "noul"], seed=4)

    metrics = trainer.evaluate(model, cast(DataLoader[dict[str, Any]], [batch]))

    for key in ("choice", "score", "noul"):
        assert metrics[f"loss_{key}"] > 0.0, key
    assert "type_grad_norms" not in metrics


def test_sft_trainer_evaluate_reports_confident_wrong_scores(tmp_path: Path) -> None:
    """検証の指標に、確信を持って誤った Score の件数と割合が、訓練と同じ名前で入ることを確かめる。

    閾値 1.0 は確率が 1 未満の Score を全て数え、1e-9 は 1 件も数えない。
    Score が 4 件のバッチを、Choice と Noul に挟んで与え、Score の件数だけが数えられることも確かめる。
    """
    batch = _mixed_type_train_batch(["choice", "score", "noul", "score"] * 2, seed=5)

    all_wrong, model, _ = _build_diagnostics_trainer(
        tmp_path / "all", type_grad_norm_interval=0, confident_wrong_threshold=1.0
    )
    metrics = all_wrong.evaluate(model, cast(DataLoader[dict[str, Any]], [batch]))
    assert metrics["score_samples"] == 4
    assert metrics["score_confident_wrong"] == 4
    assert metrics["score_confident_wrong_rate"] == pytest.approx(1.0)

    none_wrong, model, _ = _build_diagnostics_trainer(
        tmp_path / "none", type_grad_norm_interval=0, confident_wrong_threshold=1e-9
    )
    metrics = none_wrong.evaluate(model, cast(DataLoader[dict[str, Any]], [batch]))
    assert metrics["score_samples"] == 4
    assert metrics["score_confident_wrong"] == 0
    assert metrics["score_confident_wrong_rate"] == pytest.approx(0.0)


def test_sft_trainer_evaluate_counts_confident_wrong_scores_between_extreme_thresholds(
    tmp_path: Path,
) -> None:
    """閾値が Score ごとの正解の段階の確率の中間にあるとき、閾値未満の Score だけを数えることを確かめる。

    モデルの出力から、Score 4 件の正解の段階の確率を求め、小さい方から 2 番目と 3 番目の中間を閾値にする。
    数えるのは、閾値未満の下位 2 件だけである。
    """
    batch = _mixed_type_train_batch(["choice", "score", "noul", "score"] * 2, seed=5)
    trainer, model, _ = _build_diagnostics_trainer(
        tmp_path, type_grad_norm_interval=0, confident_wrong_threshold=0.5
    )
    model.eval()
    with torch.no_grad():
        logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            op_indices=batch["op_indices"],
            op_mask=batch["op_mask"],
            question_type=batch["question_types"],
        )
    probabilities = torch.softmax(logits, dim=-1)
    score_rows = [
        i for i, kind in enumerate(batch["question_types"]) if kind == "score"
    ]
    true_probabilities = sorted(
        float(probabilities[i, batch["labels"][i]]) for i in score_rows
    )
    assert len(true_probabilities) == 4
    assert true_probabilities[2] - true_probabilities[1] > 1e-4
    trainer.config.confident_wrong_threshold = (
        true_probabilities[1] + true_probabilities[2]
    ) / 2

    metrics = trainer.evaluate(model, cast(DataLoader[dict[str, Any]], [batch]))

    assert metrics["score_samples"] == 4
    assert metrics["score_confident_wrong"] == 2
    assert metrics["score_confident_wrong_rate"] == pytest.approx(0.5)


def test_sft_trainer_evaluate_reports_confident_wrong_scores_with_plain_loss(
    tmp_path: Path,
) -> None:
    """損失が `JevMultiTaskLoss` でなくても、確信を持って誤った Score の件数を出すことを確かめる。

    件数はロジットだけから数えるため、型ごとの損失 (`loss_<型>`) が無くても出る。
    """

    class _PlainLoss(nn.Module):
        """ロジットの総和に比例する、型を見ないスカラー損失。"""

        def forward(
            self, logits: torch.Tensor, labels: torch.Tensor, op_mask: torch.Tensor
        ) -> torch.Tensor:
            return logits.sum() * 0.0 + 1.0

    trainer, model, _ = _build_diagnostics_trainer(
        tmp_path, type_grad_norm_interval=0, confident_wrong_threshold=1.0
    )
    trainer.loss_fn = _PlainLoss()
    batch = _mixed_type_train_batch(["choice", "score", "noul", "score"], seed=5)

    metrics = trainer.evaluate(model, cast(DataLoader[dict[str, Any]], [batch]))

    assert "loss_score" not in metrics
    assert metrics["score_samples"] == 2
    assert metrics["score_confident_wrong"] == 2


def test_sft_trainer_evaluate_accumulates_confident_wrong_over_batches_and_resets(
    tmp_path: Path,
) -> None:
    """確信を持って誤った件数が、検証のバッチをまたいで累積し、検証ごとに 0 から数え直すことを確かめる。"""
    trainer, model, _ = _build_diagnostics_trainer(
        tmp_path, type_grad_norm_interval=0, confident_wrong_threshold=1.0
    )
    batches = [
        _mixed_type_train_batch(["score", "choice", "score"], seed=1),
        _mixed_type_train_batch(["noul", "score"], seed=2),
    ]
    loader = cast(DataLoader[dict[str, Any]], batches)

    first = trainer.evaluate(model, loader)
    second = trainer.evaluate(model, loader)

    assert first["score_samples"] == second["score_samples"] == 3
    assert first["score_confident_wrong"] == second["score_confident_wrong"] == 3


def test_sft_trainer_evaluate_reports_zero_confident_wrong_without_score_samples(
    tmp_path: Path,
) -> None:
    """Score が無い検証では、件数を 0 で出し、割合と Score の診断値を出さないことを確かめる。"""
    trainer, model, _ = _build_diagnostics_trainer(tmp_path, type_grad_norm_interval=0)
    batch = _mixed_type_train_batch(["choice", "noul", "choice"], seed=3)

    metrics = trainer.evaluate(model, cast(DataLoader[dict[str, Any]], [batch]))

    assert metrics["score_samples"] == 0
    assert metrics["score_confident_wrong"] == 0
    assert "score_confident_wrong_rate" not in metrics
    assert "score_predictive_std" not in metrics
    assert "score_argmax_expectation_gap" not in metrics


def test_sft_trainer_evaluate_reports_score_bimodality_diagnostics(
    tmp_path: Path,
) -> None:
    """検証の指標に、Score の予測標準偏差と、最大確率の段階と期待値の乖離が入ることを確かめる。

    3 段階の Score なので、標準偏差は 1 以下、乖離は 2 以下の範囲に収まる。
    """
    trainer, model, _ = _build_diagnostics_trainer(tmp_path, type_grad_norm_interval=0)
    batch = _mixed_type_train_batch(["choice", "score", "noul"] * 4, seed=7)

    metrics = trainer.evaluate(model, cast(DataLoader[dict[str, Any]], [batch]))

    assert 0.0 <= metrics["score_predictive_std"] <= 1.0
    assert 0.0 <= metrics["score_argmax_expectation_gap"] <= 2.0


# ---------------------------------------------------------------------------
# 検証の分布指標と、最良チェックポイントの判定の向き
# ---------------------------------------------------------------------------


def test_sft_trainer_evaluate_reports_calibration_and_ordinal_metrics(
    tmp_path: Path,
) -> None:
    """検証の指標に、各型の ECE、Score の正規化 MAE と正規化 RPS、Noul の AUC が入ることを確かめる。

    正規化 MAE は、`MetricsTracker` の `score_mae` (段階の差) を K - 1 = 2 で割った値と一致する。
    """
    trainer, model, _ = _build_diagnostics_trainer(tmp_path, type_grad_norm_interval=0)
    batch = _mixed_type_train_batch(["choice", "score", "noul"] * 4, seed=7)

    metrics = trainer.evaluate(model, cast(DataLoader[dict[str, Any]], [batch]))

    for key in (
        "choice_ece",
        "score_mae_normalized",
        "score_normalized_rps",
        "score_ece",
        "noul_ece",
        "noul_auc",
    ):
        assert key in metrics, key
        assert 0.0 <= metrics[key] <= 1.0, key
    assert metrics["score_mae_normalized"] == pytest.approx(
        metrics["score_mae"] / 2, abs=1e-4
    )


def test_sft_trainer_train_epoch_does_not_collect_validation_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """訓練のステップでは、検証の分布指標の集計を行わないことを確かめる。"""
    from training.validation_metrics import ValidationSampleCollector

    def fail(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("訓練のステップで検証の分布指標を集めた。")

    monkeypatch.setattr(ValidationSampleCollector, "add", fail)
    trainer, model, dataset = _build_diagnostics_trainer(
        tmp_path, type_grad_norm_interval=0
    )
    batch = _mixed_type_train_batch(["choice", "score", "noul"], seed=8)

    metrics = _run_train_epoch(trainer, model, dataset, [batch])

    assert "choice_ece" not in metrics
    assert "score_qwk" not in metrics


def test_sft_trainer_rejects_eval_metric_without_known_direction(
    tmp_path: Path,
) -> None:
    """向きの分からない `eval_metric` が、データを読む前の構築の時点で ValueError になることを確かめる。"""
    config = SFTConfig(output_dir=str(tmp_path / "runs"), eval_metric="unknown_metric")
    model = JevDecisionModel(
        backbone=DummyBackbone(vocab_size=50, hidden_size=16),  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )

    with pytest.raises(ValueError, match="unknown_metric"):
        SFTTrainer(
            config=config,
            model=model,
            tokenizer=cast(PreTrainedTokenizerFast, DummyTokenizer()),
            op_token_id=99,
        )


def _build_scripted_trainer(
    tmp_path: Path, scripted: list[dict[str, float]], **config_overrides: Any
) -> SFTTrainer:
    """`evaluate` が、あらかじめ決めた検証の指標を順に返す Trainer を作る。

    1 回目はゼロショットの検証で、2 回目以降がエポックごとの検証になる。
    """
    config = SFTConfig(
        batch_size=2,
        gradient_accumulation_steps=1,
        output_dir=str(tmp_path / "runs"),
        type_grad_norm_interval=0,
        **config_overrides,
    )
    model = JevDecisionModel(
        backbone=_LayeredDummyBackbone(vocab_size=50, hidden_size=16),  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    tokenizer = cast(PreTrainedTokenizerFast, DummyTokenizer())
    dataset = SFTDataset(samples=[], tokenizer=tokenizer, op_token_id=99)
    batch = _mixed_type_train_batch(["choice", "score", "noul"], seed=9)
    loader = cast(DataLoader[dict[str, Any]], [batch])
    queue = list(scripted)

    class ScriptedTrainer(SFTTrainer):
        """検証の指標を台本どおりに返す Trainer。"""

        def prepare_data(
            self,
        ) -> tuple[DataLoader[dict[str, Any]], DataLoader[dict[str, Any]], SFTDataset]:
            return loader, loader, dataset

        def evaluate(
            self, model: nn.Module, val_loader: DataLoader[dict[str, Any]]
        ) -> dict[str, Any]:
            return dict(queue.pop(0))

    return ScriptedTrainer(
        config=config, model=model, tokenizer=tokenizer, op_token_id=99
    )


def _scripted_metrics(accuracy: float, **extra: float) -> dict[str, float]:
    """台本の検証の指標を作る。`loss` と `accuracy` は、ログの出力に必要である。"""
    return {"loss": 1.0, "accuracy": accuracy, **extra}


def test_sft_trainer_train_keeps_lowest_value_of_minimized_metric_as_best(
    tmp_path: Path,
) -> None:
    """小さいほど良い指標を `eval_metric` に指定すると、その値が最小のエポックが最良になることを確かめる。

    `score_mae` は 0.5、0.2、0.3 と動く。正解率は上がり続けるため、
    向きを見ない実装は、最後のエポックを最良にする。
    """
    scripted = [
        _scripted_metrics(0.1, score_mae=0.9),
        _scripted_metrics(0.2, score_mae=0.5),
        _scripted_metrics(0.3, score_mae=0.2),
        _scripted_metrics(0.4, score_mae=0.3),
    ]
    trainer = _build_scripted_trainer(
        tmp_path, scripted, num_epochs=3, eval_metric="score_mae"
    )

    summary = trainer.train()

    assert summary["best_epoch"] == 2
    assert summary["best_metric"] == pytest.approx(0.2)


def test_sft_trainer_train_keeps_highest_value_of_maximized_metric_as_best(
    tmp_path: Path,
) -> None:
    """大きいほど良い指標では、値が最大のエポックが最良のままになることを確かめる。"""
    scripted = [
        _scripted_metrics(0.1, score_qwk=0.0),
        _scripted_metrics(0.2, score_qwk=0.4),
        _scripted_metrics(0.3, score_qwk=-0.5),
        _scripted_metrics(0.4, score_qwk=0.1),
    ]
    trainer = _build_scripted_trainer(
        tmp_path, scripted, num_epochs=3, eval_metric="score_qwk"
    )

    summary = trainer.train()

    assert summary["best_epoch"] == 1
    assert summary["best_metric"] == pytest.approx(0.4)


def test_sft_trainer_train_counts_patience_by_direction_of_minimized_metric(
    tmp_path: Path,
) -> None:
    """小さいほど良い指標では、値が上がったエポックだけが早期終了の待ちを進めることを確かめる。

    `score_ece` は 0.5、0.4、0.6、0.7 と動く。許容 1 エポックなら、3 エポック目で打ち切る。
    向きを見ない実装は、下がり続ける 1 から 2 エポック目で待ちが進み、2 エポック目で打ち切る。
    """
    scripted = [
        _scripted_metrics(0.1, score_ece=0.9),
        _scripted_metrics(0.2, score_ece=0.5),
        _scripted_metrics(0.2, score_ece=0.4),
        _scripted_metrics(0.2, score_ece=0.6),
        _scripted_metrics(0.2, score_ece=0.7),
    ]
    trainer = _build_scripted_trainer(
        tmp_path,
        scripted,
        num_epochs=4,
        eval_metric="score_ece",
        early_stopping_patience=1,
    )

    summary = trainer.train()

    assert summary["best_epoch"] == 2
    assert len(summary["metrics_history"]) == 4


def test_sft_trainer_train_rejects_eval_metric_missing_from_validation_metrics(
    tmp_path: Path,
) -> None:
    """検証の結果に無い指標が、accuracy に置き換えられず ValueError になることを確かめる。"""
    scripted = [_scripted_metrics(0.1), _scripted_metrics(0.2)]
    trainer = _build_scripted_trainer(
        tmp_path, scripted, num_epochs=1, eval_metric="score_qwk"
    )

    with pytest.raises(ValueError, match="score_qwk"):
        trainer.train()


def test_sft_trainer_train_treats_metric_missing_after_zero_shot_as_no_improvement(
    tmp_path: Path,
) -> None:
    """ゼロショットでは出ていた指標が途中のエポックで欠けても、学習を止めず改善とみなさないことを確かめる。

    `score_qwk` は、正解と予測が単一の段階に揃うと定義できず、検証の結果から欠ける。
    1 エポック目で欠けても、2 エポック目の値が最良になる。
    """
    scripted = [
        _scripted_metrics(0.1, score_qwk=0.0),
        _scripted_metrics(0.2),
        _scripted_metrics(0.3, score_qwk=0.3),
    ]
    trainer = _build_scripted_trainer(
        tmp_path, scripted, num_epochs=2, eval_metric="score_qwk"
    )

    summary = trainer.train()

    assert summary["best_epoch"] == 2
    assert summary["best_metric"] == pytest.approx(0.3)


def test_sft_trainer_evaluate_distribution_metrics_match_collector_on_model_outputs(
    tmp_path: Path,
) -> None:
    """`evaluate` が出す分布指標が、同じ出力をコレクターに渡した値と一致することを確かめる。

    ロジット、正解、マスク、質問種別の受け渡しの取り違えを検出する。
    """
    from training.validation_metrics import ValidationSampleCollector

    trainer, model, _ = _build_diagnostics_trainer(tmp_path, type_grad_norm_interval=0)
    batch = _mixed_type_train_batch(["choice", "score", "noul"] * 4, seed=11)

    metrics = trainer.evaluate(model, cast(DataLoader[dict[str, Any]], [batch]))

    model.eval()
    with torch.no_grad():
        logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            op_indices=batch["op_indices"],
            op_mask=batch["op_mask"],
            question_type=batch["question_types"],
        )
    collector = ValidationSampleCollector()
    collector.add(
        logits=logits,
        labels=batch["labels"],
        op_mask=batch["op_mask"],
        question_types=batch["question_types"],
    )
    expected = collector.compute()
    assert expected
    for name, value in expected.items():
        assert metrics[name] == pytest.approx(value, abs=1e-6), name


# --- 長さの近いサンプルのバッチ化 ---


def _patch_token_lengths(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, Any]]:
    """トークン長の算出を、決まった値を返す関数に差し替え、呼び出しの記録を返す。"""
    calls: list[dict[str, Any]] = []

    def fake_lengths(
        samples: Any, tokenizer: Any, op_token_id: int, max_length: int
    ) -> list[int]:
        calls.append(
            {
                "samples": samples,
                "tokenizer": tokenizer,
                "op_token_id": op_token_id,
                "max_length": max_length,
            }
        )
        return [(index * 7) % 23 + 5 for index in range(len(samples))]

    monkeypatch.setattr("training.trainer.compute_token_lengths", fake_lengths)
    return calls


def test_sft_config_length_grouping_fields_default_and_roundtrip(
    tmp_path: Path,
) -> None:
    """長さ順のバッチ化の設定の既定、保存、旧い設定の読み込みを確かめる。"""
    default = SFTConfig()
    assert default.length_grouping is True
    assert default.length_group_chunk_multiplier == 50

    config = SFTConfig(length_grouping=False, length_group_chunk_multiplier=7)
    restored_yaml = SFTConfig.from_yaml(config.save_yaml(tmp_path / "config.yaml"))
    assert restored_yaml.length_grouping is False
    assert restored_yaml.length_group_chunk_multiplier == 7
    restored_json = SFTConfig.from_json(config.save_json(tmp_path / "config.json"))
    assert restored_json.length_grouping is False
    assert restored_json.length_group_chunk_multiplier == 7

    # キーが無い旧い設定は、既定値で読み込まれる。
    legacy = SFTConfig.from_dict({"batch_size": 8})
    assert legacy.length_grouping is True
    assert legacy.length_group_chunk_multiplier == 50


@pytest.mark.parametrize("multiplier", [0, -1])
def test_sft_trainer_rejects_invalid_chunk_multiplier_when_grouping_enabled(
    tmp_path: Path, multiplier: int
) -> None:
    """長さ順のバッチ化が有効なとき、倍数が 1 未満だと構築時に `ValueError` になることを確かめる。"""
    config = SFTConfig(
        length_grouping=True,
        length_group_chunk_multiplier=multiplier,
        output_dir=str(tmp_path / "runs"),
    )
    model = JevDecisionModel(
        backbone=DummyBackbone(vocab_size=50, hidden_size=16),  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    with pytest.raises(ValueError, match="chunk_multiplier"):
        SFTTrainer(
            config=config,
            model=model,
            tokenizer=cast(PreTrainedTokenizerFast, DummyTokenizer()),
            op_token_id=99,
        )


def test_sft_trainer_ignores_chunk_multiplier_when_grouping_disabled(
    tmp_path: Path,
) -> None:
    """長さ順のバッチ化が無効なら、倍数を検査しないことを確かめる。"""
    config = SFTConfig(
        length_grouping=False,
        length_group_chunk_multiplier=0,
        output_dir=str(tmp_path / "runs"),
    )
    model = JevDecisionModel(
        backbone=DummyBackbone(vocab_size=50, hidden_size=16),  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    SFTTrainer(
        config=config,
        model=model,
        tokenizer=cast(PreTrainedTokenizerFast, DummyTokenizer()),
        op_token_id=99,
    )


def test_sft_trainer_prepare_data_batches_train_loader_by_length(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """訓練 `DataLoader` が、温度サンプラーを包んだ長さ順のバッチサンプラーを使うことを確かめる。"""
    calls = _patch_token_lengths(monkeypatch)
    trainer = _build_trainer_with_fake_builder(
        tmp_path,
        monkeypatch,
        alpha=0.5,
        length_grouping=True,
        length_group_chunk_multiplier=3,
        max_sequence_length=1024,
    )
    train_loader, val_loader, train_dataset = trainer.prepare_data()

    batch_sampler = train_loader.batch_sampler
    assert isinstance(batch_sampler, LengthGroupedBatchSampler)
    assert trainer.train_batch_sampler is batch_sampler
    assert isinstance(trainer.train_sampler, TypeTemperatureSampler)
    assert batch_sampler.sampler is trainer.train_sampler
    assert batch_sampler.batch_size == 4
    assert batch_sampler.chunk_multiplier == 3
    assert batch_sampler.seed == 13

    # トークン長は、訓練サンプルについて 1 回だけ求める (検証では求めない)。
    assert len(calls) == 1
    assert calls[0]["samples"] is train_dataset.samples
    assert calls[0]["op_token_id"] == 99
    assert calls[0]["max_length"] == 1024
    assert batch_sampler.lengths == [(i * 7) % 23 + 5 for i in range(66)]

    # バッチ数と各サンプルの出現回数は、温度サンプラーと変わらない。
    assert len(train_loader) == 17
    drawn = [index for batch in batch_sampler for index in batch]
    assert Counter(drawn) == Counter(trainer.train_sampler)

    # 検証の順は変えない。
    assert isinstance(val_loader.sampler, SequentialSampler)
    assert val_loader.batch_sampler is not batch_sampler


def test_sft_trainer_prepare_data_keeps_type_quotas_with_length_grouping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """長さ順のバッチ化を入れても、型ごとの抽出件数が手計算の割当と一致することを確かめる。"""
    _patch_token_lengths(monkeypatch)
    trainer = _build_trainer_with_fake_builder(
        tmp_path, monkeypatch, alpha=0.5, length_grouping=True
    )
    train_loader, _, train_dataset = trainer.prepare_data()
    batch_sampler = cast(LengthGroupedBatchSampler, train_loader.batch_sampler)

    # `test_sft_trainer_prepare_data_counts_synthetic_negatives_as_choice` と同じ割当。
    drawn = Counter(
        train_dataset.samples[index].question_type.value
        for batch in batch_sampler
        for index in batch
    )
    assert dict(drawn) == {"choice": 31, "noul": 20, "score": 15}


def test_sft_trainer_prepare_data_without_grouping_keeps_type_sampler_and_skips_lengths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """無効にすると、従来どおり温度サンプラーを直接使い、トークン長を求めないことを確かめる。"""

    def forbidden(*args: Any, **kwargs: Any) -> list[int]:
        raise AssertionError("無効のときにトークン長を求めました。")

    monkeypatch.setattr("training.trainer.compute_token_lengths", forbidden)
    trainer = _build_trainer_with_fake_builder(
        tmp_path, monkeypatch, alpha=0.5, length_grouping=False
    )
    train_loader, _, _ = trainer.prepare_data()

    assert trainer.train_batch_sampler is None
    assert trainer.padding_plan is None
    assert isinstance(train_loader.sampler, TypeTemperatureSampler)


def test_sft_trainer_prepare_data_records_padding_ratio_before_and_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """まとめる前後のパディングの割合が、計画の値として記録され、ログにも出ることを確かめる。"""
    _patch_token_lengths(monkeypatch)
    trainer = _build_trainer_with_fake_builder(
        tmp_path, monkeypatch, alpha=0.5, length_grouping=True
    )
    with caplog.at_level("INFO", logger="training.trainer"):
        train_loader, _, _ = trainer.prepare_data()
    batch_sampler = cast(LengthGroupedBatchSampler, train_loader.batch_sampler)

    plain, grouped = batch_sampler.plan_epoch()
    before = compute_padding_ratio(batch_sampler.lengths, plain)
    after = compute_padding_ratio(batch_sampler.lengths, grouped)
    assert trainer.padding_plan == {"before": before, "after": after}
    assert after < before
    assert f"{before:.1%}" in caplog.text
    assert f"{after:.1%}" in caplog.text


@pytest.mark.parametrize("accumulation_steps", [1, 2])
def test_accelerate_prepare_keeps_length_grouped_batches_unchanged(
    accumulation_steps: int,
) -> None:
    """`accelerator.prepare` と勾配蓄積を通しても、バッチの中身と順序が変わらないことを確かめる。

    反復のたびに、Accelerate が渡すエポック (0 始まり) で並びが決まる。
    """
    types = ["choice"] * 40 + ["noul"] * 14 + ["score"] * 7
    lengths = [(index * 13) % 37 + 3 for index in range(len(types))]

    def build() -> LengthGroupedBatchSampler:
        sampler = TypeTemperatureSampler(types, alpha=0.5, seed=21)
        return LengthGroupedBatchSampler(
            sampler, lengths, batch_size=4, chunk_multiplier=3, seed=9
        )

    def expected_at(epoch: int) -> list[list[int]]:
        fresh = build()
        fresh.set_epoch(epoch)
        return list(fresh)

    dataset = cast(Dataset[int], list(range(len(types))))
    loader: DataLoader[Any] = DataLoader(dataset, batch_sampler=build())
    accelerator = Accelerator(gradient_accumulation_steps=accumulation_steps)
    prepared = accelerator.prepare(loader)
    model = nn.Linear(1, 1)

    def collect() -> list[list[int]]:
        batches: list[list[int]] = []
        for batch in prepared:
            with accelerator.accumulate(model):
                batches.append([int(index) for index in batch])
        return batches

    first = collect()
    second = collect()
    assert first == expected_at(0)
    assert second == expected_at(1)
    assert first != second
    assert len(prepared) == len(first)


def test_sft_trainer_train_epoch_updates_batch_sampler_epoch(tmp_path: Path) -> None:
    """`train_epoch` が、バッチサンプラーを経て、元のサンプラーのエポックも更新することを確かめる。"""
    config = SFTConfig(batch_size=2, output_dir=str(tmp_path / "runs"))
    model = JevDecisionModel(
        backbone=DummyBackbone(vocab_size=50, hidden_size=16),  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    tokenizer = cast(PreTrainedTokenizerFast, DummyTokenizer())
    trainer = SFTTrainer(
        config=config, model=model, tokenizer=tokenizer, op_token_id=99
    )
    sampler = TypeTemperatureSampler(["choice", "noul"], alpha=0.5, seed=0)
    batch_sampler = LengthGroupedBatchSampler(sampler, [3, 4], batch_size=2)
    trainer.train_batch_sampler = batch_sampler

    dataset = SFTDataset(samples=[], tokenizer=tokenizer, op_token_id=99)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    trainer.train_epoch(
        epoch=3,
        model=model,
        train_loader=cast(DataLoader[dict[str, Any]], []),
        train_dataset=dataset,
        optimizer=optimizer,
        lr_scheduler=None,
    )
    assert batch_sampler.epoch == 2
    assert sampler.epoch == 2


def test_sft_trainer_train_epoch_reports_padding_ratio(tmp_path: Path) -> None:
    """エポックの指標に、実際のバッチのパディングの割合が入ることを確かめる。

    attention mask の 0 の数を、全トークン数で割った値である。
    1 つ目のバッチは有効 8 + 5 = 13、2 つ目は 6 + 2 = 8 で、全体は 2 * 8 * 2 = 32 トークン。
    """
    trainer, model, dataset = _build_diagnostics_trainer(
        tmp_path, type_grad_norm_interval=0
    )
    first = _mixed_type_train_batch(["choice", "choice"], seed=1)
    second = _mixed_type_train_batch(["choice", "choice"], seed=2)
    first["attention_mask"] = torch.tensor([[1] * 8, [1] * 5 + [0] * 3])
    second["attention_mask"] = torch.tensor([[1] * 6 + [0] * 2, [1] * 2 + [0] * 6])

    metrics = _run_train_epoch(trainer, model, dataset, [first, second])

    assert metrics["padding_ratio"] == pytest.approx((32 - 21) / 32, abs=1e-12)


def test_sft_trainer_train_epoch_padding_ratio_is_zero_without_padding(
    tmp_path: Path,
) -> None:
    """パディングが無ければ、割合が 0 になることを確かめる。"""
    trainer, model, dataset = _build_diagnostics_trainer(
        tmp_path, type_grad_norm_interval=0
    )
    metrics = _run_train_epoch(
        trainer, model, dataset, [_mixed_type_train_batch(["choice", "choice"])]
    )
    assert metrics["padding_ratio"] == 0.0


def test_sft_trainer_train_epoch_omits_padding_ratio_for_empty_epoch(
    tmp_path: Path,
) -> None:
    """バッチが 0 件のエポックでは、割合を 0 と偽らず指標から省くことを確かめる。"""
    trainer, model, dataset = _build_diagnostics_trainer(
        tmp_path, type_grad_norm_interval=0
    )
    metrics = _run_train_epoch(trainer, model, dataset, [])
    assert "padding_ratio" not in metrics


# --- 長さ順のバッチ化: 実トークナイザーを通した結合と、計画の記録 ---


class _VariedStateBuilder:
    """State の長さが大きく異なる、3 つの型のサンプルを返す、テスト用のデータセット構築器。"""

    def __init__(self, seed: int, negative_ratio: float) -> None:
        self.negative_injector = _FakeNegativeInjector()

    def stream_samples(
        self,
        dataset_names: list[str] | None,
        split: str,
        max_samples_per_dataset: int | None,
    ) -> list[UnifiedSample]:
        rng = random.Random(0 if split == "train" else 1)
        samples: list[UnifiedSample] = []
        for index in range(96):
            question_type = (
                QuestionType.CHOICE,
                QuestionType.SCORE,
                QuestionType.NOUL,
            )[index % 3]
            base = _typed_sample(index, question_type)
            samples.append(
                dataclasses.replace(
                    base,
                    state="配送が遅れています。" * rng.randint(1, 40),
                    criteria=(
                        {f"opt_{i}": "配送の遅延" * (i % 3) for i in range(5)}
                        if question_type == QuestionType.CHOICE
                        else base.criteria
                    ),
                    target=(
                        "opt_2" if question_type == QuestionType.CHOICE else base.target
                    ),
                )
            )
        return samples


@pytest.fixture(scope="module")
def real_tokenizer_and_op() -> tuple[PreTrainedTokenizerFast, int]:
    """ModernBERT トークナイザーと [OP] トークン ID を提供するフィクスチャ。"""
    _, tokenizer, op_token_id = prepare_backbone_and_tokenizer(
        DEFAULT_MODERNBERT_MODEL_ID
    )
    return tokenizer, op_token_id


def _build_real_tokenizer_trainer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    real_tokenizer_and_op: tuple[PreTrainedTokenizerFast, int],
    length_grouping: bool,
) -> SFTTrainer:
    """実トークナイザーと、State の長さの異なるサンプルで、`SFTTrainer` を作る。"""
    monkeypatch.setattr("training.trainer.UnifiedDatasetBuilder", _VariedStateBuilder)
    tokenizer, op_token_id = real_tokenizer_and_op
    config = SFTConfig(
        batch_size=8,
        seed=3,
        length_grouping=length_grouping,
        length_group_chunk_multiplier=4,
        max_sequence_length=512,
        output_dir=str(tmp_path / "runs"),
    )
    model = JevDecisionModel(
        backbone=DummyBackbone(vocab_size=50, hidden_size=16),  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    return SFTTrainer(
        config=config, model=model, tokenizer=tokenizer, op_token_id=op_token_id
    )


def test_sft_trainer_length_grouping_plan_matches_real_collated_batches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    real_tokenizer_and_op: tuple[PreTrainedTokenizerFast, int],
) -> None:
    """実トークナイザーで、計画のトークン長と、`DataLoader` が実際に作るバッチが一致することを確かめる。

    訓練の Choice は、候補を並べ替えてトークナイズされる。それでも、バッチごとの系列長と、
    パディングの割合が、並べ替え前に求めたトークン長からの計画と一致する。
    """
    trainer = _build_real_tokenizer_trainer(
        tmp_path, monkeypatch, real_tokenizer_and_op, length_grouping=True
    )
    train_loader, _, _ = trainer.prepare_data()
    batch_sampler = trainer.train_batch_sampler
    assert batch_sampler is not None
    assert trainer.padding_plan is not None
    # State の長さを変えているため、まとめる前のバッチには大きなパディングがある。
    assert trainer.padding_plan["before"] > 0.2

    expected_max_lengths = [
        max(batch_sampler.lengths[i] for i in batch) for batch in batch_sampler
    ]
    actual_max_lengths: list[int] = []
    padded = real = 0
    for batch in train_loader:
        mask = batch["attention_mask"]
        actual_max_lengths.append(mask.size(1))
        padded += mask.numel()
        real += int(mask.sum())

    assert actual_max_lengths == expected_max_lengths
    assert (padded - real) / padded == pytest.approx(
        trainer.padding_plan["after"], abs=1e-12
    )
    assert trainer.padding_plan["after"] < trainer.padding_plan["before"] / 2


def test_sft_trainer_without_length_grouping_has_larger_real_padding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    real_tokenizer_and_op: tuple[PreTrainedTokenizerFast, int],
) -> None:
    """無効のときの実際のパディングの割合が、有効のときより大きいことを確かめる。"""

    def real_padding_ratio(length_grouping: bool) -> float:
        trainer = _build_real_tokenizer_trainer(
            tmp_path / str(length_grouping),
            monkeypatch,
            real_tokenizer_and_op,
            length_grouping=length_grouping,
        )
        train_loader, _, _ = trainer.prepare_data()
        padded = real = 0
        for batch in train_loader:
            padded += batch["attention_mask"].numel()
            real += int(batch["attention_mask"].sum())
        return (padded - real) / padded

    assert real_padding_ratio(True) < real_padding_ratio(False) / 2


def _build_summary_trainer(
    tmp_path: Path, padding_plan: dict[str, float] | None
) -> SFTTrainer:
    """`train()` の最後まで回し、与えた計画を持つ、モックデータの Trainer を作る。"""
    config = SFTConfig(
        num_epochs=1, batch_size=2, seed=42, output_dir=str(tmp_path / "runs")
    )
    model = JevDecisionModel(
        backbone=DummyBackbone(vocab_size=50, hidden_size=16),  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    tokenizer = cast(PreTrainedTokenizerFast, DummyTokenizer())
    batch = _mixed_type_train_batch(["choice", "choice"])
    loader = cast(DataLoader[dict[str, Any]], [batch])
    dataset = SFTDataset(samples=[], tokenizer=tokenizer, op_token_id=99)

    class PlanTrainer(SFTTrainer):
        def prepare_data(
            self,
        ) -> tuple[DataLoader[dict[str, Any]], DataLoader[dict[str, Any]], SFTDataset]:
            self.padding_plan = padding_plan
            return loader, loader, dataset

    return PlanTrainer(config=config, model=model, tokenizer=tokenizer, op_token_id=99)


def test_sft_trainer_train_records_padding_plan_in_summary(tmp_path: Path) -> None:
    """パディングの計画が、`train()` の戻り値と `final_summary.md` に残ることを確かめる。"""
    plan = {"before": 0.4375, "after": 0.0625}
    trainer = _build_summary_trainer(tmp_path, plan)

    summary = trainer.train()

    assert summary["padding_plan"] == plan
    text = (trainer.run_dir / "final_summary.md").read_text(encoding="utf-8")
    assert "43.8% -> 6.2%" in text


def test_sft_trainer_train_summary_has_no_padding_plan_without_grouping(
    tmp_path: Path,
) -> None:
    """計画が無い場合は、戻り値が None で、`final_summary.md` にパディングの行が無いことを確かめる。"""
    trainer = _build_summary_trainer(tmp_path, None)

    summary = trainer.train()

    assert summary["padding_plan"] is None
    text = (trainer.run_dir / "final_summary.md").read_text(encoding="utf-8")
    assert "Padding" not in text


@pytest.mark.parametrize(
    ("commit", "dirty", "expected"),
    [
        ("abc123", True, ("abc123", True)),
        ("abc123", False, ("abc123", False)),
        (None, True, ("unknown", True)),
        (None, None, ("unknown", False)),
    ],
    ids=["dirty", "clean", "commit_unavailable", "unavailable"],
)
def test_collect_run_metadata_records_git_state(
    commit: str | None,
    dirty: bool | None,
    expected: tuple[str, bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Git の情報を項目ごとに記録する。取得できない項目は、コミットを `unknown`、変更の有無を False とする。"""
    monkeypatch.setattr(trainer, "read_git_commit", lambda: commit)
    monkeypatch.setattr(trainer, "read_git_dirty", lambda: dirty)
    monkeypatch.setattr(trainer, "describe_device", lambda: "Fake GPU")

    metadata = trainer.collect_run_metadata(SFTConfig())

    assert (metadata["git_commit"], metadata["git_dirty"]) == expected
    assert metadata["device"] == "Fake GPU"
