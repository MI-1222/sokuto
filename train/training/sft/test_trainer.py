"""SFT のトレーナー (`training/sft/trainer.py`) のテスト。

設定から損失への受け渡し、不正な設定の拒否、データの準備、型ごとの抽出と長さ順のバッチ化、
型ごとの診断、位置バイアスの評価、最良のチェックポイントの選び方と保存、要約と実行の記録、
小規模な学習ループの動作を確かめる。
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

from data.length_grouping import (
    LengthGroupedBatchSampler,
    compute_padding_ratio,
)
from data.schema import QuestionType, UnifiedSample
from data.type_sampler import TypeTemperatureSampler
from models.backbone import DEFAULT_MODERNBERT_MODEL_ID, prepare_backbone_and_tokenizer
from models.decision_head import JevDecisionModel
from testing.training_doubles import (
    DummyBackbone,
    DummyTokenizer,
)
from training.losses.choice_losses import LabelSmoothedFocalLoss
from training.losses.loss import JevMultiTaskLoss
from training.losses.noul_losses import AsymmetricBCELoss, AsymmetricLoss
from training.losses.score_losses import (
    EarthMoverDistanceLoss,
    RankedProbabilityScoreLoss,
)
from training.sft import trainer
from training.sft.config import SFTConfig
from training.sft.sft_data import SFTDataset
from training.sft.trainer import SFTTrainer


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


def test_sft_trainer_train_passes_run_results_to_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """要約には、学習したエポック数、最良のエポックと指標、ゼロショットの正解率、最良の検証の指標を渡す。"""
    config = SFTConfig(
        num_epochs=2, batch_size=2, seed=42, output_dir=str(tmp_path / "runs")
    )
    model = JevDecisionModel(
        backbone=DummyBackbone(vocab_size=50, hidden_size=16),  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    test_trainer = SFTTrainer(
        config=config,
        model=model,
        tokenizer=cast(PreTrainedTokenizerFast, DummyTokenizer()),
        op_token_id=99,
    )
    sample_dataset = SFTDataset(
        samples=[], tokenizer=test_trainer.tokenizer, op_token_id=99
    )
    batches = [
        {
            "input_ids": torch.randint(1, 40, (2, 8), dtype=torch.long),
            "attention_mask": torch.ones((2, 8), dtype=torch.long),
            "op_indices": torch.tensor([[2, 5], [1, 4]], dtype=torch.long),
            "op_mask": torch.ones((2, 2), dtype=torch.bool),
            "labels": torch.tensor([0, 1], dtype=torch.long),
            "question_types": ["choice", "choice"],
            "is_negatives": torch.tensor([False, False], dtype=torch.bool),
        }
    ]
    monkeypatch.setattr(
        test_trainer,
        "prepare_data",
        lambda: (batches, batches, sample_dataset),
    )
    received: dict[str, Any] = {}

    def fake_render(**kwargs: Any) -> str:
        received.update(kwargs)
        return "summary"

    monkeypatch.setattr(trainer, "render_sft_summary", fake_render)

    result = test_trainer.train()

    history = test_trainer.metrics_history
    best_epoch = result["best_epoch"]
    assert received["run_dir"] == test_trainer.run_dir
    assert received["model_name_or_path"] == config.model_name_or_path
    assert received["epochs_trained"] == 2
    assert received["best_epoch"] == best_epoch
    assert received["eval_metric"] == config.eval_metric
    assert received["best_metric"] == result["best_metric"]
    assert received["initial_accuracy"] == history[0]["metrics"]["accuracy"]
    assert received["padding_plan"] is None
    assert received["best_val_metrics"] == history[best_epoch].get("val", {})
    assert (test_trainer.run_dir / "final_summary.md").read_text(
        encoding="utf-8"
    ) == "summary"


def test_evaluate_position_bias_passes_trainer_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """トレーナーの位置バイアスの評価は、設定の系列長とシード、保持した検証サンプルを渡す。"""
    config = SFTConfig(
        output_dir=str(tmp_path / "runs"), max_sequence_length=321, seed=17
    )
    model = JevDecisionModel(
        backbone=DummyBackbone(vocab_size=50, hidden_size=16),  # type: ignore[arg-type]
        mlp_hidden_size=16,
    )
    tokenizer = cast(PreTrainedTokenizerFast, DummyTokenizer())
    test_trainer = SFTTrainer(
        config=config, model=model, tokenizer=tokenizer, op_token_id=99
    )
    held_samples = [_typed_sample(0, QuestionType.CHOICE)]
    test_trainer.val_samples = held_samples
    received: dict[str, Any] = {}

    def fake_measure(**kwargs: Any) -> dict[str, Any]:
        received.update(kwargs)
        return {"position_bias_evaluated_samples": 0}

    monkeypatch.setattr(trainer, "measure_position_bias", fake_measure)

    # 評価には、トレーナーが持つモデルではなく、引数のモデル (Accelerate で包んだもの) を使う。
    other_model = nn.Linear(1, 1)
    test_trainer.evaluate_position_bias(model=other_model, max_samples=5, threshold=0.1)

    assert received["model"] is other_model
    assert received["samples"] is held_samples
    assert received["tokenizer"] is tokenizer
    assert received["op_token_id"] == 99
    assert received["max_length"] == 321
    assert received["seed"] == 17
    assert received["max_samples"] == 5
    assert received["threshold"] == 0.1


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
    monkeypatch.setattr("training.sft.sft_data.UnifiedDatasetBuilder", _FakeBuilder)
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


def test_sft_trainer_prepare_data_separates_train_and_validation_datasets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """訓練の Dataset は負例を含んで並べ替えを有効にし、検証の Dataset は負例を含まず並べ替えない。"""
    trainer = _build_trainer_with_fake_builder(tmp_path, monkeypatch, alpha=0.5)
    _, val_loader, train_dataset = trainer.prepare_data()
    val_dataset = cast(SFTDataset, val_loader.dataset)

    assert train_dataset.is_train is True
    assert val_dataset.is_train is False
    # 偽の注入器は、訓練にだけ負例を 1 件足す。
    assert len(train_dataset) == len(val_dataset) + 1
    assert train_dataset.samples[-1].sample_id == "choice_900"
    assert all(sample.sample_id != "choice_900" for sample in val_dataset.samples)
    assert trainer.val_samples == val_dataset.samples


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
    from training.sft.validation_metrics import ValidationSampleCollector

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
    from training.sft.validation_metrics import ValidationSampleCollector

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

    monkeypatch.setattr("training.sft.trainer.compute_token_lengths", fake_lengths)
    return calls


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

    monkeypatch.setattr("training.sft.trainer.compute_token_lengths", forbidden)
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
    with caplog.at_level("INFO", logger="training.sft.trainer"):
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
    monkeypatch.setattr(
        "training.sft.sft_data.UnifiedDatasetBuilder", _VariedStateBuilder
    )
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
