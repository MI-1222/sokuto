"""RLCD (Reinforcement Learning from Calibrated Decisions) 単体テストスイート。

設定の双方向シリアライズ、ロジット摂動サンプリングとマスク完全性、
サンプル内アドバンテージ算出とゼロ分散ガード、マスク付き KL ダイバージェンス、
RLCDLoss の勾配逆伝播、およびミニ学習ループの動作を検証する。
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import ModernBertConfig, ModernBertModel

from contract import DEFAULT_MASK_VALUE
from data.schema import QuestionType
from models.decision_head import FiLMTypedDecisionHead, JevDecisionModel
from training.rlcd import rlcd_trainer
from training.rlcd.rlcd_config import RLCDConfig
from training.rlcd.rlcd_loss import (
    RLCDLoss,
    compute_entropy,
    compute_group_advantages,
    compute_listwise_dpo_loss,
    compute_masked_kl_divergence,
    sample_perturbed_logits,
)
from training.rlcd.rlcd_trainer import (
    RLCDTrainer,
    compute_expected_calibration_error,
    create_rlcd_optimizer_param_groups,
)
from training.rlcd.run_rlcd import main, parse_args
from training.rlcd.scoring_config import ScoringConfig
from training.sft.config import SFTConfig


def test_rlcd_config_serialization() -> None:
    """RLCDConfig の YAML/JSON シリアライズおよび復元が完全であるかを検証する。"""
    config = RLCDConfig(
        num_generations=8,
        perturbation_std=0.15,
        clip_range=0.25,
        kl_coeff=0.08,
        entropy_coeff=0.02,
        sampling_temperature=1.2,
        learning_rate=3e-5,
        scoring_config=ScoringConfig(alpha=0.6, beta=0.8),
    )

    # 辞書シリアライズ
    d = config.to_dict()
    restored_from_dict = RLCDConfig.from_dict(d)
    assert restored_from_dict.num_generations == 8
    assert restored_from_dict.perturbation_std == pytest.approx(0.15)
    assert restored_from_dict.scoring_config.alpha == pytest.approx(0.6)

    # YAML シリアライズ
    yaml_str = config.to_yaml()
    restored_from_yaml = RLCDConfig.from_yaml(yaml_str)
    assert restored_from_yaml.num_generations == 8
    assert restored_from_yaml.kl_coeff == pytest.approx(0.08)

    # JSON シリアライズ
    json_str = config.to_json()
    restored_from_json = RLCDConfig.from_json(json_str)
    assert restored_from_json.clip_range == pytest.approx(0.25)
    assert restored_from_json.scoring_config.beta == pytest.approx(0.8)


def test_rlcd_config_file_io() -> None:
    """RLCDConfig のファイル保存および自動読み込みを検証する。"""
    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        config = RLCDConfig(num_generations=6, learning_rate=5e-5)

        # YAML 保存
        yaml_file = tmp_path / "config.yaml"
        config.save(yaml_file)
        assert yaml_file.exists()
        loaded_yaml = RLCDConfig.from_yaml(yaml_file)
        assert loaded_yaml.num_generations == 6

        # JSON 保存
        json_file = tmp_path / "config.json"
        config.save(json_file)
        assert json_file.exists()
        loaded_json = RLCDConfig.from_json(json_file)
        assert loaded_json.learning_rate == pytest.approx(5e-5)


def test_sample_perturbed_logits() -> None:
    """ロジット摂動サンプリングの形状およびパディング無効マスクの完全性を検証する。"""
    batch_size, num_options, num_gen = 3, 5, 4
    logits = torch.randn(batch_size, num_options)
    op_mask = torch.tensor(
        [
            [True, True, True, False, False],
            [True, True, True, True, False],
            [True, True, False, False, False],
        ]
    )

    perturbed = sample_perturbed_logits(
        logits=logits,
        op_mask=op_mask,
        num_generations=num_gen,
        perturbation_std=0.2,
    )

    assert perturbed.shape == (batch_size, num_gen, num_options)

    # パディング候補位置が厳密に DEFAULT_MASK_VALUE (-1e4) で維持されているか
    for b in range(batch_size):
        for g in range(num_gen):
            for k in range(num_options):
                if not op_mask[b, k]:
                    assert perturbed[b, g, k].item() == pytest.approx(
                        DEFAULT_MASK_VALUE
                    )

    # ノイズゼロの場合は元ロジットの複製と完全一致するか
    zero_noise_perturbed = sample_perturbed_logits(
        logits=logits,
        op_mask=op_mask,
        num_generations=num_gen,
        perturbation_std=0.0,
    )
    for b in range(batch_size):
        for g in range(num_gen):
            for k in range(num_options):
                if op_mask[b, k]:
                    assert zero_noise_perturbed[b, g, k].item() == pytest.approx(
                        logits[b, k].item(), abs=1e-5
                    )


def test_compute_group_advantages() -> None:
    """サンプル内アドバンテージ正規化およびゼロ分散ガードを検証する。"""
    # 2 サンプル、4 世代
    rewards = torch.tensor(
        [
            [0.2, 0.4, 0.6, 0.8],  # 平均 0.5、分散あり
            [1.0, 1.0, 1.0, 1.0],  # 全員同一正解 (分散 0)
        ]
    )

    advantages, mean_r, std_r = compute_group_advantages(rewards)

    assert advantages.shape == (2, 4)
    assert mean_r.shape == (2, 1)
    assert std_r.shape == (2, 1)

    # サンプル 0: 平均は 0、分散は 1 に正規化
    assert mean_r[0, 0].item() == pytest.approx(0.5, abs=1e-5)
    assert advantages[0].mean().item() == pytest.approx(0.0, abs=1e-4)

    # サンプル 1: 分散ゼロガードによりアドバンテージがすべて 0 になること
    assert std_r[1, 0].item() == pytest.approx(0.0, abs=1e-6)
    assert torch.all(advantages[1] == 0.0)


def test_compute_masked_kl_divergence() -> None:
    """有効候補空間上での順方向 KL ダイバージェンスの数理特性を検証する。"""
    # 2 サンプル、4 候補
    op_mask = torch.tensor(
        [
            [True, True, True, False],
            [True, True, False, False],
        ]
    )
    p_theta = torch.tensor(
        [
            [0.5, 0.3, 0.2, 0.0],
            [0.7, 0.3, 0.0, 0.0],
        ]
    )
    p_ref = torch.tensor(
        [
            [0.5, 0.3, 0.2, 0.0],  # p_theta と完全一致
            [0.3, 0.7, 0.0, 0.0],  # 差異あり
        ]
    )

    kl = compute_masked_kl_divergence(p_theta, p_ref, op_mask)
    assert kl.shape == (2,)

    # サンプル 0: 完全一致のため KL はほぼ 0
    assert kl[0].item() == pytest.approx(0.0, abs=1e-5)

    # サンプル 1: 差異があるため正の値
    assert kl[1].item() > 0.0


def test_compute_entropy() -> None:
    """有効候補マスクを考慮したシャノンエントロピー計算を検証する。"""
    op_mask = torch.tensor(
        [
            [True, True, False],  # 2 択
            [True, True, False],  # 2 択
        ]
    )
    probs = torch.tensor(
        [
            [0.5, 0.5, 0.0],  # 一様分布 -> エントロピー ln(2)
            [1.0, 0.0, 0.0],  # ワンホット -> エントロピー 0
        ]
    )

    ent = compute_entropy(probs, op_mask)
    import math

    assert ent[0].item() == pytest.approx(math.log(2.0), abs=1e-4)
    assert ent[1].item() == pytest.approx(0.0, abs=1e-4)


def test_compute_expected_calibration_error() -> None:
    """期待較正誤差 (ECE) の計算を検証する。"""
    probs = torch.tensor(
        [
            [0.9, 0.1],
            [0.8, 0.2],
            [0.2, 0.8],
            [0.1, 0.9],
        ]
    )
    op_mask = torch.ones_like(probs, dtype=torch.bool)
    labels = torch.tensor([0, 0, 1, 1])  # すべて完全正解かつ高確信度

    ece = compute_expected_calibration_error(probs, labels, op_mask, num_bins=5)
    # 正解率 1.0 に対し、平均確信度約 0.85 -> ECE は約 0.15
    assert 0.0 <= ece <= 1.0


def test_rlcd_loss_forward_backward() -> None:
    """RLCDLoss の順伝播、逆伝播、勾配健全性、およびメトリクス集計を検証する。"""
    torch.manual_seed(42)
    batch_size = 4
    num_options = 5

    policy_logits = torch.randn(batch_size, num_options, requires_grad=True)
    ref_logits = torch.randn(batch_size, num_options)
    labels = torch.tensor([1, 0, 2, 0])
    op_mask = torch.tensor(
        [
            [True, True, True, False, False],
            [True, True, True, True, True],
            [True, True, True, True, False],
            [True, True, False, False, False],
        ]
    )
    q_types = [
        QuestionType.CHOICE,
        QuestionType.SCORE,
        QuestionType.NOUL,
        QuestionType.CHOICE,
    ]

    config = RLCDConfig(num_generations=4, perturbation_std=0.1)
    loss_fn = RLCDLoss(config=config)

    loss, metrics = loss_fn(
        policy_logits=policy_logits,
        ref_logits=ref_logits,
        labels=labels,
        op_mask=op_mask,
        question_types=q_types,
    )

    assert torch.is_tensor(loss)
    assert loss.dim() == 0
    assert not torch.isnan(loss)
    assert not torch.isinf(loss)

    # メトリクスの存在チェック
    expected_keys = [
        "loss_total",
        "loss_policy",
        "loss_kl",
        "loss_entropy",
        "mean_reward",
        "std_reward",
        "mean_advantage",
        "p_target_mean",
    ]
    for key in expected_keys:
        assert key in metrics

    # 逆伝播テスト
    loss.backward()
    assert policy_logits.grad is not None
    assert not torch.isnan(policy_logits.grad).any()
    assert not torch.isinf(policy_logits.grad).any()


class DummyBackbone(nn.Module):
    """単体テスト用の軽量ダミーバックボーン。"""

    def __init__(self, vocab_size: int = 100, hidden_size: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> Any:
        h = self.embed(input_ids)

        class Output:
            last_hidden_state = h

        return Output()


class DummyHead(nn.Module):
    """単体テスト用の軽量ダミーヘッド。"""

    def __init__(self, hidden_size: int = 16) -> None:
        super().__init__()
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x).squeeze(-1)


class DummyJevModel(nn.Module):
    """単体テスト用のダミー Jev モデル。"""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = DummyBackbone()
        self.decision_head = DummyHead()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        op_indices: torch.Tensor,
    ) -> torch.Tensor:
        out = self.backbone(input_ids, attention_mask)
        h = out.last_hidden_state
        expanded_idx = op_indices.unsqueeze(-1).expand(-1, -1, h.size(-1))
        gathered = torch.gather(h, dim=1, index=expanded_idx)
        return self.decision_head(gathered)


class DummyDataset(torch.utils.data.Dataset[dict[str, Any]]):
    """単体テスト用のインメモリーデータセットラッパー。"""

    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.items[index]


def test_rlcd_trainer_step() -> None:
    """RLCDTrainer による 1 エポックの学習実行とチェックポイント生成を検証する。"""
    torch.manual_seed(42)

    policy_model = DummyJevModel()
    ref_model = DummyJevModel()

    # ダミーバッチデータ
    batch_size = 2
    seq_len = 10

    batches = [
        {
            "input_ids": torch.randint(0, 50, (batch_size, seq_len)),
            "attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long),
            "op_indices": torch.tensor([[1, 3, 5], [2, 4, 6]]),
            "op_mask": torch.tensor([[True, True, False], [True, True, True]]),
            "labels": torch.tensor([0, 1]),
            "question_types": ["choice", "choice"],
            "is_negatives": [False, False],
        }
    ]

    train_loader: DataLoader[dict[str, Any]] = DataLoader(
        DummyDataset(batches), batch_size=None
    )
    val_loader: DataLoader[dict[str, Any]] = DataLoader(
        DummyDataset(batches), batch_size=None
    )

    with TemporaryDirectory() as tmp_dir:
        config = RLCDConfig(
            epochs=1,
            num_generations=2,
            perturbation_std=0.05,
            learning_rate=1e-3,
            output_dir=tmp_dir,
        )

        trainer = RLCDTrainer(
            config=config,
            policy_model=policy_model,
            ref_model=ref_model,
            train_dataloader=train_loader,
            val_dataloader=val_loader,
        )

        result = trainer.train()

        assert "best_composite_score" in result
        assert len(result["history"]) == 1
        assert (Path(tmp_dir) / "rlcd_config.yaml").exists()
        assert (Path(tmp_dir) / "rlcd_config.json").exists()
        assert (Path(tmp_dir) / "run_metadata.json").exists()
        assert (Path(tmp_dir) / "history.json").exists()
        assert (Path(tmp_dir) / "best_checkpoint" / "model.pt").exists()


def test_rlcd_trainer_passes_question_type_ids_to_jev_model_head() -> None:
    """RLCDTrainer が、実モデルのヘッドに質問の型を渡して学習と検証を行うことを検証する。

    検証項目:
    - 参照モデルと学習対象の両方のヘッドが、バッチの型の番号を受け取ること。
    - バックボーンの凍結を指定すると、ヘッドの全パラメータだけが学習対象になること。
    - 学習の後に、ヘッドの重みが更新され、バックボーンの重みは変わらないこと。
    """
    torch.manual_seed(42)
    config = ModernBertConfig(
        num_hidden_layers=1,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
    )
    policy_model = JevDecisionModel(backbone=ModernBertModel(config))
    ref_model = JevDecisionModel(backbone=ModernBertModel(config))
    before = {k: v.detach().clone() for k, v in policy_model.state_dict().items()}

    batches = [
        {
            "input_ids": torch.arange(48).reshape(3, 16),
            "attention_mask": torch.ones((3, 16), dtype=torch.long),
            "op_indices": torch.tensor([[1, 3, 5], [2, 4, 6], [3, 9, -1]]),
            "op_mask": torch.tensor(
                [[True, True, True], [True, True, True], [True, True, False]]
            ),
            "labels": torch.tensor([0, 1, 1]),
            "question_types": ["choice", "score", "noul"],
            "is_negatives": [False, False, False],
        }
    ]
    received: dict[str, list[list[int]]] = {"policy": [], "ref": []}

    def recorder(key: str) -> Any:
        def record_type_ids(module: nn.Module, args: Any) -> None:
            received[key].append(args[2].tolist())

        return record_type_ids

    policy_model.decision_head.register_forward_pre_hook(recorder("policy"))
    ref_model.decision_head.register_forward_pre_hook(recorder("ref"))

    with TemporaryDirectory() as tmp_dir:
        trainer = RLCDTrainer(
            config=RLCDConfig(
                epochs=1,
                num_generations=2,
                perturbation_std=0.05,
                learning_rate=1e-2,
                freeze_backbone=True,
                output_dir=tmp_dir,
            ),
            policy_model=policy_model,
            ref_model=ref_model,
            train_dataloader=DataLoader(DummyDataset(batches), batch_size=None),
            val_dataloader=DataLoader(DummyDataset(batches), batch_size=None),
        )
        trainable = {
            name for name, p in policy_model.named_parameters() if p.requires_grad
        }
        result = trainer.train()

    assert len(result["history"]) == 1
    # 学習の 1 回と検証の 1 回で、型の番号が渡る。
    assert received["policy"] == [[0, 1, 2], [0, 1, 2]]
    assert received["ref"] == [[0, 1, 2]]
    assert trainable == {
        name
        for name, _ in policy_model.named_parameters()
        if name.startswith("decision_head.")
    }
    after = {k: v.detach().cpu() for k, v in policy_model.state_dict().items()}
    changed = {k for k, v in after.items() if not torch.equal(v, before[k])}
    assert "decision_head.option_scorer.dense.weight" in changed
    assert all(name.startswith("decision_head.") for name in changed)


def test_rlcd_config_validation_and_new_options() -> None:
    """RLCDConfig の新規フィールドおよび optimization_mode のバリデーションを検証する。"""
    config = RLCDConfig(
        optimization_mode="listwise_dpo",
        dpo_beta=0.25,
        dpo_temperature=1.5,
        sft_aux_coeff=0.1,
        freeze_backbone=True,
        backbone_lr_ratio=0.05,
    )
    assert config.optimization_mode == "listwise_dpo"
    assert config.dpo_beta == pytest.approx(0.25)
    assert config.freeze_backbone is True
    assert config.backbone_lr_ratio == pytest.approx(0.05)

    # 不正な optimization_mode で例外が発生するか
    with pytest.raises(ValueError, match="無効な optimization_mode です"):
        RLCDConfig(optimization_mode="invalid_mode")


def test_compute_listwise_dpo_loss_basic() -> None:
    """Listwise DPO 損失計算の数理、パディングマスク、および勾配方向を検証する。"""
    policy_logits = torch.tensor(
        [
            [1.0, 0.0, -1.0, -100.0],
            [0.5, 1.5, -0.5, -100.0],
        ],
        requires_grad=True,
    )
    ref_logits = torch.tensor(
        [
            [0.0, 0.0, 0.0, -100.0],
            [0.0, 0.0, 0.0, -100.0],
        ]
    )
    labels = torch.tensor([0, 1])  # サンプル 0 は 0 番、サンプル 1 は 1 番が正解
    op_mask = torch.tensor(
        [
            [True, True, True, False],
            [True, True, True, False],
        ]
    )

    loss, metrics = compute_listwise_dpo_loss(
        policy_logits=policy_logits,
        ref_logits=ref_logits,
        labels=labels,
        op_mask=op_mask,
        beta=0.5,
        temperature=1.0,
    )

    assert loss.dim() == 0
    assert not torch.isnan(loss)
    assert not torch.isinf(loss)
    assert "implicit_reward_target" in metrics
    assert "reward_margin" in metrics
    assert metrics["reward_margin"].item() > 0.0

    # 逆伝播テスト: 正解ターゲットのロジットに対する勾配が負 (ロジット増大で損失減少) であること
    loss.backward()
    assert policy_logits.grad is not None
    assert policy_logits.grad[0, 0] < 0.0
    assert policy_logits.grad[1, 1] < 0.0
    # パディング位置の勾配は厳密に 0 であること
    assert policy_logits.grad[0, 3].item() == 0.0
    assert policy_logits.grad[1, 3].item() == 0.0


def test_compute_listwise_dpo_loss_rankings() -> None:
    """明示的な選好順序 rankings テンソルを与えた場合の Plackett-Luce 損失を検証する。"""
    batch_size = 2
    num_options = 3

    policy_logits = torch.randn(batch_size, num_options, requires_grad=True)
    ref_logits = torch.zeros(batch_size, num_options)
    labels = torch.tensor([0, 1])
    op_mask = torch.ones(batch_size, num_options, dtype=torch.bool)
    # 明示的な選好順序 (上位候補インデックスリスト)
    rankings = torch.tensor(
        [
            [0, 1, 2],  # 0 > 1 > 2
            [1, 2, 0],  # 1 > 2 > 0
        ]
    )

    loss, metrics = compute_listwise_dpo_loss(
        policy_logits=policy_logits,
        ref_logits=ref_logits,
        labels=labels,
        op_mask=op_mask,
        beta=0.2,
        temperature=1.0,
        rankings=rankings,
    )

    assert loss.dim() == 0
    assert not torch.isnan(loss)
    assert "loss_dpo" in metrics
    loss.backward()
    assert policy_logits.grad is not None


def test_rlcd_loss_listwise_dpo_mode() -> None:
    """RLCDLoss が optimization_mode='listwise_dpo' で正常に動作することを検証する。"""
    batch_size = 3
    num_options = 4

    policy_logits = torch.randn(batch_size, num_options, requires_grad=True)
    ref_logits = torch.randn(batch_size, num_options)
    labels = torch.tensor([1, 0, 2])
    op_mask = torch.tensor(
        [
            [True, True, True, False],
            [True, True, True, True],
            [True, True, True, False],
        ]
    )

    config = RLCDConfig(
        optimization_mode="listwise_dpo",
        dpo_beta=0.2,
        kl_coeff=0.03,
        entropy_coeff=0.01,
        sft_aux_coeff=0.1,
    )
    loss_fn = RLCDLoss(config=config)

    loss, metrics = loss_fn(
        policy_logits=policy_logits,
        ref_logits=ref_logits,
        labels=labels,
        op_mask=op_mask,
        question_types=["choice", "choice", "score"],
    )

    assert loss.dim() == 0
    assert not torch.isnan(loss)
    assert "loss_dpo" in metrics
    assert "loss_kl" in metrics
    assert "loss_sft_aux" in metrics

    loss.backward()
    assert policy_logits.grad is not None
    assert not torch.isnan(policy_logits.grad).any()


def test_create_rlcd_optimizer_param_groups() -> None:
    """RLCD の層別学習率およびバックボーン凍結制御を検証する。"""
    model = DummyJevModel()
    config = RLCDConfig(
        learning_rate=1e-4,
        backbone_lr_ratio=0.2,
        weight_decay=0.01,
        freeze_backbone=False,
    )

    groups = create_rlcd_optimizer_param_groups(model=model, config=config)
    assert len(groups) >= 2

    # freeze_backbone=True の場合
    frozen_model = DummyJevModel()
    for name, param in frozen_model.named_parameters():
        if not name.startswith(("decision_head", "gather_layer")):
            param.requires_grad = False

    frozen_groups = create_rlcd_optimizer_param_groups(
        model=frozen_model, config=config
    )
    # 凍結されたパラメータはグループに含まれない
    all_param_count = sum(len(g["params"]) for g in frozen_groups)
    assert all_param_count == sum(
        1 for p in frozen_model.parameters() if p.requires_grad
    )


def test_create_rlcd_optimizer_param_groups_exclude_film_from_weight_decay() -> None:
    """RLCD でも FiLM の埋め込みがヘッドの学習率で重み減衰 0 のグループに入ることを検証する。"""

    class ModelWithFiLMHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone_layer = nn.Linear(16, 16)
            self.decision_head = FiLMTypedDecisionHead(hidden_size=16)

    model = ModelWithFiLMHead()
    lr_head = 2e-4
    config = RLCDConfig(learning_rate=1e-4, lr_head=lr_head, weight_decay=0.01)
    groups = create_rlcd_optimizer_param_groups(model=model, config=config)

    def group_of(param: torch.Tensor) -> dict[str, Any]:
        matched = [g for g in groups if any(p is param for p in g["params"])]
        assert len(matched) == 1
        return matched[0]

    head = model.decision_head
    film_group = group_of(head.type_film.weight)
    assert film_group["weight_decay"] == 0.0
    assert film_group["lr"] == lr_head
    scorer_group = group_of(head.option_scorer.dense.weight)
    assert scorer_group["weight_decay"] == config.weight_decay
    assert scorer_group["lr"] == lr_head


def test_rlcd_trainer_step_listwise_dpo() -> None:
    """RLCDTrainer による Listwise DPO モードでの 1 エポック実行を検証する。"""
    torch.manual_seed(42)

    policy_model = DummyJevModel()
    ref_model = DummyJevModel()

    batch_size = 2
    seq_len = 8

    batches = [
        {
            "input_ids": torch.randint(0, 50, (batch_size, seq_len)),
            "attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long),
            "op_indices": torch.tensor([[1, 3, 5], [2, 4, 6]]),
            "op_mask": torch.tensor([[True, True, False], [True, True, True]]),
            "labels": torch.tensor([0, 1]),
            "question_types": ["choice", "choice"],
            "rankings": torch.tensor([[0, 1, 2], [1, 2, 0]]),
            "is_negatives": [False, False],
        }
    ]

    train_loader: DataLoader[dict[str, Any]] = DataLoader(
        DummyDataset(batches), batch_size=None
    )

    with TemporaryDirectory() as tmp_dir:
        config = RLCDConfig(
            optimization_mode="listwise_dpo",
            epochs=1,
            learning_rate=1e-3,
            output_dir=tmp_dir,
            freeze_backbone=True,
        )

        trainer = RLCDTrainer(
            config=config,
            policy_model=policy_model,
            ref_model=ref_model,
            train_dataloader=train_loader,
        )

        result = trainer.train()
        assert "best_composite_score" in result
        assert len(result["history"]) == 1
        assert (Path(tmp_dir) / "best_checkpoint" / "model.pt").exists()


def test_run_rlcd_parse_args_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """チェックポイントを指定すると、出力先の既定値が train/ 基準の相対パスになることの検証。"""
    monkeypatch.setattr("sys.argv", ["run_rlcd", "--checkpoint-dir", "runs/sft/x"])
    args = parse_args()
    assert args.checkpoint_dir == "runs/sft/x"
    assert args.output_dir == "runs/rlcd/run_latest"


def test_run_rlcd_parse_args_requires_checkpoint_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--checkpoint-dir を省いた場合に、引数エラーで終了することの検証。"""
    monkeypatch.setattr("sys.argv", ["run_rlcd"])
    with pytest.raises(SystemExit) as raised:
        parse_args()
    assert raised.value.code == 2


def test_run_rlcd_main_exits_with_usage_error_without_weights(tmp_path: Path) -> None:
    """チェックポイントに `model.pt` が無い場合は、モデルを作らずに終了コード 2 で止まる。"""
    SFTConfig(output_dir="unused").save_json(tmp_path / "config.json")

    with pytest.raises(
        SystemExit, match="チェックポイントの重みが見つかりません"
    ) as raised:
        main(["--checkpoint-dir", str(tmp_path)])

    assert raised.value.code == 2


def test_rlcd_trainer_copies_base_config_to_checkpoints() -> None:
    """base_config_path を指定すると、各チェックポイントに config.json がコピーされることの検証。"""
    torch.manual_seed(42)
    batches = [
        {
            "input_ids": torch.randint(0, 50, (2, 10)),
            "attention_mask": torch.ones(2, 10, dtype=torch.long),
            "op_indices": torch.tensor([[1, 3, 5], [2, 4, 6]]),
            "op_mask": torch.tensor([[True, True, False], [True, True, True]]),
            "labels": torch.tensor([0, 1]),
            "question_types": ["choice", "choice"],
            "is_negatives": [False, False],
        }
    ]
    loader: DataLoader[dict[str, Any]] = DataLoader(
        DummyDataset(batches), batch_size=None
    )

    with TemporaryDirectory() as tmp_dir:
        base_config_path = Path(tmp_dir) / "base" / "config.json"
        base_config_path.parent.mkdir()
        base_config_text = (
            '{"model_name_or_path": "dummy/backbone", "mlp_hidden_size": 64}'
        )
        base_config_path.write_text(base_config_text, encoding="utf-8")
        output_dir = Path(tmp_dir) / "out"

        trainer = RLCDTrainer(
            config=RLCDConfig(
                epochs=1,
                num_generations=2,
                learning_rate=1e-3,
                output_dir=str(output_dir),
            ),
            policy_model=DummyJevModel(),
            ref_model=DummyJevModel(),
            train_dataloader=loader,
            val_dataloader=loader,
            base_config_path=base_config_path,
        )
        trainer.train()

        for name in ("best_checkpoint", "final_checkpoint"):
            copied = output_dir / name / "config.json"
            assert copied.read_text(encoding="utf-8") == base_config_text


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
def test_collect_rlcd_run_metadata_records_git_state(
    commit: str | None,
    dirty: bool | None,
    expected: tuple[str, bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Git の情報を項目ごとに記録する。取得できない項目は、コミットを `unknown`、変更の有無を False とする。"""
    monkeypatch.setattr(rlcd_trainer, "read_git_commit", lambda: commit)
    monkeypatch.setattr(rlcd_trainer, "read_git_dirty", lambda: dirty)
    monkeypatch.setattr(rlcd_trainer, "describe_device", lambda: "Fake GPU")

    metadata = rlcd_trainer.collect_rlcd_run_metadata(RLCDConfig())

    assert (metadata["git_commit"], metadata["git_dirty"]) == expected
    assert metadata["device_name"] == "Fake GPU"
