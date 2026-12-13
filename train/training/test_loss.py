"""数理的複合損失エンジン (JevMultiTaskLoss) の包括的単体テスト。

Choice 型 (Label Smoothing + Focal), Score 型 (正規化 RPS、EMD / Wasserstein 順序尺度幾何),
Noul 型 (2 候補の softmax の CE、ASL), InfoNCE 対照損失、パディング不変性、および
異種タスク混在バッチにおける勾配健全性を網羅的に検証する。
"""

import math

import pytest
import torch
from torch import nn

from data.schema import QuestionType
from models.decision_head import JevDecisionModel
from training.auxiliary_losses import (
    InfoNCEContrastiveLoss,
    SymmetryRegularizationLoss,
    description_bias_penalty,
)
from training.choice_losses import LabelSmoothedFocalLoss
from training.loss import JevMultiTaskLoss, TypeLosses
from training.noul_losses import AsymmetricBCELoss, AsymmetricLoss
from training.score_losses import EarthMoverDistanceLoss, RankedProbabilityScoreLoss
from training.type_keys import resolve_question_type_key


class DummyConfig:
    """テスト用モックバックボーン設定。"""

    def __init__(self, hidden_size: int = 32) -> None:
        """設定を初期化する。

        Args:
            hidden_size (int): 隠れ層次元数。
        """
        self.hidden_size = hidden_size


class DummyBackboneOutputs:
    """テスト用モックバックボーン出力。"""

    def __init__(self, last_hidden_state: torch.Tensor) -> None:
        """出力を初期化する。

        Args:
            last_hidden_state (torch.Tensor): 隠れ状態テンソル。
        """
        self.last_hidden_state = last_hidden_state


class DummyBackbone(nn.Module):
    """テスト用モックバックボーン。"""

    def __init__(self, hidden_size: int = 32) -> None:
        """バックボーンを初期化する。

        Args:
            hidden_size (int): 隠れ層次元数。
        """
        super().__init__()
        self.config = DummyConfig(hidden_size=hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> DummyBackboneOutputs:
        """フォワードパスを実行する。

        Args:
            input_ids (torch.Tensor): 入力ID列。
            attention_mask (torch.Tensor): アテンションマスク。

        Returns:
            DummyBackboneOutputs: 隠れ状態を保持するモックオブジェクト。
        """
        batch_size, seq_len = input_ids.shape
        x = torch.zeros(
            (batch_size, seq_len, self.config.hidden_size),
            dtype=torch.float32,
            device=input_ids.device,
        )
        return DummyBackboneOutputs(last_hidden_state=self.proj(x))


def test_choice_label_smoothed_focal_loss_defaults_to_plain_cross_entropy() -> None:
    """`label_smoothing` を省略した場合、平滑化の無い通常の CE と一致することを確かめる。

    3 候補、ロジット [2, 1, 0]、正解が先頭のとき、損失は -log(softmax)[0] = 0.407606。
    """
    loss_fn = LabelSmoothedFocalLoss()
    assert loss_fn.label_smoothing == 0.0

    logits = torch.tensor([[2.0, 1.0, 0.0]], dtype=torch.float32)
    label = torch.tensor([0], dtype=torch.long)
    expected = -math.log(math.exp(2.0) / (math.exp(2.0) + math.exp(1.0) + 1.0))
    assert loss_fn(logits, label).item() == pytest.approx(expected, abs=1e-6)


def test_jev_multitask_loss_choice_label_smoothing_defaults_to_zero() -> None:
    """`label_smoothing` を省略した場合、Choice の損失が平滑化の無い CE になることを確かめる。"""
    choice_loss_fn = JevMultiTaskLoss().choice_loss_fn
    assert isinstance(choice_loss_fn, LabelSmoothedFocalLoss)
    assert choice_loss_fn.label_smoothing == 0.0


def test_jev_multitask_loss_choice_label_smoothing_is_passed_through() -> None:
    """明示した `label_smoothing` が、Choice の損失に届くことを確かめる。"""
    choice_loss_fn = JevMultiTaskLoss(label_smoothing=0.01).choice_loss_fn
    assert isinstance(choice_loss_fn, LabelSmoothedFocalLoss)
    assert choice_loss_fn.label_smoothing == 0.01


def test_choice_label_smoothed_focal_loss() -> None:
    """Choice 型の動的ラベル平滑化および Focal Loss 変調の検証。"""
    # 3クラス分類のテスト
    loss_fn_ce = LabelSmoothedFocalLoss(label_smoothing=0.0, focal_gamma=0.0)
    loss_fn_ls = LabelSmoothedFocalLoss(label_smoothing=0.1, focal_gamma=0.0)
    loss_fn_focal = LabelSmoothedFocalLoss(label_smoothing=0.0, focal_gamma=2.0)

    logits = torch.tensor([[5.0, 1.0, 0.0]], dtype=torch.float32, requires_grad=True)
    label = torch.tensor([0], dtype=torch.long)

    loss_ce = loss_fn_ce(logits, label)
    loss_ls = loss_fn_ls(logits, label)
    loss_focal = loss_fn_focal(logits, label)

    # 容易な正解予測において、平滑化損失は過信ペナルティにより通常の CE より大きくなる
    assert loss_ls > loss_ce, (
        f"平滑化損失 ({loss_ls.item()}) は純粋な CE ({loss_ce.item()}) より大きくなるべきです。"
    )

    # 高確率で正解しているため、Focal Loss は変調係数 (1 - p)^2 により損失が大幅に抑制される
    assert loss_focal < loss_ce, (
        f"Focal 損失 ({loss_focal.item()}) は通常の CE ({loss_ce.item()}) より小さくなるべきです。"
    )

    # backward の健全性
    loss_ls.backward()
    assert logits.grad is not None
    assert not torch.isnan(logits.grad).any()


def test_score_emd_loss_monotonicity() -> None:
    """Score 型 EMD 損失における順序幾何学の単調性検証 (最重要)。

    正解がスコア 2 のとき、予測が 1 の損失よりも 0 の損失の方が厳密に大きくなることを検証する。
    """
    loss_fn = EarthMoverDistanceLoss(power=2)
    label = torch.tensor([2], dtype=torch.long)

    # 5段階評価 (0, 1, 2, 3, 4)
    # 候補ごとのロジット分布を定義
    # 1. 完璧な正解予測 (スコア 2 に集中)
    logits_exact = torch.tensor([-5.0, -5.0, 10.0, -5.0, -5.0], dtype=torch.float32)
    # 2. 隣接した誤答 (スコア 1 に集中)
    logits_near = torch.tensor([-5.0, 10.0, -5.0, -5.0, -5.0], dtype=torch.float32)
    # 3. 離れた誤答 (スコア 0 に集中)
    logits_far = torch.tensor([10.0, -5.0, -5.0, -5.0, -5.0], dtype=torch.float32)

    loss_exact = loss_fn(logits_exact, label)
    loss_near = loss_fn(logits_near, label)
    loss_far = loss_fn(logits_far, label)

    # 厳密な単調性検証: loss_exact < loss_near < loss_far
    assert loss_exact < loss_near, (
        f"完全正解の損失 ({loss_exact.item()}) は隣接誤答 ({loss_near.item()}) より小さくなければなりません。"
    )
    assert loss_near < loss_far, (
        f"隣接誤答の損失 ({loss_near.item()}) は正反対の誤答 ({loss_far.item()}) より小さくなければなりません。"
    )

    # Smooth L1 (power=1) でも同様に単調性が保たれることの確認
    loss_fn_l1 = EarthMoverDistanceLoss(power=1)
    loss_near_l1 = loss_fn_l1(logits_near, label)
    loss_far_l1 = loss_fn_l1(logits_far, label)
    assert loss_near_l1 < loss_far_l1, (
        "Power=1 においても順序幾何学の単調性が成立していません。"
    )


def test_noul_asymmetric_bce_loss() -> None:
    """Noul 型二値クロスエントロピーの正解整合性および pos_weight の検証。

    formatter.py の規約: index 0 が True, index 1 が False。
    """
    loss_fn_symmetric = AsymmetricBCELoss(pos_weight=1.0)
    loss_fn_weighted = AsymmetricBCELoss(pos_weight=3.0)

    # ロジット: [z_true, z_false] = [3.0, -1.0] (True 判定)
    logits_true_pred = torch.tensor([3.0, -1.0], dtype=torch.float32)
    # ロジット: [z_true, z_false] = [-1.0, 3.0] (False 判定)
    logits_false_pred = torch.tensor([-1.0, 3.0], dtype=torch.float32)

    label_true = torch.tensor([0], dtype=torch.long)
    label_false = torch.tensor([1], dtype=torch.long)

    # 正しい判定時の損失は小さく、誤答時の損失は大きい (True 判定)
    loss_correct = loss_fn_symmetric(logits_true_pred, label_true)
    loss_wrong = loss_fn_symmetric(logits_false_pred, label_true)
    assert loss_correct < loss_wrong, (
        "True 予測時の正解損失が誤答損失を上回っています。"
    )

    # False 判定時も同様に正解時の損失が誤答時より小さいことの検証
    loss_false_correct = loss_fn_symmetric(logits_false_pred, label_false)
    loss_false_wrong = loss_fn_symmetric(logits_true_pred, label_false)
    assert loss_false_correct < loss_false_wrong, (
        "False 予測時の正解損失が誤答損失を上回っています。"
    )

    # pos_weight=3.0 の場合、正例 (True) の見逃しに対するペナルティが3倍に増幅されることの検証
    loss_wrong_weighted = loss_fn_weighted(logits_false_pred, label_true)
    assert loss_wrong_weighted > loss_wrong * 2.0, (
        f"重み付き損失 ({loss_wrong_weighted.item()}) は通常損失 ({loss_wrong.item()}) よりも十分に大きくなるべきです。"
    )


def test_infonce_contrastive_loss() -> None:
    """InfoNCE 対照損失の幾何学的分離性能の検証。"""
    loss_fn = InfoNCEContrastiveLoss(temperature=0.1)

    # 文脈ベクトル
    state_repr = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)

    # 候補ベクトル: 候補0は state に極めて類似、候補1は直交、候補2は逆方向
    option_repr_aligned = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    label = torch.tensor([0], dtype=torch.long)
    loss_good = loss_fn(state_repr, option_repr_aligned, label)

    # 正解が候補2 (逆方向) の場合、対照損失は非常に大きくなる
    label_bad = torch.tensor([2], dtype=torch.long)
    loss_bad = loss_fn(state_repr, option_repr_aligned, label_bad)

    assert loss_good < loss_bad, (
        f"アラインした正解候補の対照損失 ({loss_good.item()}) は逆方向候補 ({loss_bad.item()}) より小さくなければなりません。"
    )


def test_padding_immunity() -> None:
    """パディングスロットのロジット値が損失値に一切影響を与えないことの検証 (完全遮断)。"""
    multitask_loss = JevMultiTaskLoss(
        label_smoothing=0.05,
        score_loss_power=2,
        noul_pos_weight=1.0,
    )

    # バッチサイズ 3: Choice (3択), Score (4段階), Noul (2択)
    # 最大候補数 6 でパディング
    op_mask = torch.tensor(
        [
            [True, True, True, False, False, False],
            [True, True, True, True, False, False],
            [True, True, False, False, False, False],
        ],
        dtype=torch.bool,
    )
    labels = torch.tensor([1, 2, 0], dtype=torch.long)
    question_types = [
        QuestionType.CHOICE.value,
        QuestionType.SCORE.value,
        QuestionType.NOUL.value,
    ]

    # 基準ロジット
    logits_base = torch.tensor(
        [
            [1.0, 2.0, 0.5, -100.0, -100.0, -100.0],
            [0.5, 1.0, 3.0, 0.2, -100.0, -100.0],
            [2.5, -0.5, -100.0, -100.0, -100.0, -100.0],
        ],
        dtype=torch.float32,
    )

    # パディングスロットに極端な正の値 (+999.0) や負の値 (-9999.0) を代入した汚染テンソル
    logits_polluted = logits_base.clone()
    logits_polluted[0, 3:] = 999.0
    logits_polluted[1, 4:] = -9999.0
    logits_polluted[2, 2:] = 1234.0

    loss_base, dict_base = multitask_loss(
        logits_base, labels, op_mask, question_types=question_types, return_dict=True
    )
    loss_polluted, dict_polluted = multitask_loss(
        logits_polluted,
        labels,
        op_mask,
        question_types=question_types,
        return_dict=True,
    )

    assert torch.isclose(loss_base, loss_polluted, atol=1e-5), (
        f"パディング汚染により総損失が変化しました: base={loss_base.item()}, polluted={loss_polluted.item()}。"
    )

    # 各タスク別損失も完全に一致することの確認
    for key in ["loss_choice", "loss_score", "loss_noul"]:
        assert pytest.approx(dict_base[key], abs=1e-5) == dict_polluted[key], (
            f"タスク別損失 {key} がパディング汚染の影響を受けています。"
        )


def test_heterogeneous_batch_multitask_backward() -> None:
    """異種タスク混在バッチにおける逆伝播と勾配の健全性検証。"""
    multitask_loss = JevMultiTaskLoss(
        label_smoothing=0.05,
        score_loss_power=2,
        noul_pos_weight=1.2,
        contrastive_weight=0.1,
    )

    logits = torch.randn((3, 5), dtype=torch.float32, requires_grad=True)
    labels = torch.tensor([0, 1, 0], dtype=torch.long)
    op_mask = torch.tensor(
        [
            [True, True, True, False, False],
            [True, True, True, True, False],
            [True, True, False, False, False],
        ],
        dtype=torch.bool,
    )
    question_types = ["choice", "score", "noul"]

    state_repr = torch.randn((3, 16), dtype=torch.float32, requires_grad=True)
    option_repr = torch.randn((3, 5, 16), dtype=torch.float32, requires_grad=True)

    loss, loss_dict = multitask_loss(
        logits=logits,
        labels=labels,
        op_mask=op_mask,
        question_types=question_types,
        state_repr=state_repr,
        option_repr=option_repr,
        return_dict=True,
    )

    assert loss_dict["loss_choice"] > 0.0
    assert loss_dict["loss_score"] > 0.0
    assert loss_dict["loss_noul"] > 0.0
    assert loss_dict["loss_contrast"] > 0.0

    loss.backward()

    # 勾配が正常に逆伝播し、NaN や Inf がないことの確認
    assert logits.grad is not None
    assert not torch.isnan(logits.grad).any()
    assert not torch.isinf(logits.grad).any()

    # パディングスロットの勾配は厳密に 0.0 であること (勾配漏洩の防止)
    assert (logits.grad[0, 3:] == 0.0).all()
    assert (logits.grad[1, 4:] == 0.0).all()
    assert (logits.grad[2, 2:] == 0.0).all()


def test_missing_task_batch_zero_division_guard() -> None:
    """バッチ内に特定のタスクしか含まれない場合のゼロ除算ガード検証。"""
    multitask_loss = JevMultiTaskLoss(
        choice_weight=1.0,
        score_weight=1.0,
        noul_weight=1.0,
    )

    # Choice のみを含むバッチ
    logits = torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=torch.float32)
    labels = torch.tensor([1, 0], dtype=torch.long)
    op_mask = torch.tensor([[True, True], [True, True]], dtype=torch.bool)
    question_types = ["choice", "choice"]

    loss, loss_dict = multitask_loss(
        logits=logits,
        labels=labels,
        op_mask=op_mask,
        question_types=question_types,
        return_dict=True,
    )

    assert not torch.isnan(loss)
    assert loss_dict["loss_score"] == 0.0
    assert loss_dict["loss_noul"] == 0.0
    assert loss_dict["loss_choice"] > 0.0


def test_jev_decision_model_features_return() -> None:
    """JevDecisionModel.forward における return_features の動作検証。"""
    backbone = DummyBackbone(hidden_size=16)
    model = JevDecisionModel(backbone=backbone, mlp_hidden_size=16)

    input_ids = torch.randint(0, 100, (2, 8), dtype=torch.long)
    attention_mask = torch.ones((2, 8), dtype=torch.long)
    op_indices = torch.tensor([[1, 3, 5], [2, 4, 6]], dtype=torch.long)

    # 1. 通常呼び出し (logits のみ)
    logits = model(input_ids, attention_mask, op_indices, "choice")
    assert isinstance(logits, torch.Tensor)
    assert logits.shape == (2, 3)

    # 2. return_features=True 呼び出し
    outputs = model(
        input_ids, attention_mask, op_indices, "choice", return_features=True
    )
    assert isinstance(outputs, tuple)
    assert len(outputs) == 3
    logits_feat, state_repr, option_vectors = outputs

    assert logits_feat.shape == (2, 3)
    assert state_repr.shape == (2, 16)
    assert option_vectors.shape == (2, 3, 16)


def test_ranked_probability_score_loss() -> None:
    """RankedProbabilityScoreLoss (RPS) の順序距離単調性および計算整合性を検証する。"""
    loss_fn = RankedProbabilityScoreLoss()
    label = torch.tensor([2], dtype=torch.long)

    # 5段階評価: 完全一致、隣接誤答、遠隔誤答
    logits_exact = torch.tensor([-5.0, -5.0, 10.0, -5.0, -5.0], dtype=torch.float32)
    logits_near = torch.tensor([-5.0, 10.0, -5.0, -5.0, -5.0], dtype=torch.float32)
    logits_far = torch.tensor([10.0, -5.0, -5.0, -5.0, -5.0], dtype=torch.float32)

    loss_exact = loss_fn(logits_exact, label)
    loss_near = loss_fn(logits_near, label)
    loss_far = loss_fn(logits_far, label)

    # 厳密な単調性: loss_exact < loss_near < loss_far
    assert loss_exact < loss_near < loss_far

    # 確率入力 (is_probs=True) のテスト
    probs_exact = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32)
    loss_prob_exact = loss_fn(probs_exact, label, is_probs=True)
    assert torch.isclose(loss_prob_exact, torch.tensor(0.0), atol=1e-6)


def test_asymmetric_loss_hard_thresholding() -> None:
    """AsymmetricLoss (ASL) における容易な負例ハードマージン切り捨ての検証。"""
    loss_fn = AsymmetricLoss(gamma_neg=4.0, gamma_pos=1.0, clip_margin=0.05, eps=1e-8)

    label_negative = torch.tensor([1], dtype=torch.long)  # 負例 (False: target=0.0)

    # 容易な負例: delta_z = -10.0 -> p = sigmoid(-10) ≈ 4.5e-5 < clip_margin (0.05)
    # p_m = clamp(p - 0.05, min=0.0) = 0.0 となり、負例損失が完全に 0 になるはず
    logits_easy_neg = torch.tensor([[-10.0, 0.0]], dtype=torch.float32)
    loss_easy_neg = loss_fn(logits_easy_neg, label_negative)
    assert torch.isclose(loss_easy_neg, torch.tensor(0.0), atol=1e-6)

    # 境界付近の負例: delta_z = 0.0 -> p = 0.5 > 0.05 -> 損失が発生する
    logits_hard_neg = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
    loss_hard_neg = loss_fn(logits_hard_neg, label_negative)
    assert loss_hard_neg > 0.0

    # 正例 (True: target=1.0) の損失
    label_positive = torch.tensor([0], dtype=torch.long)
    loss_pos = loss_fn(logits_hard_neg, label_positive)
    assert loss_pos > 0.0


def test_symmetry_regularization_loss() -> None:
    """SymmetryRegularizationLoss における置換不変性 KL 損失の計算整合性を検証する。"""
    loss_fn = SymmetryRegularizationLoss()

    orig_logits = torch.tensor([[2.0, 1.0, 0.0]], dtype=torch.float32)
    perm_indices = torch.tensor([[2, 0, 1]], dtype=torch.long)
    op_mask = torch.tensor([[True, True, True]], dtype=torch.bool)

    # 完全に置換同変なロジットの場合、KL 損失は 0.0
    perm_logits_ideal = torch.tensor([[0.0, 2.0, 1.0]], dtype=torch.float32)
    loss_zero = loss_fn(orig_logits, perm_logits_ideal, perm_indices, op_mask)
    assert torch.isclose(loss_zero, torch.tensor(0.0), atol=1e-5)

    # 偏りのあるロジットの場合、KL 損失は正値
    perm_logits_biased = torch.tensor([[2.0, 1.0, 0.0]], dtype=torch.float32)
    loss_biased = loss_fn(orig_logits, perm_logits_biased, perm_indices, op_mask)
    assert loss_biased > 0.0


def test_jev_multitask_loss_with_insent() -> None:
    """JevMultiTaskLoss に InSeNT 対照損失を統合した場合の複合損失計算を検証する。"""
    loss_fn = JevMultiTaskLoss(
        choice_weight=1.0,
        insent_weight=0.15,
        insent_temperature=0.05,
        insent_lambda_seq=0.2,
    )

    batch_size = 2
    max_options = 3
    num_chunks = 4
    hidden_size = 16

    logits = torch.randn(batch_size, max_options)
    labels = torch.tensor([0, 1], dtype=torch.long)
    op_mask = torch.ones(batch_size, max_options, dtype=torch.bool)

    query_embeddings = torch.randn(batch_size, hidden_size)
    chunk_embeddings = torch.randn(batch_size, num_chunks, hidden_size)
    target_chunk_indices = torch.tensor([1, 2], dtype=torch.long)
    chunk_mask = torch.ones(batch_size, num_chunks, dtype=torch.bool)

    # 質問表現未指定時は ValueError が発生することの検証 (ガード動作)
    with pytest.raises(ValueError, match="質問側の表現"):
        loss_fn(
            logits=logits,
            labels=labels,
            op_mask=op_mask,
            chunk_embeddings=chunk_embeddings,
            target_chunk_indices=target_chunk_indices,
            chunk_mask=chunk_mask,
        )

    # query_embeddings を指定して正常計算。
    total_loss, loss_dict = loss_fn(
        logits=logits,
        labels=labels,
        op_mask=op_mask,
        query_embeddings=query_embeddings,
        chunk_embeddings=chunk_embeddings,
        target_chunk_indices=target_chunk_indices,
        chunk_mask=chunk_mask,
        return_dict=True,
    )

    assert total_loss.item() > 0.0
    assert "loss_choice" in loss_dict
    assert "loss_insent" in loss_dict
    assert loss_dict["loss_insent"] > 0.0
    # InSeNT 損失が 0.15 倍されて加算されていることを確認
    assert torch.isclose(
        total_loss,
        torch.tensor(loss_dict["loss_choice"] + 0.15 * loss_dict["loss_insent"]),
        atol=1e-4,
    )


def _compute_single_type_loss(
    loss_fn: JevMultiTaskLoss,
    logits: torch.Tensor,
    labels: torch.Tensor,
    op_mask: torch.Tensor,
    question_type: QuestionType,
) -> torch.Tensor:
    """全サンプルを同じ型として複合損失を計算する。

    Args:
        loss_fn (JevMultiTaskLoss): 対象の複合損失。
        logits (torch.Tensor): ロジット `[batch_size, num_options]`。
        labels (torch.Tensor): 正解インデックス `[batch_size]`。
        op_mask (torch.Tensor): 有効候補マスク `[batch_size, num_options]`。
        question_type (QuestionType): 全サンプルに与える質問の型。

    Returns:
        torch.Tensor: スカラー損失。
    """
    loss = loss_fn(
        logits=logits,
        labels=labels,
        op_mask=op_mask,
        question_types=[question_type] * logits.size(0),
    )
    assert isinstance(loss, torch.Tensor)
    return loss


@pytest.mark.parametrize(
    ("logits", "label", "expected"),
    [
        # 同点なら真と偽のどちらが正解でも ln 2。
        ([0.0, 0.0], 0, 0.6931471805599453),
        ([0.0, 0.0], 1, 0.6931471805599453),
        # 差が ln 3 なら p(真) = 0.75。正解が真なら -ln 0.75、偽なら -ln 0.25。
        ([1.0986122886681098, 0.0], 0, 0.2876820724517809),
        ([1.0986122886681098, 0.0], 1, 1.3862943611198906),
        # 損失は差だけで決まり、両方に同じ値を足しても変わらない。
        ([6.0986122886681098, 5.0], 0, 0.2876820724517809),
        # 極端な差でも有限で、正解なら 0、誤りなら差の大きさに近づく。
        ([50.0, -50.0], 0, 0.0),
        ([50.0, -50.0], 1, 100.0),
    ],
    ids=[
        "tie_true",
        "tie_false",
        "true_by_ln3_label_true",
        "true_by_ln3_label_false",
        "shift_invariant",
        "extreme_correct",
        "extreme_wrong",
    ],
)
def test_jev_multitask_loss_noul_default_is_two_option_cross_entropy(
    logits: list[float], label: int, expected: float
) -> None:
    """既定の Noul の損失が、2 候補の softmax の CE (= σ(z_真 − z_偽) の BCE) であることを確かめる。"""
    loss_fn = JevMultiTaskLoss()
    loss = _compute_single_type_loss(
        loss_fn,
        torch.tensor([logits], dtype=torch.float64),
        torch.tensor([label], dtype=torch.long),
        torch.ones(1, 2, dtype=torch.bool),
        QuestionType.NOUL,
    )
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(expected, abs=1e-6), (
        f"Noul の損失が 2 候補の CE と一致しません: {loss.item()} != {expected}。"
    )


def test_jev_multitask_loss_noul_default_ignores_padding_and_mixed_types() -> None:
    """型が混ざり候補数の違うバッチでも、Noul の損失がパディングによらず 2 候補の CE になることを確かめる。

    差が ln 3 で正解が偽なら -ln 0.25 = 2 ln 2。Choice の行が別にあっても `loss_noul` は変わらない。
    """
    loss_fn = JevMultiTaskLoss()
    logits = torch.tensor(
        [
            [1.0986122886681098, 0.0, 999.0, -999.0],
            [0.0, 1.0, 2.0, 3.0],
        ],
        dtype=torch.float64,
    )
    op_mask = torch.tensor(
        [[True, True, False, False], [True, True, True, True]], dtype=torch.bool
    )
    result = loss_fn(
        logits=logits,
        labels=torch.tensor([1, 0], dtype=torch.long),
        op_mask=op_mask,
        question_types=[QuestionType.NOUL, QuestionType.CHOICE],
        return_dict=True,
    )
    assert isinstance(result, tuple)
    _, loss_dict = result
    assert loss_dict["loss_noul"] == pytest.approx(1.3862943611198906, abs=1e-6)


@pytest.mark.parametrize(
    ("label", "expected"),
    [(0, 3.0 * 0.6931471805599453), (1, 0.6931471805599453)],
    ids=["true_label_weighted", "false_label_unweighted"],
)
def test_jev_multitask_loss_noul_pos_weight_scales_true_label_only(
    label: int, expected: float
) -> None:
    """`noul_pos_weight` が、正解が真のサンプルの損失だけを定数倍することを確かめる。

    同点なら CE は ln 2 で、`noul_pos_weight=3.0` では真の正解だけが 3 ln 2 になる。
    """
    loss = _compute_single_type_loss(
        JevMultiTaskLoss(noul_pos_weight=3.0),
        torch.zeros(1, 2, dtype=torch.float64),
        torch.tensor([label], dtype=torch.long),
        torch.ones(1, 2, dtype=torch.bool),
        QuestionType.NOUL,
    )
    assert loss.item() == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    ("num_true", "num_false"),
    [(1, 1), (3, 1), (1, 4)],
    ids=["ratio_1_1", "ratio_3_1", "ratio_1_4"],
)
def test_jev_multitask_loss_noul_default_optimum_is_empirical_ratio(
    num_true: int, num_false: int
) -> None:
    """既定の Noul の損失が、真の比率をそのまま確率とする点で最小になることを確かめる。

    全サンプルで同じロジット差 d を出すとき、適正な損失なら最適点は σ(d) = 真の比率である。
    ASL はこの点で勾配が 0 にならず、確率が偏る (真の比率 0.5 で最適出力が 0.6385)。
    """
    loss_fn = JevMultiTaskLoss()
    num_samples = num_true + num_false
    true_ratio = num_true / num_samples
    optimal_delta = torch.logit(torch.tensor(true_ratio, dtype=torch.float64))

    delta = optimal_delta.clone().requires_grad_(True)
    logits = torch.stack([delta, torch.zeros((), dtype=torch.float64)]).expand(
        num_samples, 2
    )
    labels = torch.tensor([0] * num_true + [1] * num_false, dtype=torch.long)
    loss = _compute_single_type_loss(
        loss_fn,
        logits,
        labels,
        torch.ones(num_samples, 2, dtype=torch.bool),
        QuestionType.NOUL,
    )
    loss.backward()

    assert delta.grad is not None
    assert delta.grad.item() == pytest.approx(0.0, abs=1e-9), (
        f"真の比率 {true_ratio} の点で勾配が 0 になりません: {delta.grad.item()}。"
    )


@pytest.mark.parametrize("noul_loss_type", ["bce", "asl"], ids=["bce", "asl"])
@pytest.mark.parametrize(
    "num_valid", [1, 3], ids=["one_valid_option", "three_valid_options"]
)
def test_jev_multitask_loss_noul_rejects_non_binary_options(
    noul_loss_type: str, num_valid: int
) -> None:
    """有効候補が 2 でない Noul のサンプルは、損失の計算で `ValueError` になることを確かめる。"""
    loss_fn = JevMultiTaskLoss(noul_loss_type=noul_loss_type)
    op_mask = torch.zeros(2, 4, dtype=torch.bool)
    op_mask[0, :2] = True
    op_mask[1, :num_valid] = True
    with pytest.raises(ValueError, match="Noul"):
        loss_fn(
            logits=torch.zeros(2, 4),
            labels=torch.tensor([0, 0], dtype=torch.long),
            op_mask=op_mask,
            question_types=[QuestionType.NOUL, QuestionType.NOUL],
        )


@pytest.mark.parametrize("noul_loss_type", ["bce", "asl"], ids=["bce", "asl"])
def test_jev_multitask_loss_noul_skips_rows_without_valid_options(
    noul_loss_type: str,
) -> None:
    """有効候補が 0 の Noul の行は、例外にならず損失から除かれることを確かめる。

    有効な 1 行 (同点、正解は真) だけの損失と一致する。
    """
    loss_fn = JevMultiTaskLoss(noul_loss_type=noul_loss_type)
    op_mask = torch.tensor([[True, True], [False, False]], dtype=torch.bool)
    loss = _compute_single_type_loss(
        loss_fn,
        torch.tensor([[0.0, 0.0], [5.0, -5.0]], dtype=torch.float64),
        torch.tensor([0, 1], dtype=torch.long),
        op_mask,
        QuestionType.NOUL,
    )
    expected = _compute_single_type_loss(
        loss_fn,
        torch.zeros(1, 2, dtype=torch.float64),
        torch.tensor([0], dtype=torch.long),
        torch.ones(1, 2, dtype=torch.bool),
        QuestionType.NOUL,
    )
    assert loss.item() == pytest.approx(expected.item(), abs=1e-9)


def test_jev_multitask_loss_noul_asl_remains_selectable() -> None:
    """`noul_loss_type="asl"` を指定すれば、Noul に ASL を使えることを確かめる。"""
    logits = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    labels = torch.tensor([1], dtype=torch.long)
    op_mask = torch.ones(1, 2, dtype=torch.bool)

    loss_asl = _compute_single_type_loss(
        JevMultiTaskLoss(noul_loss_type="asl"),
        logits,
        labels,
        op_mask,
        QuestionType.NOUL,
    )
    expected = AsymmetricLoss()(logits, labels)
    assert loss_asl.item() == pytest.approx(expected.item(), abs=1e-9)


def _expected_smoothed_noul_loss(
    delta: float, target: float, pos_weight: float = 1.0
) -> float:
    """真のターゲット確率 `target` に対する Noul の BCE を、定義の式で求める。

    $-(\\beta t \\ln \\sigma(d) + (1 - t) \\ln (1 - \\sigma(d)))$ を、数値安定な softplus の形で計算する。
    """
    softplus_neg = math.log1p(math.exp(-delta))
    softplus_pos = math.log1p(math.exp(delta))
    return pos_weight * target * softplus_neg + (1.0 - target) * softplus_pos


@pytest.mark.parametrize(
    ("label", "smoothing", "delta", "expected"),
    [
        # 正解が真: 目標は 1 - ε/2。ε=0.2、Δz=2 では 0.9 * softplus(-2) + 0.1 * softplus(2)。
        (0, 0.2, 2.0, 0.326928),
        # 正解が偽: 目標は ε/2。上の鏡像で、Δz の符号を逆にすると同じ値になる。
        (1, 0.2, -2.0, 0.326928),
        # 平滑化 0 は、平滑化の無い BCE (softplus(-2)) と一致する。
        (0, 0.0, 2.0, 0.126928),
        # 同点では、平滑化の有無によらず ln 2 になる。
        (0, 0.4, 0.0, 0.693147),
    ],
    ids=["true_label", "false_label", "zero_smoothing", "tie_is_ln2"],
)
def test_noul_asymmetric_bce_loss_label_smoothing_matches_hand_calculation(
    label: int, smoothing: float, delta: float, expected: float
) -> None:
    """Noul の BCE のラベル平滑化が、真の目標を 1 - ε/2 (偽なら ε/2) にすることを確かめる。

    手計算の値 (小数 6 桁) と、定義の式の両方で比べる。
    """
    loss_fn = AsymmetricBCELoss(label_smoothing=smoothing)
    logits = torch.tensor([delta, 0.0], dtype=torch.float64)
    loss = loss_fn(logits, torch.tensor([label], dtype=torch.long))

    assert loss.item() == pytest.approx(expected, abs=1e-6)
    target = 1.0 - smoothing / 2.0 if label == 0 else smoothing / 2.0
    assert loss.item() == pytest.approx(
        _expected_smoothed_noul_loss(delta, target), abs=1e-9
    )


@pytest.mark.parametrize("label", [0, 1], ids=["true_label", "false_label"])
@pytest.mark.parametrize("smoothing", [0.01, 0.05, 0.3], ids=["e001", "e005", "e03"])
def test_noul_asymmetric_bce_loss_label_smoothing_equals_two_option_choice_loss(
    label: int, smoothing: float
) -> None:
    """Noul の平滑化が、2 候補の Choice の平滑化 CE (同じ ε) と一致することを確かめる。

    Choice は ε を候補数 K で割って配るため、K=2 では目標が 1 - ε/2 と ε/2 になる。
    """
    logits = torch.tensor([1.3, -0.4], dtype=torch.float64)
    label_tensor = torch.tensor([label], dtype=torch.long)

    noul = AsymmetricBCELoss(label_smoothing=smoothing)(logits, label_tensor)
    choice = LabelSmoothedFocalLoss(label_smoothing=smoothing)(logits, label_tensor)

    assert noul.item() == pytest.approx(choice.item(), abs=1e-9)


def test_noul_asymmetric_bce_loss_label_smoothing_combines_with_pos_weight() -> None:
    """`pos_weight` が、平滑化した目標の「真」の項にだけかかることを確かめる。

    ε=0.2、Δz=2、正解が真、β=3 では 3 * 0.9 * softplus(-2) + 0.1 * softplus(2)。
    """
    loss_fn = AsymmetricBCELoss(pos_weight=3.0, label_smoothing=0.2)
    loss = loss_fn(
        torch.tensor([2.0, 0.0], dtype=torch.float64),
        torch.tensor([0], dtype=torch.long),
    )
    assert loss.item() == pytest.approx(0.5553984, abs=1e-6)


@pytest.mark.parametrize(
    "smoothing", [-0.1, 1.0, 1.5], ids=["negative", "one", "above_one"]
)
def test_noul_asymmetric_bce_loss_rejects_invalid_label_smoothing(
    smoothing: float,
) -> None:
    """範囲 [0, 1) の外のラベル平滑化係数は、`ValueError` になることを確かめる。"""
    with pytest.raises(ValueError, match="label_smoothing"):
        AsymmetricBCELoss(label_smoothing=smoothing)


@pytest.mark.parametrize(
    ("num_true", "num_false", "smoothing"),
    [(1, 1, 0.1), (3, 1, 0.1), (1, 4, 0.2)],
    ids=["ratio_1_1", "ratio_3_1", "ratio_1_4"],
)
def test_jev_multitask_loss_noul_smoothed_optimum_is_shrunk_ratio(
    num_true: int, num_false: int, smoothing: float
) -> None:
    """平滑化した Noul の損失が、真の比率を ε/2 だけ 0.5 に寄せた点で最小になることを確かめる。

    全サンプルで同じロジット差 d を出すとき、最適点は σ(d) = r (1 - ε) + ε/2 (r は真の比率) である。
    """
    loss_fn = JevMultiTaskLoss(noul_label_smoothing=smoothing)
    num_samples = num_true + num_false
    true_ratio = num_true / num_samples
    optimal_prob = true_ratio * (1.0 - smoothing) + smoothing / 2.0
    optimal_delta = torch.logit(torch.tensor(optimal_prob, dtype=torch.float64))

    delta = optimal_delta.clone().requires_grad_(True)
    logits = torch.stack([delta, torch.zeros((), dtype=torch.float64)]).expand(
        num_samples, 2
    )
    labels = torch.tensor([0] * num_true + [1] * num_false, dtype=torch.long)
    loss = _compute_single_type_loss(
        loss_fn,
        logits,
        labels,
        torch.ones(num_samples, 2, dtype=torch.bool),
        QuestionType.NOUL,
    )
    loss.backward()

    assert delta.grad is not None
    assert delta.grad.item() == pytest.approx(0.0, abs=1e-9), (
        f"最適点 {optimal_prob} で勾配が 0 になりません: {delta.grad.item()}。"
    )


def test_jev_multitask_loss_rejects_invalid_noul_label_smoothing() -> None:
    """範囲外の `noul_label_smoothing` は、複合損失の初期化で `ValueError` になることを確かめる。"""
    with pytest.raises(ValueError, match="label_smoothing"):
        JevMultiTaskLoss(noul_label_smoothing=1.0)


def test_jev_multitask_loss_noul_label_smoothing_defaults_to_zero() -> None:
    """`noul_label_smoothing` を省略した場合、Noul の損失が平滑化の無い BCE になることを確かめる。"""
    noul_loss_fn = JevMultiTaskLoss().noul_loss_fn
    assert isinstance(noul_loss_fn, AsymmetricBCELoss)
    assert noul_loss_fn.label_smoothing == 0.0


def test_jev_multitask_loss_noul_label_smoothing_reaches_noul_loss() -> None:
    """`noul_label_smoothing` が、複合損失の Noul の値に届くことを確かめる。

    ε=0.2、Δz=2、正解が真なら 0.326928。平滑化の無い値 (0.126928) とは区別できる。
    """
    loss = _compute_single_type_loss(
        JevMultiTaskLoss(noul_label_smoothing=0.2),
        torch.tensor([[2.0, 0.0]], dtype=torch.float64),
        torch.tensor([0], dtype=torch.long),
        torch.ones(1, 2, dtype=torch.bool),
        QuestionType.NOUL,
    )
    assert loss.item() == pytest.approx(0.326928, abs=1e-6)


@pytest.mark.parametrize(
    ("noul_loss_type", "expected_class"),
    [
        ("bce", AsymmetricBCELoss),
        ("BCE", AsymmetricBCELoss),
        ("asl", AsymmetricLoss),
        ("ASL", AsymmetricLoss),
    ],
    ids=["bce", "bce_upper", "asl", "asl_upper"],
)
def test_jev_multitask_loss_noul_loss_type_selects_loss_class(
    noul_loss_type: str, expected_class: type[nn.Module]
) -> None:
    """`noul_loss_type` が Noul の損失層の種類を決め、大文字小文字を区別しないことを確かめる。"""
    loss_fn = JevMultiTaskLoss(noul_loss_type=noul_loss_type)
    assert type(loss_fn.noul_loss_fn) is expected_class


@pytest.mark.parametrize("noul_loss_type", ["bse", "focal", ""])
def test_jev_multitask_loss_rejects_unknown_noul_loss_type(
    noul_loss_type: str,
) -> None:
    """未知の `noul_loss_type` は、ASL に黙って置き換えず `ValueError` になることを確かめる。"""
    with pytest.raises(ValueError, match="noul_loss_type"):
        JevMultiTaskLoss(noul_loss_type=noul_loss_type)


@pytest.mark.parametrize(
    ("logits", "num_valid", "label", "expected"),
    [
        # K=2、同点: P = [0.5]、Q = [1]。(0.5)^2 / 1。
        ([0.0, 0.0, 0.0, 0.0, 0.0], 2, 0, 0.25),
        # K=3、同点: P = [1/3, 2/3]。
        # 正解 0 (Q = [1, 1]) と正解 2 (Q = [0, 0]) は (4/9 + 1/9) / 2 = 5/18。
        ([0.0, 0.0, 0.0, 0.0, 0.0], 3, 0, 5.0 / 18.0),
        ([0.0, 0.0, 0.0, 0.0, 0.0], 3, 2, 5.0 / 18.0),
        # 正解 1 (Q = [0, 1]) は (1/9 + 1/9) / 2 = 1/9。
        ([0.0, 0.0, 0.0, 0.0, 0.0], 3, 1, 1.0 / 9.0),
        # K=5、正解 2 に確率が集中すれば 0。
        ([-30.0, -30.0, 30.0, -30.0, -30.0], 5, 2, 0.0),
        # K=5、確率が段階 0 に集中し、正解が 4 なら、P = [1, 1, 1, 1]、Q = [0, 0, 0, 0] で 4 / 4 = 1。
        ([30.0, -30.0, -30.0, -30.0, -30.0], 5, 4, 1.0),
        # K=3 の有効候補の後ろのパディングは、極端な値でも影響しない。
        ([0.0, 0.0, 0.0, 999.0, -999.0], 3, 1, 1.0 / 9.0),
        # K=3、ロジット [1, 2, 0.5]: p = [e, e^2, e^0.5] / (e + e^2 + e^0.5)
        # ≈ [0.2312239, 0.6285317, 0.1402444]、P ≈ [0.2312239, 0.8597556]。
        # 正解 0 は ((1 - P_0)^2 + (1 - P_1)^2) / 2、正解 1 は (P_0^2 + (1 - P_1)^2) / 2、
        # 正解 2 は (P_0^2 + P_1^2) / 2。
        ([1.0, 2.0, 0.5, 0.0, 0.0], 3, 0, 0.3053425912984583),
        ([1.0, 2.0, 0.5, 0.0, 0.0], 3, 1, 0.03656648892060736),
        ([1.0, 2.0, 0.5, 0.0, 0.0], 3, 2, 0.39632210575451876),
        # K=1 は段階の差が無く、損失は 0。
        ([5.0, 0.0, 0.0, 0.0, 0.0], 1, 0, 0.0),
    ],
    ids=[
        "k2_tie",
        "k3_tie_label_low",
        "k3_tie_label_high",
        "k3_tie_label_middle",
        "k5_exact",
        "k5_opposite_extreme",
        "k3_padding_ignored",
        "k3_general_label_low",
        "k3_general_label_middle",
        "k3_general_label_high",
        "k1_single_level",
    ],
)
def test_jev_multitask_loss_score_default_is_normalized_rps(
    logits: list[float], num_valid: int, label: int, expected: float
) -> None:
    """既定の Score の損失が、`[OP]` ごとのロジットの softmax に K−1 で正規化した RPS をかけたものであることを確かめる。"""
    loss_fn = JevMultiTaskLoss()
    op_mask = torch.zeros(1, len(logits), dtype=torch.bool)
    op_mask[0, :num_valid] = True
    loss = _compute_single_type_loss(
        loss_fn,
        torch.tensor([logits], dtype=torch.float64),
        torch.tensor([label], dtype=torch.long),
        op_mask,
        QuestionType.SCORE,
    )
    assert loss.item() == pytest.approx(expected, abs=1e-9), (
        f"Score の損失が正規化 RPS と一致しません: {loss.item()} != {expected}。"
    )


def test_jev_multitask_loss_score_emd_remains_selectable() -> None:
    """`score_loss_type="emd"` を指定すれば、Score に EMD を使えることを確かめる。

    K=3、同点、正解 0 では、EMD (二乗) は K−1 で割らない (4/9 + 1/9 = 5/9)。
    """
    loss = _compute_single_type_loss(
        JevMultiTaskLoss(score_loss_type="emd"),
        torch.zeros(1, 3, dtype=torch.float64),
        torch.tensor([0], dtype=torch.long),
        torch.ones(1, 3, dtype=torch.bool),
        QuestionType.SCORE,
    )
    assert loss.item() == pytest.approx(5.0 / 9.0, abs=1e-9)


@pytest.mark.parametrize(
    ("score_loss_type", "expected_class"),
    [
        ("rps", RankedProbabilityScoreLoss),
        ("RPS", RankedProbabilityScoreLoss),
        ("emd", EarthMoverDistanceLoss),
        ("EMD", EarthMoverDistanceLoss),
    ],
    ids=["rps", "rps_upper", "emd", "emd_upper"],
)
def test_jev_multitask_loss_score_loss_type_selects_loss_class(
    score_loss_type: str, expected_class: type[nn.Module]
) -> None:
    """`score_loss_type` が Score の損失層の種類を決め、大文字小文字を区別しないことを確かめる。"""
    loss_fn = JevMultiTaskLoss(score_loss_type=score_loss_type)
    assert type(loss_fn.score_loss_fn) is expected_class


def test_jev_multitask_loss_score_loss_type_defaults_to_rps() -> None:
    """`score_loss_type` を省略した場合、Score の損失が RPS になることを確かめる。"""
    assert type(JevMultiTaskLoss().score_loss_fn) is RankedProbabilityScoreLoss


@pytest.mark.parametrize("score_loss_type", ["coral", "emdd", ""])
def test_jev_multitask_loss_rejects_unknown_score_loss_type(
    score_loss_type: str,
) -> None:
    """未知の `score_loss_type` は、RPS に黙って置き換えず `ValueError` になることを確かめる。"""
    with pytest.raises(ValueError, match="score_loss_type"):
        JevMultiTaskLoss(score_loss_type=score_loss_type)


def _description_flags(*rows: str) -> torch.Tensor:
    """`"TTFF"` のような文字列の並びから、説明文の有無のテンソルを作る。

    Args:
        *rows (str): サンプルごとの文字列。`T` が説明文あり、`F` が説明文なし。

    Returns:
        torch.Tensor: `[batch_size, num_options]` の bool テンソル。
    """
    return torch.tensor([[char == "T" for char in row] for row in rows])


def test_description_bias_penalty_matches_hand_computed_value() -> None:
    """平均ロジットの差の二乗が、手計算 (ロジット 1, 3 の平均 2、5, 7 の平均 6、差 -4) の 16 になることを確かめる。"""
    logits = torch.tensor([[1.0, 3.0, 5.0, 7.0]], dtype=torch.float64)

    penalty = description_bias_penalty(
        logits, torch.ones(1, 4, dtype=torch.bool), _description_flags("TTFF")
    )

    assert penalty.item() == pytest.approx(16.0, abs=1e-12)


def test_description_bias_penalty_averages_over_eligible_samples() -> None:
    """両方の候補を持つサンプルの二乗差を、サンプル数で平均することを確かめる。

    1 つ目は差 -4 (16)、2 つ目は説明文なしの平均 2、ありの平均 0 で差 -2 (4)。平均は 10。
    """
    logits = torch.tensor(
        [[1.0, 3.0, 5.0, 7.0], [2.0, 0.0, 0.0, 9.0]], dtype=torch.float64
    )
    op_mask = torch.tensor([[True] * 4, [True, True, True, False]])

    penalty = description_bias_penalty(
        logits, op_mask, _description_flags("TTFF", "FTTT")
    )

    assert penalty.item() == pytest.approx(10.0, abs=1e-12)


def test_description_bias_penalty_is_symmetric_in_sign() -> None:
    """説明文の有無を反転しても、二乗のため同じ値になる (両側を罰する) ことを確かめる。"""
    logits = torch.tensor([[1.0, 3.0, 5.0, 7.0]], dtype=torch.float64)
    op_mask = torch.ones(1, 4, dtype=torch.bool)

    original = description_bias_penalty(logits, op_mask, _description_flags("TTFF"))
    flipped = description_bias_penalty(logits, op_mask, _description_flags("FFTT"))

    assert original.item() == pytest.approx(flipped.item(), abs=1e-12)


def test_description_bias_penalty_gradient_matches_analytic_value() -> None:
    """勾配が手計算と一致することを確かめる。

    差 d=-4、説明文ありの候補 2 つ、なしの候補 2 つ。
    ありの候補は 2d/2=-4、なしの候補は -2d/2=4。
    """
    logits = torch.tensor(
        [[1.0, 3.0, 5.0, 7.0]], dtype=torch.float64, requires_grad=True
    )

    description_bias_penalty(
        logits, torch.ones(1, 4, dtype=torch.bool), _description_flags("TTFF")
    ).backward()

    assert logits.grad is not None
    assert logits.grad[0].tolist() == pytest.approx([-4.0, -4.0, 4.0, 4.0], abs=1e-12)


def test_description_bias_penalty_ignores_one_sided_samples() -> None:
    """説明文ありだけ、なしだけのサンプルが、値にも勾配にも寄与しないことを確かめる。"""
    logits = torch.tensor(
        [[1.0, 3.0, 5.0, 7.0], [10.0, -3.0, 4.0, 6.0], [8.0, 1.0, 2.0, 5.0]],
        dtype=torch.float64,
        requires_grad=True,
    )

    penalty = description_bias_penalty(
        logits,
        torch.ones(3, 4, dtype=torch.bool),
        _description_flags("TTFF", "TTTT", "FFFF"),
    )
    penalty.backward()

    assert penalty.item() == pytest.approx(16.0, abs=1e-12)
    assert logits.grad is not None
    assert logits.grad[1:].abs().sum().item() == 0.0


@pytest.mark.parametrize(
    "rows",
    [("TTTT", "TTTT"), ("FFFF", "FFFF"), ("TTTT", "FFFF")],
    ids=["all_with", "all_without", "one_sided_each"],
)
def test_description_bias_penalty_is_zero_without_eligible_samples(
    rows: tuple[str, str],
) -> None:
    """対象のサンプルが無い場合は 0 を返し、逆伝播が失敗せず勾配が 0 になることを確かめる。"""
    logits = torch.tensor(
        [[1.0, 3.0, 5.0, 7.0], [2.0, 4.0, 0.0, 1.0]],
        dtype=torch.float64,
        requires_grad=True,
    )

    penalty = description_bias_penalty(
        logits, torch.ones(2, 4, dtype=torch.bool), _description_flags(*rows)
    )
    penalty.backward()

    assert penalty.item() == 0.0
    assert logits.grad is not None
    assert logits.grad.abs().sum().item() == 0.0


def test_description_bias_penalty_ignores_padded_positions() -> None:
    """無効候補の位置が、ロジットが NaN でもフラグが何でも、値と勾配に影響しないことを確かめる。"""
    base = torch.tensor([[1.0, 3.0, 5.0, 7.0]], dtype=torch.float64)
    expected = description_bias_penalty(
        base, torch.ones(1, 4, dtype=torch.bool), _description_flags("TTFF")
    )

    padded = torch.cat(
        [base, torch.tensor([[float("nan")]], dtype=torch.float64)], dim=1
    ).requires_grad_(True)
    op_mask = torch.tensor([[True, True, True, True, False]])
    for pad_flag in ("T", "F"):
        padded.grad = None
        penalty = description_bias_penalty(
            padded, op_mask, _description_flags("TTFF" + pad_flag)
        )
        penalty.backward()

        assert penalty.item() == pytest.approx(expected.item(), abs=1e-12)
        assert padded.grad is not None
        assert torch.isfinite(padded.grad).all()
        assert padded.grad[0, 4].item() == 0.0


def test_description_bias_penalty_rejects_shape_mismatch() -> None:
    """`has_description` の形がロジットと違う場合は `ValueError` になることを確かめる。"""
    with pytest.raises(ValueError, match="has_description"):
        description_bias_penalty(
            torch.zeros(2, 4),
            torch.ones(2, 4, dtype=torch.bool),
            _description_flags("TTFF"),
        )


def _choice_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """説明文の有無の罰則が 16 になる、Choice 1 サンプルのロジット、ラベル、マスクを作る。"""
    return (
        torch.tensor([[1.0, 3.0, 5.0, 7.0]], dtype=torch.float64),
        torch.tensor([0], dtype=torch.long),
        torch.ones(1, 4, dtype=torch.bool),
    )


def test_jev_multitask_loss_description_bias_weight_defaults_to_zero() -> None:
    """既定では罰則が無効で、`has_description` を渡しても損失が変わらないことを確かめる。"""
    logits, labels, op_mask = _choice_batch()
    loss_fn = JevMultiTaskLoss()

    without_flags = loss_fn(logits=logits, labels=labels, op_mask=op_mask)
    with_flags = loss_fn(
        logits=logits,
        labels=labels,
        op_mask=op_mask,
        has_description=_description_flags("TTFF"),
    )

    assert loss_fn.description_bias_weight == 0.0
    assert isinstance(without_flags, torch.Tensor)
    assert isinstance(with_flags, torch.Tensor)
    assert with_flags.item() == without_flags.item()


def test_jev_multitask_loss_adds_weighted_description_bias_penalty() -> None:
    """損失が、基の損失に λ 倍の罰則 (λ=0.03、罰則 16) を足した値になることを確かめる。"""
    logits, labels, op_mask = _choice_batch()
    flags = _description_flags("TTFF")
    base = JevMultiTaskLoss()(logits=logits, labels=labels, op_mask=op_mask)
    assert isinstance(base, torch.Tensor)

    total = JevMultiTaskLoss(description_bias_weight=0.03)(
        logits=logits, labels=labels, op_mask=op_mask, has_description=flags
    )

    assert isinstance(total, torch.Tensor)
    assert total.item() == pytest.approx(base.item() + 0.03 * 16.0, abs=1e-9)


def test_jev_multitask_loss_description_bias_penalty_reaches_gradient() -> None:
    """罰則の勾配が、損失の勾配に λ 倍で加わることを確かめる。"""
    logits, labels, op_mask = _choice_batch()
    flags = _description_flags("TTFF")
    base_logits = logits.clone().requires_grad_(True)
    reg_logits = logits.clone().requires_grad_(True)

    base = JevMultiTaskLoss()(logits=base_logits, labels=labels, op_mask=op_mask)
    total = JevMultiTaskLoss(description_bias_weight=0.5)(
        logits=reg_logits, labels=labels, op_mask=op_mask, has_description=flags
    )
    assert isinstance(base, torch.Tensor)
    assert isinstance(total, torch.Tensor)
    base.backward()
    total.backward()

    assert base_logits.grad is not None
    assert reg_logits.grad is not None
    diff = (reg_logits.grad - base_logits.grad).flatten().tolist()
    assert diff == pytest.approx([0.5 * g for g in [-4.0, -4.0, 4.0, 4.0]], abs=1e-9)


def test_jev_multitask_loss_description_bias_applies_to_all_question_types() -> None:
    """罰則が型で除外されず、フラグだけで対象が決まることを確かめる。

    Choice は差 -4 で罰則 16。Score は `FTT` (説明文が空の段階が 1 つ) で、
    ありの平均 1.25、なしの平均 0.5、差 0.75 の二乗 0.5625。
    Noul は常に説明文ありの `TT` で、片方しか無いため寄与しない。
    対象は Choice と Score の 2 サンプルで、平均は (16 + 0.5625) / 2 = 8.28125。
    """
    logits = torch.tensor(
        [
            [1.0, 3.0, 5.0, 7.0],
            [2.0, 0.0, 0.0, 0.0],
            [0.5, 1.0, 1.5, 0.0],
        ],
        dtype=torch.float64,
    )
    labels = torch.tensor([0, 0, 1], dtype=torch.long)
    op_mask = torch.tensor(
        [[True] * 4, [True, True, False, False], [True, True, True, False]]
    )
    question_types = ["choice", "noul", "score"]
    flags = _description_flags("TTFF", "TTFF", "FTTF")
    loss_fn = JevMultiTaskLoss(description_bias_weight=1.0)

    total, loss_dict = loss_fn(
        logits=logits,
        labels=labels,
        op_mask=op_mask,
        question_types=question_types,
        has_description=flags,
        return_dict=True,
    )
    base = JevMultiTaskLoss()(
        logits=logits, labels=labels, op_mask=op_mask, question_types=question_types
    )

    assert isinstance(total, torch.Tensor)
    assert isinstance(base, torch.Tensor)
    assert loss_dict["loss_description_bias"] == pytest.approx(8.28125, abs=1e-9)
    assert total.item() == pytest.approx(base.item() + 8.28125, abs=1e-9)
    assert loss_dict["loss"] == pytest.approx(total.item(), abs=1e-9)


def test_jev_multitask_loss_return_dict_reports_zero_penalty_when_disabled() -> None:
    """罰則が無効なら、内訳の `loss_description_bias` が 0 になることを確かめる。"""
    logits, labels, op_mask = _choice_batch()

    _, loss_dict = JevMultiTaskLoss()(
        logits=logits, labels=labels, op_mask=op_mask, return_dict=True
    )

    assert loss_dict["loss_description_bias"] == 0.0


def test_jev_multitask_loss_requires_has_description_when_penalty_enabled() -> None:
    """罰則が有効なのに `has_description` が無い場合は、黙って無効にせず `ValueError` になることを確かめる。"""
    logits, labels, op_mask = _choice_batch()

    with pytest.raises(ValueError, match="has_description"):
        JevMultiTaskLoss(description_bias_weight=0.03)(
            logits=logits, labels=labels, op_mask=op_mask
        )


def test_jev_multitask_loss_rejects_negative_description_bias_weight() -> None:
    """負の `description_bias_weight` は、初期化で `ValueError` になることを確かめる。"""
    with pytest.raises(ValueError, match="description_bias_weight"):
        JevMultiTaskLoss(description_bias_weight=-0.01)


@pytest.mark.parametrize(
    ("question_type", "expected"),
    [
        (QuestionType.CHOICE, "choice"),
        (QuestionType.SCORE, "score"),
        (QuestionType.NOUL, "noul"),
        ("choice", "choice"),
        ("score", "score"),
        ("noul", "noul"),
        ("SCORE", "score"),
        ("Noul", "noul"),
        ("unknown", "choice"),
        ("", "choice"),
        (None, "choice"),
    ],
    ids=[
        "enum-choice",
        "enum-score",
        "enum-noul",
        "str-choice",
        "str-score",
        "str-noul",
        "str-score-upper",
        "str-noul-capitalized",
        "unknown-is-choice",
        "empty-is-choice",
        "none-is-choice",
    ],
)
def test_resolve_question_type_key_normalizes_like_the_loss(
    question_type: str | QuestionType | None, expected: str
) -> None:
    """質問種別が、損失の計算と同じ規則で型名に正規化されることを確かめる。"""
    assert resolve_question_type_key(question_type) == expected


def _mixed_type_batch() -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, list[str | QuestionType]
]:
    """Choice 2 件、Score 1 件、Noul 1 件が混ざった、手計算できるバッチを作る。

    Returns:
        tuple: (ロジット, 正解, 有効候補マスク, 質問種別)。ロジットは全て 0 (一様な確率)。
    """
    logits = torch.zeros(4, 3, requires_grad=True)
    labels = torch.tensor([1, 0, 0, 0], dtype=torch.long)
    op_mask = torch.tensor(
        [
            [True, True, True],
            [True, True, False],
            [True, True, True],
            [True, True, False],
        ]
    )
    question_types: list[str | QuestionType] = [
        QuestionType.CHOICE,
        "choice",
        QuestionType.SCORE,
        QuestionType.NOUL,
    ]
    return logits, labels, op_mask, question_types


def test_jev_multitask_loss_return_type_losses_gives_hand_computed_means() -> None:
    """型別の平均損失と件数が、手計算の値と一致することを確かめる。

    一様な確率では、Choice の CE は 3 候補で ln 3、2 候補で ln 2、Noul は ln 2、
    Score (3 段階、正解 0) の RPS は 5/18 になる。
    """
    logits, labels, op_mask, question_types = _mixed_type_batch()

    result = JevMultiTaskLoss()(
        logits=logits,
        labels=labels,
        op_mask=op_mask,
        question_types=question_types,
        return_type_losses=True,
    )

    assert isinstance(result, tuple)
    _, type_losses = result
    assert isinstance(type_losses, TypeLosses)
    assert type_losses.counts == {"choice": 2, "score": 1, "noul": 1}
    assert type_losses.means["choice"].item() == pytest.approx(
        (math.log(3) + math.log(2)) / 2, abs=1e-6
    )
    assert type_losses.means["score"].item() == pytest.approx(5.0 / 18.0, abs=1e-6)
    assert type_losses.means["noul"].item() == pytest.approx(math.log(2), abs=1e-6)


def test_jev_multitask_loss_return_type_losses_keeps_total_and_matches_dict() -> None:
    """型別の内訳を返しても総損失が変わらず、`return_dict` の内訳と一致することを確かめる。"""
    logits, labels, op_mask, question_types = _mixed_type_batch()
    loss_fn = JevMultiTaskLoss(choice_weight=2.0, score_weight=0.5, noul_weight=1.5)
    kwargs = {
        "logits": logits,
        "labels": labels,
        "op_mask": op_mask,
        "question_types": question_types,
    }

    base = loss_fn(**kwargs)
    _, loss_dict = loss_fn(**kwargs, return_dict=True)
    total, type_losses = loss_fn(**kwargs, return_type_losses=True)

    assert isinstance(base, torch.Tensor)
    assert isinstance(total, torch.Tensor)
    assert isinstance(type_losses, TypeLosses)
    assert total.item() == pytest.approx(base.item(), abs=1e-9)
    assert type_losses.means["choice"].item() == pytest.approx(
        loss_dict["loss_choice"], abs=1e-9
    )
    assert type_losses.means["score"].item() == pytest.approx(
        loss_dict["loss_score"], abs=1e-9
    )
    assert type_losses.means["noul"].item() == pytest.approx(
        loss_dict["loss_noul"], abs=1e-9
    )


def test_jev_multitask_loss_return_type_losses_keeps_the_graph_attached() -> None:
    """型別の平均損失が計算グラフを持ち、型ごとに別々の勾配を取れることを確かめる。"""
    logits, labels, op_mask, question_types = _mixed_type_batch()

    _, type_losses = JevMultiTaskLoss()(
        logits=logits,
        labels=labels,
        op_mask=op_mask,
        question_types=question_types,
        return_type_losses=True,
    )  # type: ignore[misc]

    for key, mean in type_losses.means.items():
        assert mean.requires_grad, key
    # Noul (サンプル 3) の損失は、サンプル 3 のロジットにだけ勾配を流す。
    (grad,) = torch.autograd.grad(type_losses.means["noul"], logits, retain_graph=True)
    assert grad[3].abs().sum().item() > 0.0
    assert grad[:3].abs().sum().item() == 0.0


def test_jev_multitask_loss_return_type_losses_omits_absent_types() -> None:
    """バッチに無い型は、内訳に含まれないことを確かめる。"""
    logits, labels, op_mask = _choice_batch()

    _, type_losses = JevMultiTaskLoss()(
        logits=logits,
        labels=labels,
        op_mask=op_mask,
        question_types=None,
        return_type_losses=True,
    )  # type: ignore[misc]

    assert set(type_losses.means) == {"choice"}
    assert type_losses.counts == {"choice": logits.size(0)}


def test_jev_multitask_loss_return_type_losses_excludes_samples_without_options() -> (
    None
):
    """有効候補が 0 のサンプルは、型の件数に数えないことを確かめる。"""
    logits = torch.zeros(3, 2, requires_grad=True)
    labels = torch.tensor([0, 0, 0], dtype=torch.long)
    op_mask = torch.tensor([[True, True], [False, False], [True, True]])

    _, type_losses = JevMultiTaskLoss()(
        logits=logits,
        labels=labels,
        op_mask=op_mask,
        question_types=["choice", "choice", "choice"],
        return_type_losses=True,
    )  # type: ignore[misc]

    assert type_losses.counts == {"choice": 2}


def test_jev_multitask_loss_rejects_return_dict_with_return_type_losses() -> None:
    """`return_dict` と `return_type_losses` の同時指定は、`ValueError` になることを確かめる。"""
    logits, labels, op_mask = _choice_batch()

    with pytest.raises(ValueError, match="return_type_losses"):
        JevMultiTaskLoss()(
            logits=logits,
            labels=labels,
            op_mask=op_mask,
            return_dict=True,
            return_type_losses=True,
        )
