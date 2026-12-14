"""学習中の指標の集計 (`training/sft/metrics.py`) のテスト。"""

import pytest
import torch

from data.schema import QuestionType
from training.sft.metrics import MetricsTracker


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
