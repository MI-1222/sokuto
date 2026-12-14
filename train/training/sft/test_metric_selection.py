"""検証指標の選択と比較 (`training.sft.metric_selection`) のユニットテスト。

指標ごとの向き、検証の結果に無い名前の拒否、改善の判定 (同値と NaN を含む) を確かめる。
"""

import math

import pytest
import torch

from training.sft.metric_selection import (
    MetricDirection,
    initial_best_value,
    is_improvement,
    read_eval_metric,
    resolve_metric_direction,
)
from training.sft.metrics import MetricsTracker
from training.sft.validation_metrics import ValidationSampleCollector

MAXIMIZED_NAMES = [
    "accuracy",
    "composite_metric",
    "choice_accuracy",
    "score_accuracy",
    "noul_accuracy",
    "bucket_2_accuracy",
    "bucket_3_5_accuracy",
    "bucket_6_10_accuracy",
    "bucket_11_plus_accuracy",
    "negative_precision",
    "negative_recall",
    "negative_f1",
    "score_qwk",
    "noul_auc",
]

MINIMIZED_NAMES = [
    "loss",
    "loss_choice",
    "loss_score",
    "loss_noul",
    "score_mae",
    "score_mae_normalized",
    "score_normalized_rps",
    "score_ece",
    "choice_ece",
    "noul_ece",
]


@pytest.mark.parametrize("name", MAXIMIZED_NAMES, ids=MAXIMIZED_NAMES)
def test_resolve_metric_direction_maximizes_higher_is_better_metrics(name: str) -> None:
    """正解率、複合指標、QWK、AUC などが、大きいほど良い指標として扱われることの確認。"""
    assert resolve_metric_direction(name) == "maximize"


@pytest.mark.parametrize("name", MINIMIZED_NAMES, ids=MINIMIZED_NAMES)
def test_resolve_metric_direction_minimizes_lower_is_better_metrics(name: str) -> None:
    """損失、MAE、正規化 RPS、ECE が、小さいほど良い指標として扱われることの確認。"""
    assert resolve_metric_direction(name) == "minimize"


@pytest.mark.parametrize(
    "name",
    [
        "",
        "unknown_metric",
        "Loss",
        "LOSS",
        "score_mae ",
        "total_samples",
        "choice_total",
    ],
    ids=[
        "empty",
        "unknown",
        "capitalized",
        "uppercase",
        "trailing-space",
        "sample-count",
        "type-count",
    ],
)
def test_resolve_metric_direction_rejects_unknown_names(name: str) -> None:
    """向きの分からない名前 (件数や表記ゆれを含む) が、ValueError で拒否されることの確認。"""
    with pytest.raises(ValueError, match="向き"):
        resolve_metric_direction(name)


def test_resolve_metric_direction_covers_every_selectable_tracker_metric() -> None:
    """`MetricsTracker.compute` が出す件数以外のすべての指標に、向きが定義されていることの確認。

    指標を足したときに、向きの登録を忘れる事態を防ぐ。
    """
    tracker = MetricsTracker()
    tracker.update(
        loss=0.5,
        logits=torch.tensor([[2.0, 0.0, 1.0], [0.0, 2.0, 0.0]]),
        labels=torch.tensor([0, 1]),
        op_mask=torch.tensor([[True, True, True], [True, True, False]]),
        question_types=["score", "noul"],
        is_negatives=[False, True],
    )

    metrics = tracker.compute()

    unresolved = [
        name
        for name in metrics
        if not name.endswith("_total")
        and name != "total_samples"
        and _is_unresolved(name)
    ]
    assert unresolved == [], f"向きが未定義の指標: {unresolved}。"


def test_resolve_metric_direction_covers_every_validation_distribution_metric() -> None:
    """`ValidationSampleCollector.compute` が出すすべての指標に、向きが定義されていることの確認。"""
    collector = ValidationSampleCollector()
    probabilities = [
        [0.7, 0.2, 0.1],
        [0.1, 0.8, 0.1],
        [0.1, 0.2, 0.7],
        [0.2, 0.6, 0.2],
    ]
    collector.add(
        logits=torch.log(torch.tensor(probabilities)),
        labels=torch.tensor([0, 1, 2, 2]),
        op_mask=torch.ones((4, 3), dtype=torch.bool),
        question_types=["score"] * 4,
    )
    noul_probabilities = [[0.9, 0.1], [0.2, 0.8], [0.3, 0.7]]
    collector.add(
        logits=torch.log(torch.tensor(noul_probabilities)),
        labels=torch.tensor([0, 1, 1]),
        op_mask=torch.ones((3, 2), dtype=torch.bool),
        question_types=["noul"] * 3,
    )
    collector.add(
        logits=torch.log(torch.tensor([[0.6, 0.4], [0.3, 0.7]])),
        labels=torch.tensor([0, 1]),
        op_mask=torch.ones((2, 2), dtype=torch.bool),
        question_types=["choice"] * 2,
    )

    metrics = collector.compute()

    assert set(metrics) == {
        "choice_ece",
        "score_qwk",
        "score_mae_normalized",
        "score_normalized_rps",
        "score_ece",
        "score_predictive_std",
        "score_argmax_expectation_gap",
        "noul_auc",
        "noul_ece",
    }
    unresolved = [
        name
        for name in metrics
        if name not in _DIRECTIONLESS_DIAGNOSTICS and _is_unresolved(name)
    ]
    assert unresolved == [], f"向きが未定義の指標: {unresolved}。"


_DIRECTIONLESS_DIAGNOSTICS = frozenset(
    {"score_predictive_std", "score_argmax_expectation_gap"}
)
"""改善の向きを持たない診断値。二峰性の目安であり、小さいほど良いとは限らないため、最良の判定には使わない。"""


@pytest.mark.parametrize(
    "name",
    sorted(_DIRECTIONLESS_DIAGNOSTICS) + ["score_confident_wrong", "score_samples"],
)
def test_resolve_metric_direction_rejects_directionless_diagnostics(name: str) -> None:
    """向きを持たない診断値と件数が、最良の判定の指標として拒否されることの確認。"""
    with pytest.raises(ValueError, match="向き"):
        resolve_metric_direction(name)


def test_resolve_metric_direction_treats_confident_wrong_rate_as_minimized() -> None:
    """確信を持って誤った Score の割合が、小さいほど良い指標として扱われることの確認。"""
    assert resolve_metric_direction("score_confident_wrong_rate") == "minimize"


def _is_unresolved(name: str) -> bool:
    """向きが未定義 (ValueError) の名前かを返す。"""
    try:
        resolve_metric_direction(name)
    except ValueError:
        return True
    return False


def test_read_eval_metric_returns_value_as_float() -> None:
    """検証の結果から、指定した指標の値が float で取り出されることの確認。"""
    value = read_eval_metric({"accuracy": 0.5, "score_mae": 2}, "score_mae")

    assert value == 2.0
    assert isinstance(value, float)


def test_read_eval_metric_rejects_name_missing_from_metrics() -> None:
    """検証の結果に無い名前が、accuracy に置き換えられず ValueError になることの確認。"""
    with pytest.raises(ValueError, match="noul_auc"):
        read_eval_metric({"accuracy": 0.5, "loss": 1.0}, "noul_auc")


def test_initial_best_value_is_worse_than_any_finite_value() -> None:
    """最良値の初期値が、向きごとに最も悪い値になることの確認。"""
    assert initial_best_value("maximize") == -math.inf
    assert initial_best_value("minimize") == math.inf


@pytest.mark.parametrize(
    ("direction", "current", "best", "expected"),
    [
        ("maximize", 0.6, 0.5, True),
        ("maximize", 0.5, 0.5, False),
        ("maximize", 0.4, 0.5, False),
        ("maximize", -1.0, -math.inf, True),
        ("maximize", -1.0, -1.0, False),
        ("minimize", 0.4, 0.5, True),
        ("minimize", 0.5, 0.5, False),
        ("minimize", 0.6, 0.5, False),
        ("minimize", 3.0, math.inf, True),
        ("minimize", 0.0, 0.0, False),
    ],
    ids=[
        "maximize-higher",
        "maximize-equal",
        "maximize-lower",
        "maximize-from-initial",
        "maximize-equal-at-minus-one",
        "minimize-lower",
        "minimize-equal",
        "minimize-higher",
        "minimize-from-initial",
        "minimize-equal-at-zero",
    ],
)
def test_is_improvement_compares_by_direction(
    direction: MetricDirection, current: float, best: float, expected: bool
) -> None:
    """改善の判定が、向きに従い、同じ値を改善とみなさないことの確認。"""
    assert is_improvement(current, best, direction) is expected


@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_is_improvement_rejects_nan(direction: MetricDirection) -> None:
    """NaN が、どちらの向きでも、初期値に対しても改善とみなされないことの確認。"""
    best = initial_best_value(direction)

    assert is_improvement(math.nan, best, direction) is False
    assert is_improvement(math.nan, 0.5, direction) is False
