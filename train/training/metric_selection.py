"""最良チェックポイントと早期終了の判定に使う、検証指標の選択と比較のモジュール。

指標ごとに「大きいほど良い」か「小さいほど良い」かを持ち、向きを見て改善を判定する。
向きの分からない名前と、検証の結果に無い名前は、黙って別の指標に置き換えず、`ValueError` にする。
"""

import math
from collections.abc import Mapping
from typing import Any, Literal

from data.schema import QuestionType

MetricDirection = Literal["maximize", "minimize"]
"""指標の向き。`maximize` は大きいほど良く、`minimize` は小さいほど良い。"""

_TYPE_KEYS = tuple(question_type.value for question_type in QuestionType)

_MAXIMIZED_METRICS = frozenset(
    {
        "accuracy",
        "composite_metric",
        *(f"{key}_accuracy" for key in _TYPE_KEYS),
        "bucket_2_accuracy",
        "bucket_3_5_accuracy",
        "bucket_6_10_accuracy",
        "bucket_11_plus_accuracy",
        "negative_precision",
        "negative_recall",
        "negative_f1",
        "score_qwk",
        "noul_auc",
    }
)
"""大きいほど良い指標の名前。"""

_MINIMIZED_METRICS = frozenset(
    {
        "loss",
        *(f"loss_{key}" for key in _TYPE_KEYS),
        "score_mae",
        "score_mae_normalized",
        "score_normalized_rps",
        "score_ece",
        "score_confident_wrong_rate",
        "choice_ece",
        "noul_ece",
    }
)
"""小さいほど良い指標の名前。"""


def resolve_metric_direction(name: str) -> MetricDirection:
    """指標名から、改善の向きを返す。

    `MetricsTracker` と `ValidationSampleCollector` が検証の結果に出す、
    正解率、複合指標、損失、Score の誤差、各型の ECE などの名前を扱う。
    件数と、小さいほど良いとは限らない診断値 (`score_predictive_std`、
    `score_argmax_expectation_gap`) は向きを持たないため、`ValueError` にする。

    Args:
        name (str): 検証の指標名 (`accuracy`、`composite_metric`、`loss`、`score_mae` など)。

    Returns:
        MetricDirection: `maximize` または `minimize`。

    Raises:
        ValueError: 向きが分からない名前の場合。
    """
    if name in _MAXIMIZED_METRICS:
        return "maximize"
    if name in _MINIMIZED_METRICS:
        return "minimize"
    known = ", ".join(sorted(_MAXIMIZED_METRICS | _MINIMIZED_METRICS))
    raise ValueError(
        f"指標 {name!r} は、改善の向き (大きいほど良いか、小さいほど良いか) が分かりません。"
        f"使える指標: {known}。"
    )


def read_eval_metric(metrics: Mapping[str, Any], name: str) -> float:
    """検証の結果から、判定に使う指標の値を取り出す。

    Args:
        metrics (Mapping[str, Any]): 検証の指標の辞書。
        name (str): 判定に使う指標名。

    Returns:
        float: 指標の値。

    Raises:
        ValueError: 検証の結果に、その名前の指標が無い場合。
    """
    if name not in metrics:
        available = ", ".join(sorted(metrics))
        raise ValueError(
            f"検証の結果に、指標 {name!r} がありません。検証の結果にある指標: {available}。"
        )
    return float(metrics[name])


def initial_best_value(direction: MetricDirection) -> float:
    """最良値の初期値を返す。どの有限の値よりも悪い値になる。

    Args:
        direction (MetricDirection): 指標の向き。

    Returns:
        float: `maximize` なら負の無限大、`minimize` なら正の無限大。
    """
    return -math.inf if direction == "maximize" else math.inf


def is_improvement(current: float, best: float, direction: MetricDirection) -> bool:
    """今回の値が、これまでの最良値より厳密に良いかを返す。

    同じ値は改善とみなさない。`NaN` は改善とみなさない。

    Args:
        current (float): 今回の指標の値。
        best (float): これまでの最良値。
        direction (MetricDirection): 指標の向き。

    Returns:
        bool: 改善した場合は True。
    """
    if direction == "maximize":
        return current > best
    return current < best
