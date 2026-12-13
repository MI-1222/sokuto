"""型ごとの評価指標モジュールのユニットテスト。

手計算で求められる小さな入力を使い、各指標の値、境界条件、不正な入力の検出を検証する。
"""

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eval.harness.collect_model_outputs import write_jsonl
from eval.harness.metrics import (
    DEFAULT_TARGET_ACCURACIES,
    PROBABILITY_FLOOR,
    adaptive_bin_count,
    adaptive_ece,
    aurc,
    compute_choice_metrics,
    compute_noul_metrics,
    compute_score_metrics,
    compute_selective_metrics,
    load_records,
    mean_argmax_expectation_gap,
    mean_predictive_std,
    normalized_rps,
    operating_point,
    quadratic_weighted_kappa,
    roc_auc,
)


def choice_record(
    item_id: str, probabilities: list[float], label: str | None, status: str = "ok"
) -> dict[str, Any]:
    """候補 a、b、... を持つ Choice の記録を作る。"""
    candidates = [chr(ord("a") + index) for index in range(len(probabilities))]
    return {
        "id": item_id,
        "status": status,
        "type": "choice",
        "candidates": candidates,
        "probabilities": probabilities,
        "label": label,
    }


def score_record(
    item_id: str, probabilities: list[float], label: int | None
) -> dict[str, Any]:
    """Score の記録を作る。"""
    return {
        "id": item_id,
        "status": "ok",
        "type": "score",
        "candidates": [f"段階{index}" for index in range(len(probabilities))],
        "probabilities": probabilities,
        "label": label,
    }


def noul_record(
    item_id: str, probability: float, label: Any, status: str = "ok"
) -> dict[str, Any]:
    """Noul の記録を作る。"""
    return {
        "id": item_id,
        "status": status,
        "type": "noul",
        "probability": probability,
        "label": label,
    }


# ---------------------------------------------------------------------------
# 基本の指標
# ---------------------------------------------------------------------------


def test_adaptive_ece_returns_zero_for_calibrated_bins() -> None:
    """各ビンで確信度の平均と結果の平均が一致する場合に、0 となることの確認。"""
    confidences = [0.25, 0.25, 0.25, 0.25, 0.75, 0.75, 0.75, 0.75]
    outcomes = [1, 0, 0, 0, 1, 1, 1, 0]
    assert adaptive_ece(confidences, outcomes, num_bins=2) == pytest.approx(0.0)


def test_adaptive_ece_measures_overconfidence() -> None:
    """確信度 0.9 で正解率 0.5 の場合に、差の 0.4 を返すことの確認。"""
    outcomes = [1, 0] * 5
    assert adaptive_ece([0.9] * 10, outcomes, num_bins=1) == pytest.approx(0.4)


def test_adaptive_ece_clamps_bins_to_sample_count() -> None:
    """ビン数が件数より多くても、件数まで切り詰めて計算できることの確認。"""
    assert adaptive_ece([0.9, 0.1], [1, 0], num_bins=15) == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("confidences", "outcomes", "num_bins"),
    [([], [], 10), ([0.5], [1, 0], 10), ([0.5], [1], 0)],
)
def test_adaptive_ece_rejects_invalid_input(
    confidences: list[float], outcomes: list[int], num_bins: int
) -> None:
    """空入力、長さの不一致、ビン数 0 を ValueError として拒否することの確認。"""
    with pytest.raises(ValueError, match="。"):
        adaptive_ece(confidences, outcomes, num_bins)


def test_quadratic_weighted_kappa_matches_cohen_kappa_for_two_stages() -> None:
    """2 段階では二次重みが不一致の個数と同じになり、通常のカッパと一致することの確認。"""
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    predictions = np.array([0, 1, 1, 1], dtype=np.int64)
    assert quadratic_weighted_kappa(predictions, labels, 2) == pytest.approx(0.5)


def test_quadratic_weighted_kappa_penalizes_distant_errors_more() -> None:
    """近い段階の誤りより、遠い段階の誤りの方が QWK を下げることの確認。"""
    labels = np.array([0, 1, 2, 2], dtype=np.int64)
    near = quadratic_weighted_kappa(np.array([0, 1, 1, 2], dtype=np.int64), labels, 3)
    far = quadratic_weighted_kappa(np.array([0, 1, 0, 2], dtype=np.int64), labels, 3)
    assert near is not None and far is not None
    assert far < near < 1.0


def test_quadratic_weighted_kappa_is_none_without_variation() -> None:
    """全件が同じ段階で期待される不一致が 0 の場合に、None を返すことの確認。"""
    same = np.array([1, 1, 1], dtype=np.int64)
    assert quadratic_weighted_kappa(same, same, 3) is None


def test_normalized_rps_is_zero_for_one_hot_correct_prediction() -> None:
    """正解の段階に確率 1 を置いた予測で、RPS が 0 となることの確認。"""
    probabilities = np.array([[0.0, 1.0, 0.0]])
    assert normalized_rps(probabilities, np.array([1])) == pytest.approx(0.0)


def test_normalized_rps_is_one_for_opposite_extreme() -> None:
    """正解と最も離れた段階に確率 1 を置いた予測で、RPS が 1 となることの確認。"""
    probabilities = np.array([[1.0, 0.0, 0.0]])
    assert normalized_rps(probabilities, np.array([2])) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("probabilities", "expected_std", "expected_gap"),
    [
        ([[1.0, 0.0, 0.0]], 0.0, 0.0),
        ([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], 0.0, 0.0),
        ([[0.1, 0.8, 0.1]], math.sqrt(0.2), 0.0),
        ([[0.7, 0.2, 0.1]], math.sqrt(0.44), 0.4),
        ([[0.1, 0.2, 0.7]], math.sqrt(0.44), 0.4),
        ([[0.5, 0.1, 0.4]], math.sqrt(0.89), 0.9),
        ([[0.5, 0.0, 0.5]], 1.0, 1.0),
        ([[0.4, 0.4, 0.2]], math.sqrt(0.56), 0.8),
        ([[0.5, 0.5]], 0.5, 0.5),
        (
            [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.1, 0.2, 0.7], [0.2, 0.6, 0.2]],
            (2 * math.sqrt(0.44) + math.sqrt(0.2) + math.sqrt(0.4)) / 4,
            0.2,
        ),
    ],
    ids=[
        "point-mass-at-first-stage",
        "point-mass-at-last-of-ten-stages",
        "unimodal-center",
        "skewed-low",
        "skewed-high",
        "bimodal-with-small-valley",
        "bimodal-symmetric-tie",
        "asymmetric-tie-takes-first-stage",
        "two-stages-even",
        "four-sample-mean",
    ],
)
def test_predictive_std_and_argmax_expectation_gap_match_hand_computed_values(
    probabilities: list[list[float]], expected_std: float, expected_gap: float
) -> None:
    """予測分布の標準偏差と、最大確率の段階と期待値の絶対差が、手計算の値になることの確認。

    - 一点に集中した分布は、標準偏差も差も 0。
    - 二峰の分布 (0.5, 0.1, 0.4) は期待値 0.9 が最大確率の段階 0 から 0.9 離れる。
      同じ 3 段階の単峰 (0.1, 0.8, 0.1) は、期待値と最大確率の段階が一致して差が 0 になる。
    - 同率の最大確率は最も小さい段階を採る。(0.4, 0.4, 0.2) の期待値は 0.8 で、
      段階 0 を採れば差は 0.8 になる (同率の最後の段階 1 を採ると 0.2 になる)。
    - 複数サンプルは、サンプルごとの値の平均 (標準偏差を先に取ってから平均する)。
    """
    array = np.array(probabilities)

    assert mean_predictive_std(array) == pytest.approx(expected_std, abs=1e-9)
    assert mean_argmax_expectation_gap(array) == pytest.approx(expected_gap, abs=1e-9)


def test_predictive_std_averages_per_sample_deviations_not_pooled_variance() -> None:
    """標準偏差は、分散を平均してから開平せず、サンプルごとの標準偏差を平均することの確認。

    分散 0 と 1 の 2 件なら、平均は (0 + 1) / 2 = 0.5 であり、開平後の平均 sqrt(0.5) ではない。
    """
    probabilities = np.array([[1.0, 0.0, 0.0], [0.5, 0.0, 0.5]])

    assert mean_predictive_std(probabilities) == pytest.approx(0.5, abs=1e-12)


def test_predictive_std_clamps_slightly_negative_variance_to_zero() -> None:
    """丸め誤差で分散が僅かに負になる鋭い分布でも、NaN にならず 0 以上の値を返すことの確認。

    50 段階の段階 21 に確率 0.99999999999996 を置き、残りを段階 22 に置いた分布は、
    `E[k^2] - E[k]^2` が約 -1.1e-13 になる (float64 で確認した入力)。
    """
    sharp = np.zeros((1, 50))
    sharp[0, 21] = 0.99999999999996
    sharp[0, 22] = 1.0 - sharp[0, 21]
    expectation = sharp[0] @ np.arange(50.0)
    assert sharp[0] @ np.arange(50.0) ** 2 - expectation**2 < 0.0

    result = mean_predictive_std(sharp)

    assert result >= 0.0
    assert result == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize(
    "function",
    [mean_predictive_std, mean_argmax_expectation_gap],
    ids=["predictive-std", "argmax-expectation-gap"],
)
def test_predictive_std_and_gap_reject_empty_samples(function: Any) -> None:
    """サンプルが 0 件のとき、NaN を返さず ValueError にすることの確認。"""
    with pytest.raises(ValueError, match="サンプル"):
        function(np.zeros((0, 3)))


def test_compute_score_metrics_uses_shared_predictive_std_and_gap() -> None:
    """`compute_score_metrics` の 2 つの診断値が、共有の関数と一致することの確認。"""
    rows = [[0.5, 0.1, 0.4], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]]
    records = [
        score_record(f"s{index}", row, index % 3) for index, row in enumerate(rows)
    ]

    metrics = compute_score_metrics(records)

    array = np.array(rows)
    assert metrics.mean_predictive_std == pytest.approx(mean_predictive_std(array))
    assert metrics.mean_argmax_expectation_gap == pytest.approx(
        mean_argmax_expectation_gap(array)
    )


def test_roc_auc_counts_pairwise_orderings() -> None:
    """陽性と陰性の全対のうち、陽性の方が高い対の割合を返すことの確認。"""
    scores = np.array([0.9, 0.6, 0.4, 0.2])
    positives = np.array([True, False, True, False])
    assert roc_auc(scores, positives) == pytest.approx(0.75)


def test_roc_auc_treats_ties_as_half() -> None:
    """全件が同じスコアの場合に、AUC が 0.5 となることの確認。"""
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    positives = np.array([True, False, True, False])
    assert roc_auc(scores, positives) == pytest.approx(0.5)


def test_roc_auc_is_none_for_single_class() -> None:
    """正解が片方の値だけの場合に、None を返すことの確認。"""
    assert roc_auc(np.array([0.1, 0.9]), np.array([True, True])) is None


# ---------------------------------------------------------------------------
# 選択的分類の部品
# ---------------------------------------------------------------------------


def test_aurc_averages_risk_over_coverage() -> None:
    """上位 i 件の誤り率を、網羅率の各点で平均した値になることの確認。"""
    confidences = np.array([0.9, 0.8, 0.7, 0.6])
    correct = np.array([True, True, False, True])
    assert aurc(confidences, correct) == pytest.approx((0 + 0 + 1 / 3 + 1 / 4) / 4)


def test_aurc_does_not_depend_on_order_of_tied_confidences() -> None:
    """確信度が同じ記録の並び順が、AURC を変えないことの確認。"""
    confidences = np.array([0.9, 0.9])
    first = aurc(confidences, np.array([True, False]))
    second = aurc(confidences, np.array([False, True]))
    assert first == pytest.approx(0.5)
    assert second == pytest.approx(first)


def test_operating_point_returns_largest_feasible_coverage() -> None:
    """選択精度が目標以上となる範囲で、最大の網羅率と閾値を返すことの確認。"""
    confidences = np.array([0.9, 0.8, 0.7, 0.6])
    correct = np.array([True, True, False, True])

    strict = operating_point(confidences, correct, 0.95)
    assert strict.coverage == pytest.approx(0.5)
    assert strict.accuracy == pytest.approx(1.0)
    assert strict.threshold == pytest.approx(0.8)

    loose = operating_point(confidences, correct, 0.7)
    assert loose.coverage == pytest.approx(1.0)
    assert loose.accuracy == pytest.approx(0.75)
    assert loose.threshold == pytest.approx(0.6)


def test_operating_point_is_empty_when_target_is_unreachable() -> None:
    """どの閾値でも目標に届かない場合に、網羅率 0 で閾値なしとなることの確認。"""
    point = operating_point(np.array([0.9, 0.8]), np.array([False, False]), 0.95)
    assert point.coverage == 0.0
    assert point.accuracy is None
    assert point.threshold is None


def test_operating_point_selects_tied_confidences_together() -> None:
    """同じ確信度の記録を分割せず、群の末尾だけを動作点の候補にすることの確認。"""
    confidences = np.array([0.9, 0.9])
    correct = np.array([True, False])
    assert operating_point(confidences, correct, 0.9).coverage == 0.0
    assert operating_point(confidences, correct, 0.5).coverage == pytest.approx(1.0)


def test_operating_point_rejects_out_of_range_target() -> None:
    """目標の選択精度が範囲外の場合に、ValueError を送出することの確認。"""
    with pytest.raises(ValueError, match="目標の選択精度"):
        operating_point(np.array([0.9]), np.array([True]), 1.5)


# ---------------------------------------------------------------------------
# 型ごとの指標
# ---------------------------------------------------------------------------


def test_compute_choice_metrics_matches_hand_calculation() -> None:
    """4 件の Choice で、全指標が手計算の値と一致することの確認。"""
    records = [
        choice_record("c1", [0.8, 0.2], "a"),
        choice_record("c2", [0.6, 0.4], "b"),
        choice_record("c3", [0.1, 0.9], "b"),
        choice_record("c4", [0.3, 0.7], "b"),
    ]
    metrics = compute_choice_metrics(records, num_bins=1)

    assert metrics.count == 4
    assert metrics.skipped == 0
    assert metrics.accuracy == pytest.approx(0.75)
    assert metrics.adaptive_ece == pytest.approx(0.0)
    assert metrics.brier == pytest.approx(0.25)
    expected_nll = -(math.log(0.8) + math.log(0.4) + math.log(0.9) + math.log(0.7)) / 4
    assert metrics.nll == pytest.approx(expected_nll)
    assert metrics.signed_calibration_error == pytest.approx(0.0)


def test_compute_choice_metrics_signs_overconfidence_positive() -> None:
    """過信している場合に、符号付き誤差が正となることの確認。"""
    records = [
        choice_record("c1", [0.95, 0.05], "a"),
        choice_record("c2", [0.95, 0.05], "b"),
    ]
    metrics = compute_choice_metrics(records, num_bins=1)
    assert metrics.signed_calibration_error == pytest.approx(0.45)


def test_compute_choice_metrics_counts_skipped_records() -> None:
    """失敗した記録と正解のない記録を除外し、件数を数えることの確認。"""
    records = [
        choice_record("c1", [0.8, 0.2], "a"),
        {"id": "c2", "status": "error", "type": "choice", "label": "a"},
        {"id": "c3", "status": "blocked", "type": "choice", "label": "a"},
        choice_record("c4", [0.8, 0.2], None),
        noul_record("n1", 0.9, True),
    ]
    metrics = compute_choice_metrics(records)
    assert metrics.count == 1
    assert metrics.skipped == 3


def test_compute_choice_metrics_rejects_unknown_label() -> None:
    """正解が候補に含まれない場合に、記録の id を含む ValueError を送出することの確認。"""
    with pytest.raises(ValueError, match="c1"):
        compute_choice_metrics([choice_record("c1", [0.8, 0.2], "z")])


def test_compute_choice_metrics_accepts_mixed_candidate_counts() -> None:
    """候補数が異なる記録が混ざっても、記録ごとに計算した場合と同じ指標になることの確認。"""
    records = [
        choice_record("c1", [0.8, 0.2], "a"),
        choice_record("c2", [0.2, 0.3, 0.5], "b"),
        choice_record("c3", [0.1, 0.1, 0.1, 0.7], "d"),
    ]
    metrics = compute_choice_metrics(records, num_bins=1)
    assert metrics.count == 3
    assert metrics.accuracy == pytest.approx(2 / 3)
    # 確信度は [0.8, 0.5, 0.7]、平均 2/3、正解率も 2/3。
    assert metrics.adaptive_ece == pytest.approx(0.0)
    # Brier: c1 は 0.08、c2 は 0.2^2 + 0.7^2 + 0.5^2 = 0.78、c3 は 0.03 + 0.09 = 0.12。
    assert metrics.brier == pytest.approx((0.08 + 0.78 + 0.12) / 3)
    assert metrics.nll == pytest.approx(
        (-math.log(0.8) - math.log(0.3) - math.log(0.7)) / 3
    )
    assert metrics.signed_calibration_error == pytest.approx(0.0)


def test_compute_choice_metrics_floors_zero_probability_for_nll() -> None:
    """正解候補の確率が 0 のとき、下限で丸めて有限の NLL を返すことの確認。"""
    metrics = compute_choice_metrics([choice_record("c1", [1.0, 0.0], "b")])
    assert metrics.nll == pytest.approx(-math.log(PROBABILITY_FLOOR))


def test_compute_choice_metrics_accepts_omitted_status() -> None:
    """`status` が省略された記録を `ok` として集計することの確認。"""
    record = choice_record("c1", [0.8, 0.2], "a")
    del record["status"]
    assert compute_choice_metrics([record]).count == 1


def test_compute_choice_metrics_rejects_length_mismatch() -> None:
    """候補数と確率の長さが合わない場合に、記録の id を含む ValueError を送出することの確認。"""
    record = choice_record("bad_len", [0.8, 0.2], "a")
    record["probabilities"] = [0.8]
    with pytest.raises(ValueError, match="bad_len"):
        compute_choice_metrics([record])


def test_compute_choice_metrics_rejects_empty_input() -> None:
    """対象の記録が無い場合に、ValueError を送出することの確認。"""
    with pytest.raises(ValueError, match="Choice"):
        compute_choice_metrics([noul_record("n1", 0.9, True)])


def test_compute_score_metrics_matches_hand_calculation() -> None:
    """3 段階 3 件の Score で、全指標が手計算の値と一致することの確認。"""
    records = [
        score_record("s1", [0.7, 0.2, 0.1], 0),
        score_record("s2", [0.1, 0.2, 0.7], 2),
        score_record("s3", [0.1, 0.8, 0.1], 1),
    ]
    metrics = compute_score_metrics(records, num_bins=1)

    assert metrics.count == 3
    assert metrics.num_stages == 3
    assert metrics.qwk == pytest.approx(1.0)
    assert metrics.mae == pytest.approx(0.8 / 3)
    assert metrics.spearman == pytest.approx(1.0)
    assert metrics.normalized_rps == pytest.approx((0.05 + 0.05 + 0.01) / 3)
    assert metrics.mean_predictive_std == pytest.approx(
        (math.sqrt(0.44) + math.sqrt(0.44) + math.sqrt(0.2)) / 3
    )
    assert metrics.mean_argmax_expectation_gap == pytest.approx(0.8 / 3)
    # 段階 0 の確率は [0.7, 0.1, 0.1]、正解の割合は 1/3。ビン 1 つの差は |0.3 - 1/3|。
    assert metrics.stage_ece[0] == pytest.approx(abs(0.3 - 1 / 3))
    assert metrics.mean_stage_ece == pytest.approx(np.mean(metrics.stage_ece))
    assert len(metrics.stage_ece) == 3


def test_compute_score_metrics_returns_none_for_undefined_spearman() -> None:
    """期待値が全件で同じ場合に、Spearman が None となることの確認。"""
    records = [
        score_record("s1", [0.2, 0.6, 0.2], 0),
        score_record("s2", [0.2, 0.6, 0.2], 2),
    ]
    assert compute_score_metrics(records).spearman is None


def test_compute_score_metrics_returns_none_for_undefined_qwk() -> None:
    """予測と正解がすべて同じ段階の場合に、QWK が None となることの確認。"""
    records = [
        score_record("s1", [0.1, 0.8, 0.1], 1),
        score_record("s2", [0.2, 0.6, 0.2], 1),
    ]
    assert compute_score_metrics(records).qwk is None


def test_compute_score_metrics_rejects_single_stage() -> None:
    """段階数が 2 未満の場合に、ValueError を送出することの確認。"""
    with pytest.raises(ValueError, match="2 段階以上"):
        compute_score_metrics([score_record("s1", [1.0], 0)])


def test_compute_score_metrics_detects_bimodal_distribution() -> None:
    """両端に確率が割れた分布で、最大確率の段階と期待値の乖離が大きくなることの確認。"""
    bimodal = compute_score_metrics([score_record("s1", [0.5, 0.0, 0.5], 0)])
    unimodal = compute_score_metrics([score_record("s2", [0.0, 1.0, 0.0], 1)])
    assert bimodal.mean_argmax_expectation_gap == pytest.approx(1.0)
    assert unimodal.mean_argmax_expectation_gap == pytest.approx(0.0)
    assert bimodal.mean_predictive_std > unimodal.mean_predictive_std


@pytest.mark.parametrize("label", [3, -1, 1.5, True, "1"])
def test_compute_score_metrics_rejects_invalid_label(label: Any) -> None:
    """段階の範囲外、または整数ではない正解を ValueError として拒否することの確認。"""
    with pytest.raises(ValueError, match="s1"):
        compute_score_metrics([score_record("s1", [0.3, 0.4, 0.3], label)])


def test_compute_score_metrics_rejects_mixed_stage_counts() -> None:
    """段階数が異なる記録が混ざる場合に、ValueError を送出することの確認。"""
    records = [
        score_record("s1", [0.5, 0.5], 0),
        score_record("s2", [0.3, 0.4, 0.3], 1),
    ]
    with pytest.raises(ValueError, match="候補数"):
        compute_score_metrics(records)


def test_compute_noul_metrics_matches_hand_calculation() -> None:
    """4 件の Noul で、全指標が手計算の値と一致することの確認。"""
    records = [
        noul_record("n1", 0.9, True),
        noul_record("n2", 0.6, False),
        noul_record("n3", 0.4, True),
        noul_record("n4", 0.2, False),
    ]
    metrics = compute_noul_metrics(records, num_bins=1)

    assert metrics.count == 4
    assert metrics.accuracy == pytest.approx(0.5)
    assert metrics.auc == pytest.approx(0.75)
    assert metrics.adaptive_ece == pytest.approx(0.025)
    assert metrics.bias == pytest.approx(0.025)
    assert metrics.positive_rate == pytest.approx(0.5)


def test_compute_noul_metrics_signs_bias_toward_false_negative() -> None:
    """偽に寄った予測で、バイアスが負となることの確認。"""
    records = [noul_record("n1", 0.1, True), noul_record("n2", 0.1, False)]
    assert compute_noul_metrics(records, num_bins=1).bias == pytest.approx(-0.4)


def test_compute_noul_metrics_rejects_non_boolean_label() -> None:
    """正解が真偽値ではない場合に、TypeError を送出することの確認。"""
    with pytest.raises(TypeError, match="n1"):
        compute_noul_metrics([noul_record("n1", 0.9, 1)])


def test_compute_noul_metrics_counts_skipped_records() -> None:
    """失敗した記録と正解のない記録を除外し、件数を数えることの確認。"""
    records = [
        noul_record("n1", 0.9, True),
        {"id": "n2", "status": "error", "type": "noul", "label": True},
        noul_record("n3", 0.9, None),
    ]
    metrics = compute_noul_metrics(records)
    assert metrics.count == 1
    assert metrics.skipped == 2


def test_compute_noul_metrics_rejects_empty_input() -> None:
    """対象の記録が無い場合に、ValueError を送出することの確認。"""
    with pytest.raises(ValueError, match="Noul"):
        compute_noul_metrics([choice_record("c1", [0.8, 0.2], "a")])


# ---------------------------------------------------------------------------
# 選択的分類
# ---------------------------------------------------------------------------


def test_compute_selective_metrics_merges_all_types() -> None:
    """型が混在する記録から、型ごとの確信度と正誤を集めて計算することの確認。"""
    records = [
        choice_record("c1", [0.9, 0.1], "a"),
        choice_record("c2", [0.6, 0.4], "b"),
        score_record("s1", [0.1, 0.8, 0.1], 1),
        noul_record("n1", 0.1, False),
        noul_record("n2", 0.7, False),
        noul_record("n3", 0.5, None),
    ]
    metrics = compute_selective_metrics(records, target_accuracies=(0.95,))

    # 確信度は c1=0.9、c2=0.6、s1=0.8、n1=0.9、n2=0.7。誤りは c2 と n2 の 2 件。
    assert metrics.count == 5
    assert metrics.skipped == 1
    assert metrics.error_rate == pytest.approx(2 / 5)
    # 確信度 0.9 が c1 と n1 で同点で、どちらも正解。上位 3 件 (0.9, 0.9, 0.8) までが全正解。
    point = metrics.operating_points[0]
    assert point.coverage == pytest.approx(3 / 5)
    assert point.threshold == pytest.approx(0.8)


def test_compute_selective_metrics_accepts_mixed_choice_candidate_counts() -> None:
    """候補数の異なる Choice が混在しても、選択的分類の指標を計算できることの確認。"""
    records = [
        choice_record("c1", [0.9, 0.1], "a"),
        choice_record("c2", [0.1, 0.2, 0.7], "c"),
        choice_record("c3", [0.1, 0.1, 0.2, 0.6], "a"),
    ]
    metrics = compute_selective_metrics(records, target_accuracies=(0.95,))
    assert metrics.count == 3
    assert metrics.error_rate == pytest.approx(1 / 3)
    point = metrics.operating_points[0]
    assert point.coverage == pytest.approx(2 / 3)
    assert point.threshold == pytest.approx(0.7)


def test_compute_selective_metrics_uses_default_targets() -> None:
    """目標の選択精度を省略した場合に、既定値ごとの動作点を返すことの確認。"""
    records = [choice_record("c1", [0.9, 0.1], "a")]
    metrics = compute_selective_metrics(records)
    targets = tuple(point.target_accuracy for point in metrics.operating_points)
    assert targets == DEFAULT_TARGET_ACCURACIES


def test_compute_selective_metrics_rejects_empty_input() -> None:
    """対象の記録が無い場合に、ValueError を送出することの確認。"""
    with pytest.raises(ValueError, match="選択的分類"):
        compute_selective_metrics([])


# ---------------------------------------------------------------------------
# 入出力
# ---------------------------------------------------------------------------


def test_load_records_reads_collected_jsonl(tmp_path: Path) -> None:
    """収集モジュールが書いた JSONL を読み込み、空行を読み飛ばすことの確認。"""
    path = tmp_path / "outputs.jsonl"
    records = [noul_record("n1", 0.9, True), noul_record("n2", 0.2, False)]
    write_jsonl(path, records)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n")
    assert load_records(path) == records


def test_load_records_reports_line_number_of_invalid_json(tmp_path: Path) -> None:
    """解析できない行がある場合に、行番号を含む ValueError を送出することの確認。"""
    path = tmp_path / "broken.jsonl"
    path.write_text('{"id": "a"}\n{broken\n', encoding="utf-8")
    with pytest.raises(ValueError, match="2 行目"):
        load_records(path)


def test_load_records_rejects_non_object_line(tmp_path: Path) -> None:
    """JSON オブジェクトではない行がある場合に、行番号を含む TypeError を送出することの確認。"""
    path = tmp_path / "list.jsonl"
    path.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(TypeError, match="1 行目"):
        load_records(path)


# ---------------------------------------------------------------------------
# ECE のビン数
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("count", "max_bins", "min_samples_per_bin", "expected"),
    [
        (1000, 10, 20, 10),
        (200, 10, 20, 10),
        (199, 10, 20, 9),
        (41, 10, 20, 2),
        (40, 10, 20, 2),
        (39, 10, 20, 1),
        (20, 10, 20, 1),
        (19, 10, 20, 1),
        (1, 10, 20, 1),
        (100, 3, 20, 3),
        (100, 10, 50, 2),
        (7, 10, 1, 7),
    ],
    ids=[
        "far-above-max",
        "exactly-max",
        "one-below-max",
        "just-above-two",
        "exactly-two",
        "just-below-two",
        "exactly-one",
        "just-below-one",
        "single-sample",
        "max-bins-limits",
        "min-samples-larger",
        "min-samples-one",
    ],
)
def test_adaptive_bin_count_follows_sample_count(
    count: int, max_bins: int, min_samples_per_bin: int, expected: int
) -> None:
    """ビン数が `count // min_samples_per_bin` を、1 以上 `max_bins` 以下に収めた値になることの確認。"""
    assert adaptive_bin_count(count, max_bins, min_samples_per_bin) == expected


def test_adaptive_bin_count_default_keeps_twenty_samples_per_bin() -> None:
    """既定では、1 ビンあたり 20 件を下限とし、ビン数の上限が 10 になることの確認。"""
    assert adaptive_bin_count(39) == 1
    assert adaptive_bin_count(40) == 2
    assert adaptive_bin_count(10_000) == 10


@pytest.mark.parametrize(
    ("count", "max_bins", "min_samples_per_bin"),
    [(0, 10, 20), (-1, 10, 20), (10, 0, 20), (10, 10, 0)],
    ids=["zero-count", "negative-count", "zero-max-bins", "zero-min-samples"],
)
def test_adaptive_bin_count_rejects_non_positive_arguments(
    count: int, max_bins: int, min_samples_per_bin: int
) -> None:
    """件数、ビン数の上限、1 ビンあたりの件数のいずれかが 1 未満の場合に、ValueError になることの確認。"""
    with pytest.raises(ValueError, match="1 以上"):
        adaptive_bin_count(count, max_bins, min_samples_per_bin)


def test_noul_metrics_count_half_as_true() -> None:
    """Noul の正解率と選択的分類は、確率ちょうど 0.5 を真と判定する。"""
    records = [noul_record("n1", 0.5, True), noul_record("n2", 0.49, False)]

    assert compute_noul_metrics(records, num_bins=1).accuracy == pytest.approx(1.0)
    assert compute_selective_metrics(records).error_rate == pytest.approx(0.0)
