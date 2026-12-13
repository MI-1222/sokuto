"""他実装との比較に使う指標の関数のユニットテスト。"""

import math

import pytest

from eval.external.external_metrics import (
    LatencySummary,
    equal_width_ece,
    holm_adjust,
    multiclass_brier,
    signed_calibration_error,
    smooth_ece,
    summarize_latency,
    total_variation_distance,
    wilson_interval,
)


class TestWilsonInterval:
    """`wilson_interval` のテスト。"""

    @pytest.mark.parametrize(
        ("successes", "total", "expected"),
        [
            # z = 1.959964 として式から手で求めた値。
            (50, 100, (0.403832, 0.596168)),
            (0, 10, (0.0, 0.277533)),
            (10, 10, (0.722467, 1.0)),
            (1, 1, (0.206549, 1.0)),
        ],
        ids=["half", "zero_successes", "all_successes", "single_trial"],
    )
    def test_matches_formula(
        self, successes: int, total: int, expected: tuple[float, float]
    ) -> None:
        """区間の下限と上限が、Wilson の式の値と一致することを確かめる。"""
        lower, upper = wilson_interval(successes, total)
        assert lower == pytest.approx(expected[0], abs=1e-6)
        assert upper == pytest.approx(expected[1], abs=1e-6)

    def test_wider_for_higher_confidence(self) -> None:
        """信頼水準を上げると、区間が広がることを確かめる。"""
        narrow = wilson_interval(30, 60, confidence=0.90)
        wide = wilson_interval(30, 60, confidence=0.99)
        assert wide[0] < narrow[0]
        assert wide[1] > narrow[1]

    @pytest.mark.parametrize(
        ("successes", "total", "confidence"),
        [(0, 0, 0.95), (-1, 10, 0.95), (11, 10, 0.95), (5, 10, 0.0), (5, 10, 1.0)],
        ids=[
            "zero_total",
            "negative",
            "over_total",
            "confidence_zero",
            "confidence_one",
        ],
    )
    def test_rejects_invalid_input(
        self, successes: int, total: int, confidence: float
    ) -> None:
        """範囲外の件数と信頼水準を ValueError にすることを確かめる。"""
        with pytest.raises(ValueError):
            wilson_interval(successes, total, confidence=confidence)


class TestHolmAdjust:
    """`holm_adjust` のテスト。"""

    @pytest.mark.parametrize(
        ("p_values", "expected"),
        [
            ([0.01, 0.04, 0.03], [0.03, 0.06, 0.06]),
            ([0.5, 0.6], [1.0, 1.0]),
            ([0.02], [0.02]),
            ([0.0, 1.0], [0.0, 1.0]),
            ([], []),
        ],
        ids=["monotone_step_up", "capped_at_one", "single", "extremes", "empty"],
    )
    def test_adjusts_in_input_order(
        self, p_values: list[float], expected: list[float]
    ) -> None:
        """調整後の p 値を、入力と同じ順で返すことを確かめる。"""
        assert holm_adjust(p_values) == pytest.approx(expected)

    @pytest.mark.parametrize(
        "p_values", [[-0.1], [1.5], [math.nan]], ids=["negative", "over_one", "nan"]
    )
    def test_rejects_invalid_p_value(self, p_values: list[float]) -> None:
        """0 以上 1 以下でない p 値を ValueError にすることを確かめる。"""
        with pytest.raises(ValueError):
            holm_adjust(p_values)


class TestSmoothEce:
    """`smooth_ece` のテスト。"""

    @pytest.mark.parametrize(
        ("confidences", "outcomes", "bandwidth", "expected"),
        [
            ([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0], 0.1, 0.0),
            ([1.0, 1.0], [True, True], 0.1, 0.0),
            ([0.9, 0.9, 0.9], [0, 0, 0], 0.1, 0.9),
            # 2 点が離れていてカーネルの重みが無視できる場合は、残差の絶対値の平均になる。
            ([0.25, 0.75], [0, 1], 0.01, 0.25),
            # 幅が十分に大きい場合は、残差の平均の絶対値になる。
            ([0.25, 0.75], [1, 1], 1e6, 0.5),
        ],
        ids=[
            "calibrated_single_point",
            "confident_and_correct",
            "confident_and_wrong",
            "narrow_kernel",
            "wide_kernel",
        ],
    )
    def test_matches_definition(
        self,
        confidences: list[float],
        outcomes: list[float],
        bandwidth: float,
        expected: float,
    ) -> None:
        """カーネルの幅の両極端で、定義から求めた値と一致することを確かめる。"""
        assert smooth_ece(confidences, outcomes, bandwidth=bandwidth) == pytest.approx(
            expected, abs=1e-9
        )

    def test_intermediate_bandwidth(self) -> None:
        """中間の幅で、重み付きの平滑化の値と一致することを確かめる。

        確信度 0.4 と 0.6、結果 1 と 0 で、σ = 0.2 のとき、互いの重みは exp(-0.2² / (2 × 0.2²)) = exp(-0.5) である。
        残差は 0.6 と -0.6 で、各点の平滑化した残差の絶対値は 0.6 (1 - w) / (1 + w) になる。
        """
        weight = math.exp(-0.5)
        expected = 0.6 * (1 - weight) / (1 + weight)
        assert smooth_ece([0.4, 0.6], [1, 0], bandwidth=0.2) == pytest.approx(
            expected, abs=1e-12
        )

    @pytest.mark.parametrize(
        ("confidences", "outcomes", "bandwidth"),
        [
            ([], [], 0.1),
            ([0.5], [1, 0], 0.1),
            ([1.5], [1], 0.1),
            ([-0.1], [0], 0.1),
            ([math.nan], [1], 0.1),
            ([0.5], [0.5], 0.1),
            ([0.5], [1], 0.0),
        ],
        ids=[
            "empty",
            "length_mismatch",
            "confidence_over_one",
            "confidence_negative",
            "confidence_nan",
            "outcome_not_binary",
            "bandwidth_zero",
        ],
    )
    def test_rejects_invalid_input(
        self, confidences: list[float], outcomes: list[float], bandwidth: float
    ) -> None:
        """不正な入力を ValueError にすることを確かめる。"""
        with pytest.raises(ValueError):
            smooth_ece(confidences, outcomes, bandwidth=bandwidth)


class TestEqualWidthEce:
    """`equal_width_ece` のテスト。"""

    def test_lower_edge_of_first_bin_is_closed(self) -> None:
        """確信度 0 が先頭の区間に入ることを確かめる。"""
        assert equal_width_ece([0.0, 1.0], [0, 1], num_bins=2) == pytest.approx(0.0)

    def test_inner_boundary_belongs_to_lower_bin(self) -> None:
        """区間の境界の値が、下側の区間に入ることを確かめる。

        区間は [0, 0.5] と (0.5, 1]。0.5 は下側に入り、0.5 × |0.5 - 1| + 0.5 × |0.75 - 0| = 0.625 になる。
        上側に入れると 0.125 になる。
        """
        assert equal_width_ece([0.5, 0.75], [1, 0], num_bins=2) == pytest.approx(0.625)

    def test_skips_empty_bins(self) -> None:
        """空の区間を無視し、件数の割合で重みを付けることを確かめる。"""
        value = equal_width_ece([0.95, 0.95, 0.95, 0.15], [1, 1, 0, 0], num_bins=10)
        expected = 0.75 * abs(0.95 - 2 / 3) + 0.25 * abs(0.15 - 0.0)
        assert value == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("confidences", "outcomes", "num_bins"),
        [([], [], 10), ([0.5], [1], 0), ([1.2], [1], 10), ([0.5, 0.5], [1], 10)],
        ids=["empty", "zero_bins", "out_of_range", "length_mismatch"],
    )
    def test_rejects_invalid_input(
        self, confidences: list[float], outcomes: list[float], num_bins: int
    ) -> None:
        """不正な入力を ValueError にすることを確かめる。"""
        with pytest.raises(ValueError):
            equal_width_ece(confidences, outcomes, num_bins=num_bins)


class TestSignedCalibrationError:
    """`signed_calibration_error` のテスト。"""

    @pytest.mark.parametrize(
        ("confidences", "outcomes", "expected"),
        [
            ([0.75, 0.75], [1, 0], 0.25),
            ([0.25, 0.25], [1, 1], -0.75),
            ([0.5], [False], 0.5),
        ],
        ids=["overconfident", "underconfident", "bool_outcome"],
    )
    def test_matches_definition(
        self, confidences: list[float], outcomes: list[float], expected: float
    ) -> None:
        """確信度の平均から正解率を引いた値と一致することを確かめる。"""
        assert signed_calibration_error(confidences, outcomes) == pytest.approx(
            expected
        )

    def test_rejects_empty_input(self) -> None:
        """空の入力を ValueError にすることを確かめる。"""
        with pytest.raises(ValueError):
            signed_calibration_error([], [])


class TestMulticlassBrier:
    """`multiclass_brier` のテスト。"""

    @pytest.mark.parametrize(
        ("probabilities", "labels", "expected"),
        [
            ([[1.0, 0.0], [0.5, 0.5]], [0, 1], 0.25),
            ([[0.0, 1.0]], [0], 2.0),
            ([[0.5, 0.25, 0.25], [1.0, 0.0]], [0, 0], 0.1875),
        ],
        ids=["two_options", "worst", "ragged_rows"],
    )
    def test_matches_definition(
        self, probabilities: list[list[float]], labels: list[int], expected: float
    ) -> None:
        """定義の式の値と一致することを確かめる。"""
        assert multiclass_brier(probabilities, labels) == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("probabilities", "labels"),
        [
            ([], []),
            ([[0.5, 0.5]], [2]),
            ([[0.5, 0.5]], [-1]),
            ([[]], [0]),
            ([[1.0]], [0, 0]),
        ],
        ids=["empty", "label_over", "label_negative", "empty_row", "length_mismatch"],
    )
    def test_rejects_invalid_input(
        self, probabilities: list[list[float]], labels: list[int]
    ) -> None:
        """不正な入力を ValueError にすることを確かめる。"""
        with pytest.raises(ValueError):
            multiclass_brier(probabilities, labels)


class TestTotalVariationDistance:
    """`total_variation_distance` のテスト。"""

    @pytest.mark.parametrize(
        ("first", "second", "expected"),
        [
            ({"a": 0.5, "b": 0.5}, {"a": 1.0, "b": 0.0}, 0.5),
            ({"a": 0.25, "b": 0.75}, {"b": 0.75, "a": 0.25}, 0.0),
            ({"a": 1.0, "b": 0.0}, {"a": 0.0, "b": 1.0}, 1.0),
        ],
        ids=["half", "same_in_other_order", "disjoint"],
    )
    def test_matches_definition(
        self, first: dict[str, float], second: dict[str, float], expected: float
    ) -> None:
        """差の絶対値の和の半分と一致し、ラベルの並びに依存しないことを確かめる。"""
        assert total_variation_distance(first, second) == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("first", "second"),
        [({"a": 1.0}, {"b": 1.0}), ({}, {})],
        ids=["different_labels", "empty"],
    )
    def test_rejects_invalid_input(
        self, first: dict[str, float], second: dict[str, float]
    ) -> None:
        """ラベルの集合が違う場合と空の場合を ValueError にすることを確かめる。"""
        with pytest.raises(ValueError):
            total_variation_distance(first, second)


class TestSummarizeLatency:
    """`summarize_latency` のテスト。"""

    def test_uses_linear_interpolation(self) -> None:
        """1〜100 の値で、線形補間のパーセンタイルを返すことを確かめる。"""
        summary = summarize_latency([float(value) for value in range(1, 101)])
        assert (summary.count, summary.p50_ms, summary.max_ms, summary.mean_ms) == (
            100,
            50.5,
            100.0,
            50.5,
        )
        assert summary.p95_ms == pytest.approx(95.05)

    def test_single_value(self) -> None:
        """1 件だけの場合、すべての値がその値になることを確かめる。"""
        assert summarize_latency([12.5]) == LatencySummary(1, 12.5, 12.5, 12.5, 12.5)

    def test_rejects_empty_input(self) -> None:
        """空の入力を ValueError にすることを確かめる。"""
        with pytest.raises(ValueError):
            summarize_latency([])
