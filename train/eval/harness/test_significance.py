"""有意差と信頼区間の共通関数のユニットテスト。"""

from typing import cast

import numpy as np
import pytest
from scipy import stats

from eval.harness.significance import (
    ConfidenceInterval,
    bootstrap_interval,
    bootstrap_intervals,
    mcnemar_test,
)


class TestMcNemarTest:
    """`mcnemar_test` のテスト。"""

    def test_counts_discordant_pairs(self) -> None:
        a = [True, True, True, False, False, False]
        b = [True, False, False, True, False, False]
        result = mcnemar_test(a, b)
        assert (result.both_correct, result.both_wrong) == (1, 2)
        assert (result.only_a_correct, result.only_b_correct) == (2, 1)
        assert result.num_pairs == 6
        assert result.num_discordant == 3

    def test_p_value_matches_exact_binomial_test(self) -> None:
        a = [True] * 9 + [False] * 1 + [True] * 5
        b = [False] * 9 + [True] * 1 + [True] * 5
        result = mcnemar_test(a, b)
        assert result.only_a_correct == 9
        assert result.only_b_correct == 1
        assert result.p_value == pytest.approx(stats.binomtest(1, 10, 0.5).pvalue)
        assert result.p_value == pytest.approx(0.021484375)

    def test_p_value_is_symmetric_in_a_and_b(self) -> None:
        a = np.array([True, True, False, True, False, True, True, True])
        b = np.array([False, False, False, True, True, False, False, True])
        assert mcnemar_test(a, b).p_value == mcnemar_test(b, a).p_value

    def test_p_value_is_one_without_discordant_pairs(self) -> None:
        result = mcnemar_test([True, False, True], [True, False, True])
        assert result.p_value == 1.0
        assert result.num_discordant == 0

    def test_p_value_is_one_for_balanced_discordance(self) -> None:
        result = mcnemar_test([True, False], [False, True])
        assert result.p_value == 1.0

    def test_rejects_length_mismatch(self) -> None:
        with pytest.raises(ValueError, match="同じ長さ"):
            mcnemar_test([True, False], [True])

    def test_rejects_empty_input(self) -> None:
        with pytest.raises(ValueError, match="問題がありません"):
            mcnemar_test([], [])


class TestBootstrapInterval:
    """`bootstrap_interval` と `bootstrap_intervals` のテスト。"""

    def test_interval_contains_point_estimate(self) -> None:
        values = np.array([0.0, 1.0] * 50)
        interval = bootstrap_interval(
            values.size, lambda idx: float(values[idx].mean()), num_resamples=500
        )
        assert isinstance(interval, ConfidenceInterval)
        assert interval.estimate == pytest.approx(0.5)
        assert interval.lower < 0.5 < interval.upper
        assert interval.confidence == 0.95
        assert interval.num_resamples == 500

    def test_interval_width_is_close_to_normal_approximation(self) -> None:
        values = np.array([0.0, 1.0] * 500)
        interval = bootstrap_interval(
            values.size, lambda idx: float(values[idx].mean()), num_resamples=2000
        )
        assert interval is not None
        expected_half_width = 1.96 * 0.5 / np.sqrt(values.size)
        assert (interval.upper - interval.lower) / 2 == pytest.approx(
            expected_half_width, rel=0.15
        )

    def test_interval_widens_as_samples_shrink(self) -> None:
        def width(size: int) -> float:
            values = np.array([0.0, 1.0] * (size // 2))
            interval = bootstrap_interval(
                values.size, lambda idx: float(values[idx].mean())
            )
            assert interval is not None
            return interval.upper - interval.lower

        assert width(10) > width(100) > width(1000)

    def test_same_seed_gives_same_result(self) -> None:
        values = np.arange(30, dtype=np.float64)

        def run(seed: int) -> ConfidenceInterval | None:
            return bootstrap_interval(
                values.size, lambda idx: float(values[idx].mean()), seed=seed
            )

        assert run(1) == run(1)
        assert run(1) != run(2)

    def test_higher_confidence_gives_wider_interval(self) -> None:
        values = np.arange(40, dtype=np.float64)

        def run(confidence: float) -> ConfidenceInterval | None:
            return bootstrap_interval(
                values.size,
                lambda idx: float(values[idx].mean()),
                confidence=confidence,
            )

        narrow, wide = run(0.8), run(0.99)
        assert narrow is not None and wide is not None
        assert wide.upper - wide.lower > narrow.upper - narrow.lower

    def test_paired_difference_interval_excludes_zero(self) -> None:
        a = np.array([True] * 90 + [False] * 10)
        b = np.array([True] * 60 + [False] * 40)
        interval = bootstrap_interval(
            a.size, lambda idx: float(a[idx].mean() - b[idx].mean())
        )
        assert interval is not None
        assert interval.estimate == pytest.approx(0.3)
        assert interval.lower > 0.0

    def test_undefined_resamples_are_excluded_from_count(self) -> None:
        labels = np.array([True] * 2 + [False] * 18)

        def statistic(idx: np.ndarray) -> float | None:
            picked = labels[idx]
            # 正例が 1 件も無い再標本では指標を定義できない。
            return float(picked.mean()) if picked.any() else None

        interval = bootstrap_interval(labels.size, statistic, num_resamples=300)
        assert interval is not None
        assert interval.num_resamples < 300

    def test_undefined_estimate_gives_none(self) -> None:
        assert bootstrap_interval(5, lambda idx: None) is None

    def test_multiple_statistics_share_resamples(self) -> None:
        values = np.arange(20, dtype=np.float64)
        intervals = bootstrap_intervals(
            values.size,
            lambda idx: {
                "mean": float(values[idx].mean()),
                "double": float(2 * values[idx].mean()),
                "undefined": None,
            },
            num_resamples=100,
        )
        mean, double = intervals["mean"], intervals["double"]
        assert mean is not None and double is not None
        assert double.lower == pytest.approx(2 * mean.lower)
        assert double.upper == pytest.approx(2 * mean.upper)
        assert intervals["undefined"] is None

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"num_samples": 0}, "標本の数"),
            ({"num_resamples": 0}, "再標本化の回数"),
            ({"confidence": 1.0}, "信頼水準"),
            ({"confidence": 0.0}, "信頼水準"),
        ],
    )
    def test_rejects_out_of_range_arguments(
        self, kwargs: dict[str, float], message: str
    ) -> None:
        arguments: dict[str, float] = {
            "num_samples": 5,
            "num_resamples": 10,
            "confidence": 0.95,
        } | kwargs
        with pytest.raises(ValueError, match=message):
            bootstrap_interval(
                int(arguments["num_samples"]),
                lambda idx: 0.0,
                num_resamples=int(arguments["num_resamples"]),
                confidence=arguments["confidence"],
            )


class TestEdgeCases:
    """境界とエラー経路のテスト。"""

    def test_interval_is_none_when_all_resamples_are_undefined(self) -> None:
        def statistic(idx: np.ndarray) -> float | None:
            return 1.0 if idx.tolist() == list(range(5)) else None

        assert bootstrap_interval(5, statistic, num_resamples=20) is None

    def test_single_sample_collapses_to_a_point(self) -> None:
        interval = bootstrap_interval(1, lambda idx: float(idx.sum()), num_resamples=10)
        assert interval is not None
        assert interval.lower == interval.upper == interval.estimate == 0.0

    def test_constant_sample_collapses_to_a_point(self) -> None:
        values = np.full(20, 0.7)
        interval = bootstrap_interval(20, lambda idx: float(values[idx].mean()))
        assert interval is not None
        assert interval.lower == pytest.approx(0.7)
        assert interval.upper == pytest.approx(0.7)

    def test_percentiles_match_manual_quantiles(self) -> None:
        values = np.arange(10, dtype=np.float64)
        interval = bootstrap_interval(
            10, lambda idx: float(values[idx].mean()), num_resamples=200, seed=7
        )
        rng = np.random.default_rng(7)
        means = [values[rng.integers(0, 10, size=10)].mean() for _ in range(200)]
        assert interval is not None
        assert interval.lower == pytest.approx(np.quantile(means, 0.025))
        assert interval.upper == pytest.approx(np.quantile(means, 0.975))

    def test_unknown_or_missing_keys_in_resamples_are_ignored(self) -> None:
        calls = {"count": 0}

        def statistics(idx: np.ndarray) -> dict[str, float | None]:
            calls["count"] += 1
            if calls["count"] == 1:
                return {"a": 1.0, "b": 2.0}
            return {"a": 1.0, "extra": 3.0}

        intervals = bootstrap_intervals(4, statistics, num_resamples=5)
        assert set(intervals) == {"a", "b"}
        assert intervals["a"] is not None
        assert intervals["b"] is None

    @pytest.mark.parametrize(
        "values", [[1, 0, 1], [0.0, 1.0, 0.5], ["True", "False", "True"], [2, 0, 1]]
    )
    def test_mcnemar_rejects_non_boolean_input(self, values: list) -> None:
        with pytest.raises(TypeError, match="真偽値"):
            mcnemar_test(values, [True, False, True])
        with pytest.raises(TypeError, match="correct_b"):
            mcnemar_test([True, False, True], values)

    def test_mcnemar_rejects_two_dimensional_input(self) -> None:
        # 実行時の次元検査を確かめるため、型の宣言に反する 2 次元の列を渡す。
        two_dimensional = cast("list[bool]", [[True, False]])
        with pytest.raises(ValueError, match="1 次元"):
            mcnemar_test(two_dimensional, two_dimensional)

    def test_mcnemar_accepts_numpy_bool_arrays(self) -> None:
        a = np.array([True, True, False], dtype=np.bool_)
        b = np.array([False, False, False], dtype=np.bool_)
        result = mcnemar_test(a, b)
        assert (result.only_a_correct, result.only_b_correct) == (2, 0)
        assert result.p_value == pytest.approx(0.5)

    def test_mcnemar_p_value_stays_in_unit_interval(self) -> None:
        for only_a in range(12):
            for only_b in range(12):
                a = [True] * only_a + [False] * only_b
                b = [False] * only_a + [True] * only_b
                if not a:
                    continue
                assert 0.0 <= mcnemar_test(a, b).p_value <= 1.0

    def test_mcnemar_large_sample_detects_strong_bias(self) -> None:
        a = [True] * 200 + [False] * 20
        b = [False] * 200 + [True] * 20
        assert mcnemar_test(a, b).p_value < 1e-10
