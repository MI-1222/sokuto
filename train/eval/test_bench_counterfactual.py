"""対照セットの規模と誤適用率の片側上限に関するテスト。"""

from pathlib import Path

import pytest

from eval.bench_counterfactual import (
    CounterfactualEvaluator,
    is_minimum_line_only_for,
    misapplication_upper_bound,
    required_pairs_for_target,
)

CONTRAST_DIR = Path(__file__).resolve().parent / "contrast_sets"


def test_upper_bound_with_zero_errors_matches_closed_form() -> None:
    """誤り 0 件の上限が 1-(1-信頼水準)^(1/N) と一致することの確認。"""
    assert misapplication_upper_bound(0, 60) == pytest.approx(
        1 - 0.05 ** (1 / 60), abs=1e-9
    )
    assert misapplication_upper_bound(0, 60) > 0.02


def test_upper_bound_handles_edges() -> None:
    """組数 0 と全件誤りで 1.0 を返し、範囲外の誤り数を拒否することの確認。"""
    assert misapplication_upper_bound(0, 0) == 1.0
    assert misapplication_upper_bound(5, 5) == 1.0
    with pytest.raises(ValueError):
        misapplication_upper_bound(6, 5)
    with pytest.raises(ValueError):
        misapplication_upper_bound(-1, 5)


def test_required_pairs_for_target_is_minimal() -> None:
    """誤り 0 件で上限が 2% 未満になる最小の組数が 149 であることの確認。"""
    needed = required_pairs_for_target()
    assert needed == 149
    assert misapplication_upper_bound(0, needed) < 0.02
    assert misapplication_upper_bound(0, needed - 1) >= 0.02


def test_required_pairs_with_one_allowed_error_is_minimal() -> None:
    """誤り 1 件を許容するときの最小の組数が 236 であることの確認。"""
    needed = required_pairs_for_target(max_errors=1)
    assert needed == 236
    assert misapplication_upper_bound(1, needed) < 0.02
    assert misapplication_upper_bound(1, needed - 1) >= 0.02


def test_bundled_contrast_sets_reach_required_pairs() -> None:
    """同梱の対照セットが、誤り 0 件で上限が 2% を下回る組数を備えることの確認。"""
    result = CounterfactualEvaluator().evaluate_directory(CONTRAST_DIR, simulated=True)
    assert result.required_pairs_for_target == 149
    assert result.overall_total_pairs >= result.required_pairs_for_target
    assert set(result.domain_results) == {
        "banking_fee",
        "ec_return",
        "security_triage",
    }
    errors = result.overall_total_pairs - round(
        result.overall_dag_pair_consistency * result.overall_total_pairs
    )
    assert result.dag_misapplication_upper_95 == pytest.approx(
        misapplication_upper_bound(errors, result.overall_total_pairs)
    )
    assert result.is_minimum_line_only is (result.dag_misapplication_upper_95 >= 0.02)
    as_dict = result.to_dict()
    assert as_dict["required_pairs_for_target"] == 149
    assert as_dict["is_minimum_line_only"] is result.is_minimum_line_only


def test_upper_bound_with_errors_matches_beta_quantile() -> None:
    """誤りがある場合の上限が、手計算できる値と一致することの確認。"""
    # 1/60 の片側 95% 上限は約 7.66%、誤りが増えるほど上限も上がる。
    assert misapplication_upper_bound(1, 60) == pytest.approx(0.0766, abs=5e-4)
    assert misapplication_upper_bound(2, 60) > misapplication_upper_bound(1, 60)
    assert misapplication_upper_bound(1, 60, confidence=0.99) > (
        misapplication_upper_bound(1, 60, confidence=0.95)
    )


@pytest.mark.parametrize("confidence", [0.0, 1.0, 1.5, -0.1])
def test_invalid_confidence_is_rejected(confidence: float) -> None:
    """信頼水準が開区間 (0, 1) の外にあると拒否することの確認。"""
    with pytest.raises(ValueError):
        misapplication_upper_bound(0, 60, confidence=confidence)
    with pytest.raises(ValueError):
        required_pairs_for_target(confidence=confidence)


@pytest.mark.parametrize("target", [0.0, 1.0, -0.5])
def test_invalid_target_is_rejected(target: float) -> None:
    """目標が開区間 (0, 1) の外にあると拒否することの確認。"""
    with pytest.raises(ValueError):
        required_pairs_for_target(target=target)


def test_negative_max_errors_is_rejected() -> None:
    """許容する誤りが負だと拒否することの確認。"""
    with pytest.raises(ValueError):
        required_pairs_for_target(max_errors=-1)


@pytest.mark.parametrize(
    ("errors", "total", "expected"),
    [
        (0, 148, True),
        (0, 149, False),
        (0, 150, False),
        (1, 235, True),
        (1, 236, False),
        (1, 150, True),
        (0, 60, True),
    ],
)
def test_minimum_line_flag_follows_upper_bound(
    errors: int, total: int, expected: bool
) -> None:
    """最低ラインのみの扱いが、誤りの件数と組数に応じて切り替わることの確認。"""
    assert is_minimum_line_only_for(errors, total) is expected


def test_evaluate_directory_flag_matches_helper(tmp_path: Path) -> None:
    """`evaluate_directory` のフラグが、誤り件数と組数から求めた値と一致することの確認。"""
    import json

    source = json.loads((CONTRAST_DIR / "banking_fee.json").read_text(encoding="utf-8"))
    pairs = source["pairs"]
    source["pairs"] = [
        {**pairs[i % len(pairs)], "id": f"copy_{i:03d}"} for i in range(150)
    ]
    (tmp_path / "large.json").write_text(
        json.dumps(source, ensure_ascii=False), encoding="utf-8"
    )
    result = CounterfactualEvaluator().evaluate_directory(tmp_path, simulated=True)
    errors = 150 - round(result.overall_dag_pair_consistency * 150)
    assert result.overall_total_pairs == 150
    assert result.dag_misapplication_upper_95 == pytest.approx(
        misapplication_upper_bound(errors, 150)
    )
    assert result.is_minimum_line_only is is_minimum_line_only_for(errors, 150)


@pytest.mark.parametrize(
    ("errors", "expected_met"),
    [(0, True), (1, False)],
    ids=["no_errors", "one_error"],
)
def test_exit_criteria_follows_upper_bound(
    tmp_path: Path, errors: int, expected_met: bool
) -> None:
    """合否が点推定ではなく、片側上限が 2% 未満かで決まることの確認。

    実測の判定を模すため、DAG 実行器を差し替えて、誤りの件数を指定する。
    """
    import json

    class FixedExecutor:
        """先頭から `errors` 組だけ CF 側を誤答する DAG 実行器。"""

        def __init__(self, errors: int) -> None:
            self.errors = errors
            self.expected: dict[str, str] = {}

        def evaluate_monolithic(self, state: str, expected: str) -> bool:
            return True

        def execute_dag(self, dag: dict, state: str):
            class Result:
                steps_count = 1
                decision = self.expected.get(state, "")

            return Result()

    source = json.loads((CONTRAST_DIR / "banking_fee.json").read_text(encoding="utf-8"))
    base_pairs = source["pairs"][:50]
    executor = FixedExecutor(errors)
    for domain in ("a", "b", "c"):
        # State をドメインごとに一意にして、誤りを先頭ドメインの 1 組だけに限る。
        pairs = [
            {
                **pair,
                "base_state": f"{domain}:{pair['base_state']}",
                "cf_state": f"{domain}:{pair['cf_state']}",
            }
            for pair in base_pairs
        ]
        (tmp_path / f"{domain}.json").write_text(
            json.dumps(
                {**source, "domain": domain, "pairs": pairs}, ensure_ascii=False
            ),
            encoding="utf-8",
        )
        for i, pair in enumerate(pairs):
            executor.expected[pair["base_state"]] = pair["expected_base"]
            is_wrong = domain == "a" and i < errors
            executor.expected[pair["cf_state"]] = (
                "wrong" if is_wrong else pair["expected_cf"]
            )
    result = CounterfactualEvaluator().evaluate_directory(
        tmp_path, simulated=False, dag_executor=executor
    )
    assert result.overall_total_pairs == 150
    assert result.overall_dag_avg_latency_ms <= 40.0
    assert result.exit_criteria_met is expected_met
    assert result.is_minimum_line_only is (not expected_met)


def test_exit_criteria_fails_when_latency_exceeds_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """誤り 0 件でも、平均遅延が 40ms を超えると不合格になることの確認。"""
    import json
    import types

    from eval import bench_counterfactual

    clock = {"now": 0.0}

    def slow_counter() -> float:
        clock["now"] += 0.1
        return clock["now"]

    monkeypatch.setattr(
        bench_counterfactual,
        "time",
        types.SimpleNamespace(perf_counter=slow_counter),
    )

    source = json.loads((CONTRAST_DIR / "banking_fee.json").read_text(encoding="utf-8"))
    pairs = source["pairs"][:50]
    expected: dict[str, str] = {}
    for domain in ("a", "b", "c"):
        renamed = [
            {
                **pair,
                "base_state": f"{domain}:{pair['base_state']}",
                "cf_state": f"{domain}:{pair['cf_state']}",
            }
            for pair in pairs
        ]
        for pair in renamed:
            expected[pair["base_state"]] = pair["expected_base"]
            expected[pair["cf_state"]] = pair["expected_cf"]
        (tmp_path / f"{domain}.json").write_text(
            json.dumps(
                {**source, "domain": domain, "pairs": renamed}, ensure_ascii=False
            ),
            encoding="utf-8",
        )

    class Executor:
        """常に正解を返す DAG 実行器。"""

        def evaluate_monolithic(self, state: str, expected_label: str) -> bool:
            return True

        def execute_dag(self, dag: dict, state: str):
            return types.SimpleNamespace(steps_count=1, decision=expected[state])

    result = CounterfactualEvaluator().evaluate_directory(
        tmp_path, simulated=False, dag_executor=Executor()
    )
    assert result.dag_misapplication_upper_95 < 0.02
    assert result.overall_dag_avg_latency_ms > 40.0
    assert result.exit_criteria_met is False
