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


def test_bundled_contrast_sets_are_flagged_as_minimum_line() -> None:
    """同梱の 60 組が、最低ラインとしてのみ有効と判定されることの確認。"""
    result = CounterfactualEvaluator().evaluate_directory(CONTRAST_DIR, simulated=True)
    assert result.overall_total_pairs == 60
    assert result.required_pairs_for_target == 149
    assert result.is_minimum_line_only is True
    errors = result.overall_total_pairs - round(
        result.overall_dag_pair_consistency * result.overall_total_pairs
    )
    assert result.dag_misapplication_upper_95 == pytest.approx(
        misapplication_upper_bound(errors, 60)
    )
    assert result.dag_misapplication_upper_95 > 0.02
    as_dict = result.to_dict()
    assert as_dict["is_minimum_line_only"] is True
    assert as_dict["required_pairs_for_target"] == 149
    assert as_dict["dag_misapplication_upper_95"] == pytest.approx(
        result.dag_misapplication_upper_95
    )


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
