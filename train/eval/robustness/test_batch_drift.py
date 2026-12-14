"""バッチ間のずれの測定モジュールのユニットテスト。

サーバーを起動せず、バッチサイズに応じて確率をずらせる疑似の推論呼び出し関数で、
比較、合否の判定、質問セットの構造を検証する。
"""

from collections.abc import Callable
from typing import Any

import pytest

from eval.harness.collect_model_outputs import collect_outputs
from eval.robustness.batch_drift import (
    BatchDriftCriteria,
    _decision,
    compare_runs,
    format_reports,
    run_drift_test,
)
from eval.robustness.batch_drift_cases import QUESTIONS_PER_STATE, build_drift_items


def make_server(
    shift: Callable[[int], float] = lambda batch_size: 0.0,
    flip_route_at: int | None = None,
) -> Callable[[dict[str, Any]], tuple[int, Any]]:
    """バッチサイズに応じて確率をずらす、疑似の推論呼び出し関数を作る。

    Args:
        shift (Callable[[int], float]): バッチサイズから、確率に加える量を返す関数。
        flip_route_at (int | None): このバッチサイズ以上で、`route` を変える。
    """

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        size = len(payload["questions"])
        delta = shift(size)
        route = "confirm" if flip_route_at and size >= flip_route_at else "auto_execute"
        gating = {"route": route, "confidence": 0.9, "is_ood": False, "energy": -1.0}
        answers: dict[str, Any] = {}
        for key, question in payload["questions"].items():
            kind = question["type"]
            if kind == "choice":
                names = list(question["criteria"])
                probabilities = [0.7 + delta, 0.3 - delta, 0.0, 0.0]
                answers[key] = {
                    "type": "choice",
                    "choice": names[0],
                    "probabilities": dict(zip(names, probabilities, strict=True)),
                    "gating": gating,
                    "logits": [1.0 + delta, 0.0],
                }
            elif kind == "score":
                stages = len(question["criteria"])
                values = [0.1 / stages] * stages
                values[-1] = 1.0 - sum(values[:-1]) - delta
                values[0] += delta
                answers[key] = {
                    "type": "score",
                    "score": 1.0,
                    "legend": {str(i): f"段階{i}" for i in range(stages)},
                    "probabilities": {str(i): v for i, v in enumerate(values)},
                    "gating": gating,
                    "logits": [0.0] * stages,
                }
            else:
                answers[key] = {
                    "type": "noul",
                    "noul": 0.8 + delta,
                    "gating": gating,
                    "logits": [0.0, 1.0],
                }
        return 200, {"answers": answers}

    return query


def test_drift_items_have_mixed_types_for_every_batch_size() -> None:
    """どのバッチサイズでも、2 問以上の組に型が混ざる質問セットであることを確認。"""
    items = build_drift_items()
    records = list(collect_outputs(make_server(), items, batch_size=1))
    assert len(records) == len(items)
    for size in range(2, QUESTIONS_PER_STATE + 1):
        batched = list(collect_outputs(make_server(), items, batch_size=size))
        report = compare_runs(records, batched, size)
        assert report.mixed_groups > 0, f"batch_size={size}"


def test_drift_items_have_valid_labels() -> None:
    """全質問に、型に合った正解ラベルが付き、id が一意であることを確認。"""
    items = build_drift_items()
    assert len({item.item_id for item in items}) == len(items)
    for item in items:
        kind = item.question["type"]
        if kind == "choice":
            assert item.label in item.question["criteria"], item.item_id
        elif kind == "score":
            assert item.label in range(len(item.question["criteria"])), item.item_id
        else:
            assert isinstance(item.label, bool), item.item_id


def test_no_drift_passes_all_criteria() -> None:
    """ずれが無い場合に、全バッチサイズで合格することを確認。"""
    _, _, reports = run_drift_test(make_server(), build_drift_items())
    assert [r.batch_size for r in reports] == [2, 3, 4, 5, 6, 7, 8]
    for report in reports:
        assert report.passed, report.failures
        assert report.argmax_agreement == 1.0
        assert report.max_probability_diff == 0.0
        assert report.max_logit_diff == 0.0
        assert report.unmatched == 0


def test_small_probability_drift_is_reported_but_within_criteria() -> None:
    """基準内の確率のずれは、最大差に現れるが合格することを確認。"""
    server = make_server(shift=lambda size: 0.001 * (size - 1))
    _, _, reports = run_drift_test(server, build_drift_items(), [2, 4])
    assert all(r.passed for r in reports), [r.failures for r in reports]
    assert reports[0].max_probability_diff == pytest.approx(0.001)
    assert reports[1].max_probability_diff == pytest.approx(0.003)
    assert reports[1].max_logit_diff == pytest.approx(0.003)


def test_large_probability_drift_fails() -> None:
    """確率の最大差が上限を超えると不合格になることを確認。"""
    server = make_server(shift=lambda size: 0.02 if size > 1 else 0.0)
    _, _, reports = run_drift_test(server, build_drift_items(), [2])
    assert not reports[0].passed
    assert any("確率の最大差" in failure for failure in reports[0].failures)


def test_argmax_flip_fails() -> None:
    """判定が入れ替わると、一致率が下がり不合格になることを確認。"""
    server = make_server(shift=lambda size: -0.4 if size > 1 else 0.0)
    _, _, reports = run_drift_test(server, build_drift_items(), [2])
    assert reports[0].argmax_agreement is not None
    assert reports[0].argmax_agreement < 1.0
    assert any("一致率" in failure for failure in reports[0].failures)


def test_gating_flip_fails() -> None:
    """route の反転が 1 件でもあれば不合格になることを確認。"""
    server = make_server(flip_route_at=2)
    _, _, reports = run_drift_test(server, build_drift_items(), [2])
    assert reports[0].route_flips > 0
    assert reports[0].ood_flips == 0
    assert any("ゲーティング" in failure for failure in reports[0].failures)


def test_ece_diff_is_measured_per_type() -> None:
    """型ごと、Score は段階数ごとに ECE の差を出すことを確認。"""
    server = make_server(shift=lambda size: 0.001 * (size - 1))
    _, _, reports = run_drift_test(server, build_drift_items(), [4])
    assert set(reports[0].ece_diffs) == {"choice", "noul", "score_m5", "score_m3"}


def test_ece_diff_criterion_can_fail_alone() -> None:
    """ECE の差の上限を極端に小さくすると、他の基準を満たしても不合格になることを確認。"""
    server = make_server(shift=lambda size: 0.001 * (size - 1))
    criteria = BatchDriftCriteria(max_ece_diff=1e-9)
    _, _, reports = run_drift_test(server, build_drift_items(), [4], criteria)
    assert [("ECE の差" in f) for f in reports[0].failures] == [True]


def test_failed_record_makes_report_fail() -> None:
    """片方で失敗した質問があると、比較できない件数に数えて不合格にすることを確認。"""
    items = build_drift_items()
    baseline = list(collect_outputs(make_server(), items, batch_size=1))
    batched = list(collect_outputs(make_server(), items, batch_size=2))
    batched[0] = {**batched[0], "status": "error"}
    report = compare_runs(baseline, batched, 2)
    assert report.unmatched == 1
    assert report.count == len(items) - 1
    assert not report.passed


def test_run_drift_test_rejects_single_batch_size() -> None:
    """バッチサイズ 1 は基準と同じため、比較対象に指定できないことを確認。"""
    with pytest.raises(ValueError, match="2 以上"):
        run_drift_test(make_server(), build_drift_items(), [1, 2])


def test_format_reports_lists_failures() -> None:
    """整形した結果に、合否と不合格の理由が含まれることを確認。"""
    server = make_server(flip_route_at=2)
    _, _, reports = run_drift_test(server, build_drift_items(), [2])
    text = format_reports(reports)
    assert "不合格" in text
    assert "ゲーティング" in text


@pytest.mark.parametrize(("probability", "expected"), [(0.5, True), (0.49, False)])
def test_noul_decision_counts_half_as_true(probability: float, expected: bool) -> None:
    """Noul の判定は、確率ちょうど 0.5 を真とする。"""
    assert _decision({"type": "noul", "probability": probability}) is expected
