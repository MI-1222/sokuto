"""`eval.suite.suite_metrics` のテスト。

期待値は、docstring の仕様から手で求めた値である。
"""

from __future__ import annotations

from typing import Any

import pytest

from eval.harness.metrics import (
    compute_choice_metrics,
    compute_noul_metrics,
    compute_selective_metrics,
)
from eval.score.score_business import format_business_summary, summarize_business
from eval.suite.suite_metrics import (
    DriftRow,
    QuartileBin,
    business_base_records,
    compare_records,
    confidence_quartiles,
    format_business_base,
    format_choice_condition_line,
    format_choice_k_line,
    format_drift_table,
    format_noul_line,
    format_quartile_line,
    group_by_condition,
)

CANDIDATES = ["a", "b", "c", "d", "e"]


def choice_record(
    record_id: str,
    top: float,
    label: str | None,
    *,
    status: str = "ok",
    meta: dict[str, Any] | None = None,
    route: str | None = None,
) -> dict[str, Any]:
    """候補 `a` の確率を `top`、残りを等分にした Choice の記録を作る。"""
    rest = (1.0 - top) / (len(CANDIDATES) - 1)
    record: dict[str, Any] = {
        "id": record_id,
        "status": status,
        "type": "choice",
        "candidates": list(CANDIDATES),
        "probabilities": [top] + [rest] * (len(CANDIDATES) - 1),
        "label": label,
        "meta": meta if meta is not None else {},
    }
    if route is not None:
        record["route"] = route
    return record


def noul_record(
    record_id: str, probability: float, label: bool | None, status: str = "ok"
) -> dict[str, Any]:
    """Noul の記録を作る。"""
    return {
        "id": record_id,
        "status": status,
        "type": "noul",
        "probability": probability,
        "label": label,
    }


def score_record(
    record_id: str, probabilities: list[float], label: int | None
) -> dict[str, Any]:
    """Score の記録を作る。"""
    return {
        "id": record_id,
        "status": "ok",
        "type": "score",
        "candidates": [str(i) for i in range(len(probabilities))],
        "probabilities": probabilities,
        "label": label,
    }


# --- group_by_condition ---


def test_group_by_condition_splits_by_candidates_and_condition() -> None:
    """候補数と条件の組で分け、組の中では元の順序を保つことを確かめる。"""
    records = [
        choice_record("1", 0.5, "a", meta={"num_candidates": 8, "condition": "full"}),
        choice_record("2", 0.5, "a", meta={"num_candidates": 16, "condition": "full"}),
        choice_record("3", 0.5, "a", meta={"num_candidates": 8, "condition": "none"}),
        choice_record("4", 0.5, "a", meta={"num_candidates": 8, "condition": "full"}),
    ]
    groups = group_by_condition(records)
    assert [r["id"] for r in groups[(8, "full")]] == ["1", "4"]
    assert [r["id"] for r in groups[(16, "full")]] == ["2"]
    assert [r["id"] for r in groups[(8, "none")]] == ["3"]
    assert len(groups) == 3


def test_group_by_condition_missing_meta_uses_none() -> None:
    """`meta` やキーが無い記録は、該当する要素を None とすることを確かめる。"""
    no_meta = choice_record("1", 0.5, "a")
    del no_meta["meta"]
    records = [
        no_meta,
        choice_record("2", 0.5, "a", meta={"condition": "full"}),
        choice_record("3", 0.5, "a", meta={"num_candidates": 8}),
    ]
    groups = group_by_condition(records)
    assert [r["id"] for r in groups[(None, None)]] == ["1"]
    assert [r["id"] for r in groups[(None, "full")]] == ["2"]
    assert [r["id"] for r in groups[(8, None)]] == ["3"]


def test_group_by_condition_empty() -> None:
    """記録が無い場合は空の対応を返すことを確かめる。"""
    assert group_by_condition([]) == {}


# --- confidence_quartiles ---


def test_confidence_quartiles_even_split() -> None:
    """8 件の異なる最大確率が 2 件ずつに分かれ、境界と正解率が仕様どおりになることを確かめる。

    最大確率 0.2〜0.9 の分位点は 0.375、0.55、0.725 である (線形補間)。
    """
    tops = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    labels = ["a", "a", "a", "b", "b", "b", "a", "a"]
    records = [
        choice_record(str(i), top, label)
        for i, (top, label) in enumerate(zip(tops, labels, strict=True))
    ]
    bins = confidence_quartiles(records)
    assert len(bins) == 4
    expected = [
        (0.2, 0.375, 1.0, 2),
        (0.375, 0.55, 0.5, 2),
        (0.55, 0.725, 0.0, 2),
        (0.725, 0.9, 1.0, 2),
    ]
    for actual, (lower, upper, accuracy, count) in zip(bins, expected, strict=True):
        assert actual.lower == pytest.approx(lower, abs=1e-12)
        assert actual.upper == pytest.approx(upper, abs=1e-12)
        assert actual.accuracy == pytest.approx(accuracy, abs=1e-12)
        assert actual.count == count


def test_confidence_quartiles_ties_go_to_lower_bin() -> None:
    """最大確率がすべて等しい場合、全件が最初の区間に入り、残りは空になることを確かめる。"""
    records = [choice_record(str(i), 0.6, "a") for i in range(4)]
    bins = confidence_quartiles(records)
    assert [b.count for b in bins] == [4, 0, 0, 0]
    assert bins[0].accuracy == pytest.approx(1.0)
    assert [b.accuracy for b in bins[1:]] == [None, None, None]
    for b in bins:
        assert b.lower == pytest.approx(0.6)
        assert b.upper == pytest.approx(0.6)


def test_confidence_quartiles_value_on_edge_goes_to_lower_bin() -> None:
    """分位点と等しい値と異なる値が混在する場合、等しい値が下の区間に入ることを確かめる。

    最大確率 [0.3, 0.5, 0.5, 0.5, 0.9] の分位点は 0.5、0.5、0.5 である。
    0.5 の 3 件は最初の区間、0.9 は最後の区間に入り、間の 2 区間は空になる。
    """
    tops = [0.3, 0.5, 0.5, 0.5, 0.9]
    labels = ["a", "a", "b", "b", "a"]
    records = [
        choice_record(str(i), top, label)
        for i, (top, label) in enumerate(zip(tops, labels, strict=True))
    ]
    bins = confidence_quartiles(records)
    assert [b.count for b in bins] == [4, 0, 0, 1]
    assert bins[0].accuracy == pytest.approx(0.5)
    assert bins[3].accuracy == pytest.approx(1.0)
    assert [(b.lower, b.upper) for b in bins] == [
        pytest.approx((0.3, 0.5)),
        pytest.approx((0.5, 0.5)),
        pytest.approx((0.5, 0.5)),
        pytest.approx((0.5, 0.9)),
    ]


def test_confidence_quartiles_uses_only_choice_records() -> None:
    """Choice 以外の記録 (Noul、Score) が混ざっても、Choice の記録だけを使うことを確かめる。"""
    records = [
        choice_record("choice", 0.6, "a"),
        noul_record("noul", 0.9, True),
        score_record("score", [0.1, 0.9], 1),
    ]
    bins = confidence_quartiles(records)
    assert sum(b.count for b in bins) == 1
    assert bins[0].lower == pytest.approx(0.6)


def test_confidence_quartiles_excludes_failed_and_unlabeled() -> None:
    """推論に失敗した記録と、正解の無い記録を除くことを確かめる。"""
    records = [
        choice_record("ok", 0.6, "a"),
        choice_record("error", 0.9, "a", status="error"),
        choice_record("no-label", 0.3, None),
    ]
    bins = confidence_quartiles(records)
    assert sum(b.count for b in bins) == 1
    assert bins[0].lower == pytest.approx(0.6)
    assert bins[-1].upper == pytest.approx(0.6)


@pytest.mark.parametrize(
    "records",
    [
        [],
        [choice_record("error", 0.9, "a", status="error")],
        [choice_record("no-label", 0.9, None)],
    ],
    ids=["empty", "only_failed", "only_unlabeled"],
)
def test_confidence_quartiles_without_usable_records_raises(
    records: list[dict[str, Any]],
) -> None:
    """使える記録が無い場合に ValueError を送出することを確かめる。"""
    with pytest.raises(ValueError):
        confidence_quartiles(records)


# --- business_base_records ---


def test_business_base_records_drops_reversed() -> None:
    """識別子が `-reversed` で終わる記録だけを除き、順序を保つことを確かめる。"""
    records = [
        {"id": "biz-1"},
        {"id": "biz-1-reversed"},
        {"id": "biz-reversed-2"},
        {"id": "biz-3"},
    ]
    assert [r["id"] for r in business_base_records(records)] == [
        "biz-1",
        "biz-reversed-2",
        "biz-3",
    ]


def test_business_base_records_keeps_records_without_id() -> None:
    """識別子の無い記録は反転と見なさずに残すことを確かめる。"""
    records: list[dict[str, Any]] = [{"meta": {}}]
    assert business_base_records(records) == records


def test_business_base_records_empty() -> None:
    """記録が無い場合は空を返すことを確かめる。"""
    assert business_base_records([]) == []


# --- compare_records ---


def test_compare_records_choice() -> None:
    """Choice の判定の一致率、確率の差、正解率を求めることを確かめる。"""
    a = [
        {
            "id": "1",
            "status": "ok",
            "type": "choice",
            "candidates": ["x", "y"],
            "probabilities": [0.7, 0.3],
            "label": "x",
        },
        {
            "id": "2",
            "status": "ok",
            "type": "choice",
            "candidates": ["x", "y"],
            "probabilities": [0.2, 0.8],
            "label": "y",
        },
    ]
    b = [
        {
            "id": "1",
            "status": "ok",
            "type": "choice",
            "candidates": ["x", "y"],
            "probabilities": [0.4, 0.6],
            "label": "x",
        },
        {
            "id": "2",
            "status": "ok",
            "type": "choice",
            "candidates": ["x", "y"],
            "probabilities": [0.2, 0.8],
            "label": "y",
        },
    ]
    row = compare_records("choice", a, b, same_items=True)
    assert row.name == "choice"
    assert row.count == 2
    assert row.same_items is True
    assert row.decision_agreement == pytest.approx(0.5)
    assert row.mean_abs_diff == pytest.approx(0.15)
    assert row.max_abs_diff == pytest.approx(0.3)
    assert row.accuracy_a == pytest.approx(1.0)
    assert row.accuracy_b == pytest.approx(0.5)


def test_compare_records_noul_threshold_and_distribution() -> None:
    """Noul は `p >= 0.5` を真とし、分布を `[1 - p, p]` と見なすことを確かめる。"""
    a = [noul_record("1", 0.5, True)]
    b = [noul_record("1", 0.4, True)]
    row = compare_records("noul", a, b, same_items=False)
    assert row.same_items is False
    assert row.decision_agreement == pytest.approx(0.0)
    assert row.mean_abs_diff == pytest.approx(0.1)
    assert row.max_abs_diff == pytest.approx(0.1)
    assert row.accuracy_a == pytest.approx(1.0)
    assert row.accuracy_b == pytest.approx(0.0)


def test_compare_records_score() -> None:
    """Score は最大確率の段階を判定とし、段階の添字の正解と比べることを確かめる。"""
    a = [score_record("1", [0.2, 0.5, 0.3], 1)]
    b = [score_record("1", [0.2, 0.3, 0.5], 1)]
    row = compare_records("score", a, b, same_items=True)
    assert row.decision_agreement == pytest.approx(0.0)
    assert row.mean_abs_diff == pytest.approx(0.4 / 3)
    assert row.max_abs_diff == pytest.approx(0.2)
    assert row.accuracy_a == pytest.approx(1.0)
    assert row.accuracy_b == pytest.approx(0.0)


def test_compare_records_ignores_unmatched_and_failed() -> None:
    """片方にしか無い記録と、どちらかが失敗した記録を除くことを確かめる。"""
    a = [
        noul_record("both", 0.9, True),
        noul_record("only-a", 0.9, True),
        noul_record("failed-b", 0.9, True),
        noul_record("failed-a", 0.9, True, status="error"),
    ]
    b = [
        noul_record("only-b", 0.1, True),
        noul_record("failed-b", 0.1, True, status="error"),
        noul_record("failed-a", 0.1, True),
        noul_record("both", 0.9, True),
    ]
    row = compare_records("noul", a, b, same_items=True)
    assert row.count == 1
    assert (row.excluded_a, row.excluded_b) == (3, 3)
    assert row.decision_agreement == pytest.approx(1.0)
    assert row.mean_abs_diff == pytest.approx(0.0)


def test_compare_records_without_labels_has_no_accuracy() -> None:
    """正解の無い記録だけの場合、正解率を None とすることを確かめる。"""
    a = [noul_record("1", 0.9, None)]
    b = [noul_record("1", 0.8, None)]
    row = compare_records("noul", a, b, same_items=True)
    assert row.accuracy_a is None
    assert row.accuracy_b is None


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ([], []),
        ([noul_record("1", 0.9, True)], [noul_record("2", 0.9, True)]),
        (
            [noul_record("1", 0.9, True, status="error")],
            [noul_record("1", 0.9, True)],
        ),
    ],
    ids=["empty", "no_common_id", "only_failed"],
)
def test_compare_records_without_pairs_raises(
    a: list[dict[str, Any]], b: list[dict[str, Any]]
) -> None:
    """対応の取れた記録が無い場合に ValueError を送出することを確かめる。"""
    with pytest.raises(ValueError):
        compare_records("noul", a, b, same_items=True)


def test_compare_records_length_mismatch_raises() -> None:
    """対応する記録の確率の数が異なる場合に ValueError を送出することを確かめる。"""
    a = [score_record("1", [0.5, 0.5], 0)]
    b = [score_record("1", [0.2, 0.3, 0.5], 0)]
    with pytest.raises(ValueError):
        compare_records("score", a, b, same_items=True)


def reordered(record: dict[str, Any]) -> dict[str, Any]:
    """候補と確率の並びを逆にした記録を作る。"""
    return {
        **record,
        "candidates": record["candidates"][::-1],
        "probabilities": record["probabilities"][::-1],
    }


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (
            [noul_record("1", 0.9, True), noul_record("1", 0.8, True)],
            [noul_record("1", 0.9, True)],
        ),
        (
            [noul_record("1", 0.9, True)],
            [noul_record("1", 0.9, True), noul_record("1", 0.1, True)],
        ),
        (
            [{**noul_record("1", 0.9, True), "id": None}],
            [{**noul_record("1", 0.9, True), "id": None}],
        ),
        (
            [choice_record("1", 0.7, "a")],
            [reordered(choice_record("1", 0.7, "a"))],
        ),
    ],
    ids=["duplicate_id_in_a", "duplicate_id_in_b", "missing_id", "candidate_order"],
)
def test_compare_records_ambiguous_pairs_raise(
    a: list[dict[str, Any]], b: list[dict[str, Any]]
) -> None:
    """識別子の重複・欠損と、候補の並びの違いを、黙って突き合わせずに ValueError とすることを確かめる。"""
    with pytest.raises(ValueError):
        compare_records("x", a, b, same_items=False)


# --- 表示 ---


def test_format_quartile_line() -> None:
    """区間の表記と、記録の無い区間の `-` を確かめる。"""
    bins = [
        QuartileBin(0.21, 0.55, 0.767, 193),
        QuartileBin(0.55, 0.69, None, 0),
    ]
    assert (
        format_quartile_line("full", bins)
        == "full [0.21,0.55] 0.767 (n=193) / [0.55,0.69] - (n=0)"
    )


def test_format_drift_table() -> None:
    """見出し、結果の行、記録の無い評価の行を確かめる。"""
    rows: list[DriftRow | tuple[str, str]] = [
        DriftRow("noul", 60, 2, 0, True, 1.0, 0.008, 0.041, 0.583, None),
        ("ood_far", "記録なし"),
    ]
    expected = (
        "評価\t件数\t除外A/B\t入力一致\t判定一致\t確率差平均\t確率差最大\t正解率A\t正解率B\n"
        "noul\t60\t2/0\tyes\t1.000\t0.0080\t0.041\t0.583\t-\n"
        "ood_far\t(記録なし)"
    )
    assert format_drift_table(rows) == expected


def test_format_drift_table_marks_different_items() -> None:
    """入力が一致しない場合に `NO` と書くことを確かめる。"""
    rows: list[DriftRow | tuple[str, str]] = [
        DriftRow("score_jsts", 1457, 0, 0, False, 0.9, 0.01, 0.03, 0.5, 0.5)
    ]
    assert format_drift_table(rows).splitlines()[1].split("\t")[3] == "NO"


def test_format_noul_line() -> None:
    """件数、正解率、AUC、正解の真の割合を 1 行に並べることを確かめる。

    p=0.9 (真) と p=0.2 (偽) を正しく判定する 2 件は、正解率 1、AUC 1、正解の真の割合 0.5 である。
    """
    records = [noul_record("1", 0.9, True), noul_record("2", 0.2, False)]
    line = format_noul_line("noul_question", records)
    assert line.startswith("noul_question ")
    assert "n=2 " in line
    assert "acc=1.000 " in line
    assert "AUC=1.000 " in line
    assert line.endswith("pos=0.500")
    metrics = compute_noul_metrics(records)
    assert line == (
        f"noul_question   n=2 acc=1.000 AUC=1.000 aECE={metrics.adaptive_ece:.3f} "
        f"bias={metrics.bias:+.3f} pos=0.500"
    )


def test_format_noul_line_without_auc() -> None:
    """正解が片方の値しか無く AUC が求まらない場合に `-` と書くことを確かめる。"""
    records = [noul_record("1", 0.9, True), noul_record("2", 0.8, True)]
    assert "AUC=- " in format_noul_line("noul", records)


def test_format_choice_condition_line() -> None:
    """主指標、自動実行率、`route` の内訳を 1 行に並べることを確かめる。"""
    records = [
        choice_record("1", 0.9, "a", route="auto_execute"),
        choice_record("2", 0.6, "b", route="fallback"),
        choice_record("3", 0.6, "a", route="fallback"),
    ]
    line = format_choice_condition_line("full", records)
    assert line.startswith("full         acc=0.667 ")
    assert line.endswith("route={'auto_execute': 1, 'fallback': 2}")
    metrics = compute_choice_metrics(records)
    selective = compute_selective_metrics(records)
    coverage = {p.target_accuracy: p.coverage for p in selective.operating_points}
    assert line == (
        f"full         acc=0.667 aECE={metrics.adaptive_ece:.3f} "
        f"Brier={metrics.brier:.3f} NLL={metrics.nll:.3f} "
        f"signed={metrics.signed_calibration_error:+.3f} AURC={selective.aurc:.3f} "
        f"自動実行率[0.95:{coverage[0.95] * 100:.1f}% 0.98:{coverage[0.98] * 100:.1f}%] "
        "route={'auto_execute': 1, 'fallback': 2}"
    )


def test_format_choice_k_line() -> None:
    """候補数と条件、主指標を 1 行に並べることを確かめる。"""
    records = [choice_record("1", 0.9, "a"), choice_record("2", 0.6, "b")]
    line = format_choice_k_line(8, "full", records)
    metrics = compute_choice_metrics(records)
    assert line == (
        f"K= 8 full  acc=0.500 aECE={metrics.adaptive_ece:.3f} "
        f"signed={metrics.signed_calibration_error:+.3f} NLL={metrics.nll:.3f}"
    )


def test_format_business_base_matches_summary_of_original_records() -> None:
    """反転の記録を除いた集計と一致することを確かめる。"""

    def record(
        record_id: str, probabilities: list[float], label: int
    ) -> dict[str, Any]:
        base = score_record(record_id, probabilities, label)
        base["meta"] = {"num_levels": 3, "form": "short"}
        return base

    original = [
        record("biz-1", [0.7, 0.2, 0.1], 0),
        record("biz-2", [0.1, 0.2, 0.7], 2),
        record("biz-3", [0.2, 0.6, 0.2], 1),
    ]
    reversed_records = [
        record("biz-1-reversed", [0.1, 0.2, 0.7], 0),
        record("biz-2-reversed", [0.7, 0.2, 0.1], 2),
    ]
    expected = format_business_summary(summarize_business(original))
    assert format_business_base(original + reversed_records) == expected


def test_format_business_base_only_reversed_raises() -> None:
    """元の並びの記録が無い場合に ValueError を送出することを確かめる。"""
    records = [{"id": "biz-1-reversed", "meta": {"num_levels": 3, "form": "short"}}]
    with pytest.raises(ValueError):
        format_business_base(records)
