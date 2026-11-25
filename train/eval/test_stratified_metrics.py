"""層別の指標モジュールのユニットテスト。

層の分け方、並び順、件数、各層の指標が層内の記録だけから計算されることを検証する。
"""

from itertools import pairwise
from typing import Any

import pytest

from eval.collect_model_outputs import EvalItem, build_failure_record, build_record
from eval.metrics import ChoiceMetrics, compute_choice_metrics, compute_score_metrics
from eval.stratified_metrics import (
    CHOICE_K_BANDS,
    INTERVAL_METRICS,
    UNSPECIFIED_DOMAIN,
    StratumKey,
    candidate_band,
    compute_stratified_metrics,
    record_domain,
)


def choice_record(
    item_id: str,
    num_candidates: int,
    correct: bool,
    domain: str | None = None,
    status: str = "ok",
) -> dict[str, Any]:
    """候補 c0、c1、... を持つ Choice の記録を作る。最大確率は c0 に置き、正解は `correct` で決める。"""
    probabilities = [0.6] + [0.4 / (num_candidates - 1)] * (num_candidates - 1)
    record: dict[str, Any] = {
        "id": item_id,
        "status": status,
        "type": "choice",
        "candidates": [f"c{index}" for index in range(num_candidates)],
        "probabilities": probabilities,
        "label": "c0" if correct else "c1",
    }
    if domain is not None:
        record["meta"] = {"domain": domain}
    return record


def score_record(
    item_id: str, num_stages: int, label: int, domain: str | None = None
) -> dict[str, Any]:
    """段階数 `num_stages` の Score の記録を作る。確率は一様分布とする。"""
    record: dict[str, Any] = {
        "id": item_id,
        "status": "ok",
        "type": "score",
        "candidates": [f"段階{index}" for index in range(num_stages)],
        "probabilities": [1.0 / num_stages] * num_stages,
        "label": label,
    }
    if domain is not None:
        record["meta"] = {"domain": domain}
    return record


def noul_record(
    item_id: str, probability: float, label: bool, domain: str | None = None
) -> dict[str, Any]:
    """Noul の記録を作る。"""
    record: dict[str, Any] = {
        "id": item_id,
        "status": "ok",
        "type": "noul",
        "probability": probability,
        "label": label,
    }
    if domain is not None:
        record["meta"] = {"domain": domain}
    return record


def keys_of(records: list[dict[str, Any]]) -> list[StratumKey]:
    """層別の結果から、キーの列だけを取り出す。"""
    return [stratum.key for stratum in compute_stratified_metrics(records)]


@pytest.mark.parametrize(
    ("num_candidates", "label"),
    [
        (2, "2-5"),
        (5, "2-5"),
        (6, "6-16"),
        (16, "6-16"),
        (17, "17-32"),
        (32, "17-32"),
        (33, "33-60"),
        (60, "33-60"),
    ],
)
def test_candidate_band_assigns_boundaries_to_expected_band(
    num_candidates: int, label: str
) -> None:
    """区間の両端が、隣の区間ではなく期待する区間に入ることの確認。"""
    assert candidate_band(num_candidates).label == label


@pytest.mark.parametrize("num_candidates", [0, 1, 61])
def test_candidate_band_rejects_out_of_range(num_candidates: int) -> None:
    """区間の範囲外の候補数を ValueError として拒否することの確認。"""
    with pytest.raises(ValueError, match="区間"):
        candidate_band(num_candidates)


def test_choice_k_bands_are_contiguous_and_ascending() -> None:
    """K の区間が隙間なく昇順に並ぶことの確認。"""
    for lower, upper in pairwise(CHOICE_K_BANDS):
        assert upper.lower == lower.upper + 1


def test_record_domain_defaults_to_unspecified() -> None:
    """`meta` や `domain` が無い記録で、未指定のドメインになることの確認。"""
    assert record_domain({"id": "a"}) == UNSPECIFIED_DOMAIN
    assert record_domain({"id": "a", "meta": None}) == UNSPECIFIED_DOMAIN
    assert record_domain({"id": "a", "meta": {}}) == UNSPECIFIED_DOMAIN
    assert record_domain({"id": "a", "meta": {"domain": "ec"}}) == "ec"


@pytest.mark.parametrize("meta", ["ec", {"domain": 3}])
def test_record_domain_rejects_malformed_meta(meta: Any) -> None:
    """`meta` や `domain` の形式が不正な場合に、記録の id を含む TypeError を送出することの確認。"""
    with pytest.raises(TypeError, match="x1"):
        record_domain({"id": "x1", "meta": meta})


def test_choice_strata_are_ordered_and_cover_band_domain_cells() -> None:
    """Choice の層が、全体、区間、ドメイン、組の順で並ぶことの確認。"""
    records = [
        choice_record("a", 3, True, "ec"),
        choice_record("b", 20, True, "ec"),
        choice_record("c", 4, False, "bank"),
    ]
    assert keys_of(records) == [
        StratumKey("choice", None, None),
        StratumKey("choice", "2-5", None),
        StratumKey("choice", "17-32", None),
        StratumKey("choice", None, "bank"),
        StratumKey("choice", None, "ec"),
        StratumKey("choice", "2-5", "bank"),
        StratumKey("choice", "2-5", "ec"),
        StratumKey("choice", "17-32", "ec"),
    ]


def test_choice_stratum_metrics_use_only_records_in_the_stratum() -> None:
    """層の指標が、層内の記録だけから計算した値と一致することの確認。"""
    records = [
        choice_record("a", 3, True, "ec"),
        choice_record("b", 5, False, "ec"),
        choice_record("c", 20, True, "ec"),
        choice_record("d", 8, False, "bank"),
    ]
    strata = {s.key: s for s in compute_stratified_metrics(records)}
    band = strata[StratumKey("choice", "2-5", None)]
    assert band.metrics.count == 2
    assert isinstance(band.metrics, ChoiceMetrics)
    assert band.metrics.accuracy == pytest.approx(0.5)
    assert band.metrics == compute_choice_metrics(records[:2])
    assert strata[StratumKey("choice", None, None)].metrics.count == 4
    bank = strata[StratumKey("choice", "6-16", "bank")].metrics
    assert isinstance(bank, ChoiceMetrics)
    assert bank.accuracy == 0.0


def test_choice_band_with_mixed_candidate_counts_is_supported() -> None:
    """同じ区間に候補数が異なる記録が混ざっても、層が作られることの確認。"""
    records = [choice_record("a", 2, True), choice_record("b", 5, True)]
    stratum = compute_stratified_metrics(records)[1]
    assert stratum.key == StratumKey("choice", "2-5", None)
    assert stratum.metrics.count == 2


def test_choice_candidate_count_outside_bands_is_reported_with_id() -> None:
    """区間の範囲外の候補数を持つ記録で、その記録の id を含む ValueError になることの確認。"""
    with pytest.raises(ValueError, match="big"):
        compute_stratified_metrics([choice_record("big", 61, True)])


def test_score_strata_are_split_by_stage_count_without_pooled_levels() -> None:
    """Score の層が段階数ごとに分かれ、段階数をまたぐ全体の層が作られないことの確認。"""
    records = [
        score_record("a", 5, 0, "ec"),
        score_record("b", 5, 4, "ec"),
        score_record("c", 3, 1, "bank"),
    ]
    strata = {s.key: s for s in compute_stratified_metrics(records)}
    assert list(strata) == [
        StratumKey("score", "M=3", None),
        StratumKey("score", "M=5", None),
        StratumKey("score", "M=3", "bank"),
        StratumKey("score", "M=5", "ec"),
    ]
    assert strata[StratumKey("score", "M=5", None)].metrics == compute_score_metrics(
        records[:2]
    )


def test_noul_strata_have_overall_and_domain_levels_only() -> None:
    """Noul の層が、全体とドメインごとだけであることの確認。"""
    records = [noul_record("a", 0.9, True, "ec"), noul_record("b", 0.2, False, "bank")]
    assert keys_of(records) == [
        StratumKey("noul", None, None),
        StratumKey("noul", None, "bank"),
        StratumKey("noul", None, "ec"),
    ]


def test_stratum_selective_metrics_are_computed_from_stratum_records() -> None:
    """層の選択的分類の指標が、層内の記録だけから計算されることの確認。"""
    records = [
        choice_record("a", 3, True, "ec"),
        choice_record("b", 3, False, "ec"),
        choice_record("c", 20, True, "ec"),
    ]
    strata = {s.key: s for s in compute_stratified_metrics(records)}
    assert strata[StratumKey("choice", "2-5", None)].selective.count == 2
    assert strata[
        StratumKey("choice", "2-5", None)
    ].selective.error_rate == pytest.approx(0.5)
    assert strata[StratumKey("choice", "17-32", None)].selective.error_rate == 0.0


def test_unlabeled_records_are_skipped_and_empty_strata_are_omitted() -> None:
    """正解の無い記録が `skipped` に数えられ、集計できる記録が無い層は作られないことの確認。"""
    unlabeled_other_band = choice_record("u1", 20, True, "bank")
    unlabeled_other_band["label"] = None
    unlabeled_same_band = choice_record("u2", 4, True, "ec")
    unlabeled_same_band["label"] = None
    records = [
        choice_record("a", 3, True, "ec"),
        unlabeled_other_band,
        unlabeled_same_band,
    ]
    strata = {s.key: s for s in compute_stratified_metrics(records)}
    assert StratumKey("choice", "17-32", None) not in strata
    assert StratumKey("choice", None, "bank") not in strata
    assert StratumKey("choice", "17-32", "bank") not in strata
    assert strata[StratumKey("choice", None, None)].metrics.skipped == 2
    assert strata[StratumKey("choice", "2-5", None)].metrics.skipped == 1


def test_failed_records_count_as_skipped_in_overall_and_domain_strata() -> None:
    """推論に失敗した記録が、全体とドメインの層の `skipped` に数えられることの確認。"""
    failed: dict[str, Any] = {
        "id": "f",
        "status": "error",
        "type": "choice",
        "label": "c0",
        "meta": {"domain": "ec"},
    }
    blocked: dict[str, Any] = {
        "id": "b",
        "status": "blocked",
        "type": "choice",
        "label": "c1",
        "meta": {"domain": "ec"},
    }
    records = [choice_record("a", 3, True, "ec"), failed, blocked]
    strata = {s.key: s for s in compute_stratified_metrics(records)}
    assert strata[StratumKey("choice", None, None)].metrics.skipped == 2
    assert strata[StratumKey("choice", None, "ec")].metrics.skipped == 2
    assert strata[StratumKey("choice", "2-5", None)].metrics.skipped == 0


def test_failed_only_stratum_with_labels_is_omitted_without_error() -> None:
    """ラベル付きの失敗記録しかない型やドメインで例外を出さず、層を省くことの確認。"""
    failed_bank: dict[str, Any] = {
        "id": "fb",
        "status": "error",
        "type": "choice",
        "label": "c0",
        "meta": {"domain": "bank"},
    }
    failed_noul: dict[str, Any] = {
        "id": "fn",
        "status": "blocked",
        "type": "noul",
        "label": True,
        "meta": {"domain": "ec"},
    }
    records = [choice_record("a", 3, True, "ec"), failed_bank, failed_noul]
    strata = {s.key: s for s in compute_stratified_metrics(records)}
    assert StratumKey("choice", None, "bank") not in strata
    assert StratumKey("noul", None, None) not in strata
    assert StratumKey("noul", None, "ec") not in strata
    assert strata[StratumKey("choice", None, None)].metrics.count == 1
    assert strata[StratumKey("choice", None, None)].metrics.skipped == 1


def test_mixed_types_all_bands_and_unspecified_domain_are_ordered() -> None:
    """全型と全区間、未指定ドメインが混在しても仕様通りの順序で層別されることの確認。"""
    records = [
        noul_record("n1", 0.9, True, "ec"),
        score_record("s10", 10, 5, "ec"),
        score_record("s2", 2, 1, None),
        choice_record("c40", 40, True, "ec"),
        choice_record("c10", 10, False, None),
        choice_record("c20", 20, True, "ec"),
        choice_record("c3", 3, True, None),
    ]
    assert keys_of(records) == [
        StratumKey("choice", None, None),
        StratumKey("choice", "2-5", None),
        StratumKey("choice", "6-16", None),
        StratumKey("choice", "17-32", None),
        StratumKey("choice", "33-60", None),
        StratumKey("choice", None, UNSPECIFIED_DOMAIN),
        StratumKey("choice", None, "ec"),
        StratumKey("choice", "2-5", UNSPECIFIED_DOMAIN),
        StratumKey("choice", "6-16", UNSPECIFIED_DOMAIN),
        StratumKey("choice", "17-32", "ec"),
        StratumKey("choice", "33-60", "ec"),
        StratumKey("score", "M=2", None),
        StratumKey("score", "M=10", None),
        StratumKey("score", "M=2", UNSPECIFIED_DOMAIN),
        StratumKey("score", "M=10", "ec"),
        StratumKey("noul", None, None),
        StratumKey("noul", None, "ec"),
    ]


def test_compute_stratified_metrics_forwards_bins_and_targets() -> None:
    """`num_bins` と `target_accuracies` の指定が各層の計算へ渡ることの確認。"""
    records = [
        choice_record("a", 3, True, "ec"),
        choice_record("b", 3, False, "ec"),
    ]
    strata = compute_stratified_metrics(records, num_bins=1, target_accuracies=(0.4,))
    overall = strata[0]
    assert isinstance(overall.metrics, ChoiceMetrics)
    # num_bins=1 のため、確信度 0.6 の平均と正解率 0.5 の差が 0.1 になる。
    assert overall.metrics.adaptive_ece == pytest.approx(0.1)
    assert [p.target_accuracy for p in overall.selective.operating_points] == [0.4]
    assert overall.selective.operating_points[0].coverage == pytest.approx(1.0)


def test_compute_stratified_metrics_accepts_generator_and_collected_records() -> None:
    """収集モジュールの実出力形式とジェネレータ入力をそのまま層別できることの確認。"""
    choice_item = EvalItem(
        "c1",
        "s",
        {"type": "choice", "instructions": "選べ。", "criteria": {"a": "A", "b": "B"}},
        label="b",
    )
    score_item = EvalItem(
        "s1",
        "s",
        {"type": "score", "instructions": "評点。", "criteria": ["低", "中", "高"]},
        label=2,
        meta={"domain": "ec"},
    )
    failed_item = EvalItem(
        "f1",
        "s",
        {"type": "choice", "instructions": "選べ。", "criteria": {"a": "A", "b": "B"}},
        label="a",
        meta={"domain": "ec"},
    )
    collected = [
        build_record(
            choice_item,
            {"type": "choice", "choice": "b", "probabilities": {"a": 0.2, "b": 0.8}},
            batch_size=1,
            group_index=0,
            latency_ms=1.0,
        ),
        build_record(
            score_item,
            {
                "type": "score",
                "score": 1.6,
                "legend": {"0": "低", "1": "中", "2": "高"},
                "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7},
            },
            batch_size=1,
            group_index=1,
            latency_ms=1.0,
        ),
        build_failure_record(
            failed_item,
            "blocked",
            "422 guardrail_violation",
            batch_size=1,
            group_index=2,
        ),
    ]
    strata = {s.key: s for s in compute_stratified_metrics(r for r in collected)}
    choice_overall = strata[StratumKey("choice", None, None)]
    assert choice_overall.metrics.count == 1
    assert choice_overall.metrics.skipped == 1
    assert strata[StratumKey("choice", "2-5", UNSPECIFIED_DOMAIN)].metrics.count == 1
    assert strata[StratumKey("score", "M=3", "ec")].metrics.count == 1
    assert StratumKey("choice", None, "ec") not in strata


def test_empty_input_returns_no_strata() -> None:
    """記録が無い場合に、空のリストを返すことの確認。"""
    assert compute_stratified_metrics([]) == []


def test_strata_below_min_count_are_marked_as_reference() -> None:
    records = [choice_record(f"a{i}", 3, i % 2 == 0, domain="大") for i in range(40)]
    records += [choice_record(f"b{i}", 3, True, domain="小") for i in range(5)]
    strata = {
        (s.key.size_group, s.key.domain): s
        for s in compute_stratified_metrics(records, num_resamples=20)
    }
    assert not strata[(None, None)].is_reference
    assert not strata[(None, "大")].is_reference
    assert strata[(None, "小")].is_reference
    assert strata[("2-5", "小")].is_reference


def test_min_count_boundary_is_inclusive() -> None:
    records = [choice_record(f"a{i}", 3, True) for i in range(30)]
    stratum = compute_stratified_metrics(records, min_count=30, num_resamples=5)[0]
    assert not stratum.is_reference
    stratum = compute_stratified_metrics(records, min_count=31, num_resamples=5)[0]
    assert stratum.is_reference


def test_strata_have_intervals_around_point_estimates() -> None:
    records = [choice_record(f"a{i}", 3, i % 4 != 0) for i in range(80)]
    stratum = compute_stratified_metrics(records, num_resamples=200)[0]
    accuracy = stratum.intervals["accuracy"]
    assert accuracy is not None
    assert isinstance(stratum.metrics, ChoiceMetrics)
    assert accuracy.estimate == pytest.approx(stratum.metrics.accuracy)
    assert accuracy.lower <= accuracy.estimate <= accuracy.upper
    assert set(stratum.intervals) == {"accuracy", "adaptive_ece", "brier", "nll"}


def test_smaller_strata_have_wider_intervals() -> None:
    def accuracy_width(size: int) -> float:
        records = [choice_record(f"a{i}", 3, i % 2 == 0) for i in range(size)]
        interval = compute_stratified_metrics(records, num_resamples=300)[0].intervals[
            "accuracy"
        ]
        assert interval is not None
        return interval.upper - interval.lower

    assert accuracy_width(10) > accuracy_width(100)


def test_interval_is_none_for_undefined_metric() -> None:
    records = [
        {
            "id": f"n{i}",
            "status": "ok",
            "type": "noul",
            "probability": 0.9,
            "label": True,
        }
        for i in range(10)
    ]
    stratum = compute_stratified_metrics(records, num_resamples=20)[0]
    assert stratum.intervals["auc"] is None
    assert stratum.intervals["accuracy"] is not None


def test_zero_resamples_skips_intervals() -> None:
    records = [choice_record(f"a{i}", 3, True) for i in range(5)]
    stratum = compute_stratified_metrics(records, num_resamples=0)[0]
    assert stratum.intervals == {}


@pytest.mark.parametrize("kwargs", [{"min_count": -1}, {"num_resamples": -1}])
def test_negative_options_are_rejected(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="0 以上"):
        compute_stratified_metrics([choice_record("a", 3, True)], **kwargs)


def test_score_strata_have_expected_interval_keys() -> None:
    """Score の層が、定義した指標の信頼区間を持つことの確認。"""
    records = [score_record(f"s{i}", 4, i % 4) for i in range(40)]
    stratum = compute_stratified_metrics(records, num_resamples=20)[0]
    assert set(stratum.intervals) == set(INTERVAL_METRICS["score"])


def test_noul_strata_have_expected_interval_keys() -> None:
    """Noul の層が、定義した指標の信頼区間を持つことの確認。"""
    records = [noul_record(f"n{i}", 0.2 + 0.6 * (i % 2), i % 3 != 0) for i in range(40)]
    stratum = compute_stratified_metrics(records, num_resamples=20)[0]
    assert set(stratum.intervals) == set(INTERVAL_METRICS["noul"])
    assert stratum.intervals["auc"] is not None


def test_reference_flag_counts_only_valid_records() -> None:
    """無効な記録を件数に含めず、参考値の判定をすることの確認。"""
    records = [choice_record(f"a{i}", 3, True) for i in range(29)]
    records += [choice_record(f"e{i}", 3, True, status="error") for i in range(10)]
    stratum = compute_stratified_metrics(records, min_count=30, num_resamples=5)[0]
    assert stratum.metrics.count == 29
    assert stratum.is_reference
    records.append(choice_record("a29", 3, True))
    stratum = compute_stratified_metrics(records, min_count=30, num_resamples=5)[0]
    assert not stratum.is_reference


def test_intervals_do_not_depend_on_other_strata() -> None:
    """他の層の記録の有無に関わらず、同じ層の信頼区間が変わらないことの確認。"""
    records = [
        choice_record(f"a{i}", 3, i % 3 != 0, domain="甲" if i % 2 else "乙")
        for i in range(60)
    ]
    only_otsu = [r for r in records if r["meta"]["domain"] == "乙"]

    def otsu_intervals(items: list[dict[str, Any]]) -> dict[str, Any]:
        strata = compute_stratified_metrics(items, num_resamples=50)
        return next(
            s.intervals
            for s in strata
            if (s.key.size_group, s.key.domain) == (None, "乙")
        )

    assert otsu_intervals(records) == otsu_intervals(only_otsu)


def test_confidence_and_seed_are_passed_to_intervals() -> None:
    """信頼水準とシードが、信頼区間の計算に渡ることの確認。"""
    records = [choice_record(f"a{i}", 3, i % 3 != 0) for i in range(60)]

    def accuracy_interval(**kwargs: Any) -> Any:
        stratum = compute_stratified_metrics(records, num_resamples=200, **kwargs)[0]
        return stratum.intervals["accuracy"]

    narrow, wide = accuracy_interval(confidence=0.8), accuracy_interval(confidence=0.99)
    assert narrow.confidence == 0.8
    assert wide.confidence == 0.99
    assert wide.upper - wide.lower > narrow.upper - narrow.lower
    assert accuracy_interval(seed=1) == accuracy_interval(seed=1)
    assert accuracy_interval(seed=1) != accuracy_interval(seed=2)


def test_num_bins_is_passed_to_interval_metrics() -> None:
    """ビン数が、区間の点推定にも反映されることの確認。"""
    records = [choice_record(f"a{i}", 3, i % 3 != 0) for i in range(60)]
    stratum = compute_stratified_metrics(records, num_bins=2, num_resamples=10)[0]
    interval = stratum.intervals["adaptive_ece"]
    assert interval is not None
    assert isinstance(stratum.metrics, ChoiceMetrics)
    assert interval.estimate == pytest.approx(stratum.metrics.adaptive_ece)
