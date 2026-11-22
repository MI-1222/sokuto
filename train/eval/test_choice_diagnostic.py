"""Choice の診断用評価モジュールのユニットテスト。

サーバーを起動せず、質問の組み立てと、疑似の推論呼び出し関数を通した集計を検証する。
"""

import random
from typing import Any

import pytest

from eval.choice_diagnostic import (
    CONDITIONS,
    SYMBOLS,
    build_candidates,
    build_condition_question,
    build_diagnostic_items,
    format_summaries,
    run_diagnostic,
    summarize_condition,
    summarize_records,
)

DESCRIPTIONS = {f"intent_{i}": f"説明文 {i}。" for i in range(12)}
SAMPLES = [
    {"sample_id": f"s{i}", "state": f"発話 {i}。", "target": f"intent_{i}"}
    for i in range(6)
]


def test_build_candidates_contains_target_once_without_duplicates() -> None:
    """候補に正解が 1 件だけ含まれ、重複が無いことの確認。"""
    candidates = build_candidates("intent_3", DESCRIPTIONS, random.Random(0))
    assert len(candidates) == 8
    assert len(set(candidates)) == 8
    assert candidates.count("intent_3") == 1


def test_build_candidates_is_deterministic_for_same_seed() -> None:
    """同じシードで同じ並びになることの確認。"""
    first = build_candidates("intent_3", DESCRIPTIONS, random.Random("0-3"))
    second = build_candidates("intent_3", DESCRIPTIONS, random.Random("0-3"))
    assert first == second


@pytest.mark.parametrize(
    ("target", "num_candidates", "expected"),
    [
        pytest.param("intent_0", 1, "num_candidates", id="candidates_below_two"),
        pytest.param("unknown", 8, "意図", id="unknown_target"),
        pytest.param("intent_0", 13, "不正解", id="not_enough_distractors"),
    ],
)
def test_build_candidates_rejects_invalid_input(
    target: str, num_candidates: int, expected: str
) -> None:
    """不正な入力で ValueError になることの確認。"""
    with pytest.raises(ValueError, match=expected):
        build_candidates(target, DESCRIPTIONS, random.Random(0), num_candidates)


def test_build_candidates_accepts_exact_distractor_count() -> None:
    """不正解の数がちょうど足りる場合に、全意図が候補になることの確認。"""
    candidates = build_candidates("intent_0", DESCRIPTIONS, random.Random(0), 12)
    assert sorted(candidates) == sorted(DESCRIPTIONS)


CANDIDATES = [f"intent_{i}" for i in range(8)]


def make_question(condition: str, gold: str = "intent_2") -> Any:
    """テスト用に、固定の候補から条件の質問を作る。"""
    return build_condition_question(
        condition, CANDIDATES, gold, DESCRIPTIONS, random.Random(1)
    )


def test_full_condition_keeps_all_descriptions() -> None:
    """`full` で識別子が意図名のまま、説明文がすべて有ることの確認。"""
    question = make_question("full")
    assert question.criteria == {k: DESCRIPTIONS[k] for k in CANDIDATES}
    assert question.gold == "intent_2"
    assert question.gold_empty is None


def test_none_condition_empties_all_descriptions() -> None:
    """`none` で説明文がすべて `None` になることの確認。"""
    question = make_question("none")
    assert list(question.criteria) == CANDIDATES
    assert all(v is None for v in question.criteria.values())
    assert question.gold_empty is None


@pytest.mark.parametrize("gold", CANDIDATES)
def test_half_condition_empties_exactly_half(gold: str) -> None:
    """`half` で半数だけが空欄になり、正解の空欄の記録が実際の内容と一致することの確認。"""
    question = make_question("half", gold)
    empty = [k for k, v in question.criteria.items() if v is None]
    assert len(empty) == 4
    assert question.gold_empty == (gold in empty)
    for key, value in question.criteria.items():
        assert value is None or value == DESCRIPTIONS[key]


def test_symbol_full_maps_symbols_in_candidate_order() -> None:
    """`symbol_full` で記号が候補の順に付き、正解の記号が正解の説明文を指すことの確認。"""
    question = make_question("symbol_full", "intent_2")
    assert list(question.criteria) == list(SYMBOLS)
    assert question.gold == SYMBOLS[2]
    assert question.criteria[question.gold] == DESCRIPTIONS["intent_2"]


def test_symbol_none_has_only_symbols_and_empty_descriptions() -> None:
    """`symbol_none` で識別子が記号だけ、説明文がすべて空になることの確認。"""
    question = make_question("symbol_none", "intent_5")
    assert list(question.criteria) == list(SYMBOLS)
    assert all(v is None for v in question.criteria.values())
    assert question.gold == SYMBOLS[5]


def test_condition_question_rejects_unknown_condition() -> None:
    """未知の条件で ValueError になることの確認。"""
    with pytest.raises(ValueError, match="未知の条件"):
        make_question("mystery")


def test_condition_question_rejects_gold_outside_candidates() -> None:
    """正解が候補に無い場合に ValueError になることの確認。"""
    with pytest.raises(ValueError, match="正解"):
        make_question("full", "intent_9")


def test_symbol_condition_rejects_too_many_candidates() -> None:
    """記号の条件で候補数が記号の数を超えると ValueError になることの確認。"""
    candidates = [f"intent_{i}" for i in range(9)]
    with pytest.raises(ValueError, match="記号"):
        build_condition_question(
            "symbol_full", candidates, "intent_0", DESCRIPTIONS, random.Random(0)
        )


def test_build_items_count_ids_and_meta() -> None:
    """評価項目の件数、識別子の一意性、meta と label の内容の確認。"""
    items = build_diagnostic_items(SAMPLES, DESCRIPTIONS, seeds=[0, 1])
    assert len(items) == 2 * len(SAMPLES) * len(CONDITIONS)
    assert len({item.item_id for item in items}) == len(items)
    for item in items:
        assert item.question["type"] == "choice"
        assert item.label in item.question["criteria"]
        assert item.meta["condition"] in CONDITIONS
        assert ("gold_empty" in item.meta) == (item.meta["condition"] == "half")


def test_build_items_share_candidates_across_conditions() -> None:
    """同じ発話とシードでは、条件が違っても候補の集合が同じになることの確認。"""
    items = build_diagnostic_items(SAMPLES[:1], DESCRIPTIONS, seeds=[3])
    by_condition = {item.meta["condition"]: item for item in items}
    named = set(by_condition["full"].question["criteria"])
    assert set(by_condition["none"].question["criteria"]) == named
    assert set(by_condition["half"].question["criteria"]) == named
    descriptions = set(by_condition["full"].question["criteria"].values())
    assert (
        set(by_condition["symbol_full"].question["criteria"].values()) == descriptions
    )


def test_build_items_is_deterministic() -> None:
    """同じ入力で同じ評価項目が得られることの確認。"""
    first = build_diagnostic_items(SAMPLES, DESCRIPTIONS)
    second = build_diagnostic_items(SAMPLES, DESCRIPTIONS)
    assert first == second


def test_build_items_rejects_unknown_condition() -> None:
    """未知の条件で ValueError になることの確認。"""
    with pytest.raises(ValueError, match="未知の条件"):
        build_diagnostic_items(SAMPLES, DESCRIPTIONS, conditions=["full", "mystery"])


def make_record(
    condition: str,
    correct: bool,
    confidence: float = 0.8,
    route: str = "fallback",
    gold_empty: bool | None = None,
    status: str = "ok",
) -> dict[str, Any]:
    """集計の入力に使う、疑似の記録を作る。"""
    meta: dict[str, Any] = {"condition": condition}
    if gold_empty is not None:
        meta["gold_empty"] = gold_empty
    if status != "ok":
        return {"status": status, "label": "a", "meta": meta}
    return {
        "status": "ok",
        "label": "a",
        "selected": "a" if correct else "b",
        "probabilities": [confidence, 1.0 - confidence],
        "route": route,
        "meta": meta,
    }


def test_summarize_condition_computes_accuracy_confidence_and_routes() -> None:
    """正解率、平均確率、route の件数の確認。"""
    records = [
        make_record("full", True, 0.9, "auto_execute"),
        make_record("full", True, 0.7),
        make_record("full", False, 0.6),
        make_record("full", True, 0.8),
    ]
    summary = summarize_condition("full", records)
    assert summary.count == 4
    assert summary.failed == 0
    assert summary.accuracy == pytest.approx(0.75)
    assert summary.mean_confidence == pytest.approx(0.75)
    assert summary.routes == {"auto_execute": 1, "fallback": 3}
    assert summary.count_gold_empty is None


def test_summarize_condition_ece_is_zero_when_calibrated() -> None:
    """確信度が正解率と一致するとき ECE が 0 になることの確認。"""
    # 同じ確信度は入力順でビンに分かれるため、正解と不正解を交互に並べて各ビンを 0.5 にする。
    records = [make_record("full", i % 2 == 0, 0.5) for i in range(20)]
    assert summarize_condition("full", records).ece == pytest.approx(0.0)


def test_summarize_condition_ece_equals_gap_when_overconfident() -> None:
    """確信度 1.0 で正解率 0.5 のとき、ECE が差の 0.5 になることの確認。"""
    records = [make_record("full", True, 1.0), make_record("full", False, 1.0)]
    assert summarize_condition("full", records).ece == pytest.approx(0.5)


def test_summarize_condition_counts_failures_separately() -> None:
    """失敗した記録が `failed` に数えられ、他の集計から外れることの確認。"""
    records = [
        make_record("full", True),
        make_record("full", False),
        make_record("full", False, status="error"),
    ]
    summary = summarize_condition("full", records)
    assert (summary.count, summary.failed) == (2, 1)
    assert summary.accuracy == pytest.approx(0.5)


def test_summarize_condition_rejects_all_failed() -> None:
    """成功した記録が無い場合に ValueError になることの確認。"""
    with pytest.raises(ValueError, match="成功した記録"):
        summarize_condition("full", [make_record("full", True, status="error")])


def test_summarize_half_splits_by_gold_empty() -> None:
    """`half` で、正解の説明文が空欄かどうかで正解率が分かれることの確認。"""
    records = [
        make_record("half", False, gold_empty=True),
        make_record("half", False, gold_empty=True),
        make_record("half", True, gold_empty=True),
        make_record("half", True, gold_empty=False),
        make_record("half", True, gold_empty=False),
    ]
    summary = summarize_condition("half", records)
    assert summary.count_gold_empty == 3
    assert summary.accuracy_gold_empty == pytest.approx(1 / 3)
    assert summary.count_gold_filled == 2
    assert summary.accuracy_gold_filled == pytest.approx(1.0)


def test_summarize_half_without_empty_gold_gives_none_accuracy() -> None:
    """`half` で該当する記録が無い側の正解率が `None` になることの確認。"""
    summary = summarize_condition("half", [make_record("half", True, gold_empty=False)])
    assert summary.count_gold_empty == 0
    assert summary.accuracy_gold_empty is None


def test_summarize_records_orders_by_condition_and_skips_missing() -> None:
    """条件の定義順に並び、記録の無い条件が含まれないことの確認。"""
    records = [make_record("symbol_none", True), make_record("full", True)]
    assert list(summarize_records(records)) == ["full", "symbol_none"]


def make_server(
    pick: str = "gold",
) -> Any:
    """候補の先頭か、正解のどちらかを選ぶ疑似の推論呼び出し関数を作る。"""

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        answers: dict[str, Any] = {}
        for key, question in payload["questions"].items():
            names = list(question["criteria"])
            answers[key] = {
                "type": "choice",
                "choice": names[0],
                "probabilities": {name: 1.0 / len(names) for name in names},
                "gating": {"route": "fallback", "is_ood": False},
            }
        return 200, {"answers": answers}

    return query


def test_run_diagnostic_end_to_end_with_fake_server() -> None:
    """疑似のサーバーを通して、全項目が集計されることの確認。"""
    items, records, summaries = run_diagnostic(
        make_server(), SAMPLES, DESCRIPTIONS, seeds=[0], conditions=["full", "half"]
    )
    assert len(items) == len(records) == 2 * len(SAMPLES)
    assert list(summaries) == ["full", "half"]
    assert summaries["full"].count == len(SAMPLES)
    assert summaries["half"].count_gold_empty is not None
    assert "正解の説明文が空" in format_summaries(summaries)
