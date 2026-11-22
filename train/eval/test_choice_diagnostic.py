"""Choice の診断用評価モジュールのユニットテスト。

サーバーを起動せず、質問の組み立てと、疑似の推論呼び出し関数を通した集計を検証する。
"""

import json
import random
from pathlib import Path
from typing import Any

import pytest

from eval import choice_diagnostic
from eval.choice_diagnostic import (
    CONDITIONS,
    SWEEP_CANDIDATE_COUNTS,
    SYMBOLS,
    build_candidates,
    build_condition_question,
    build_diagnostic_items,
    format_key_style_summaries,
    format_summaries,
    group_by_candidate_count,
    load_samples,
    parse_args,
    run_diagnostic,
    run_key_style_diagnostic,
    summarize_by_key_style,
    summarize_condition,
    summarize_records,
)
from eval.choice_keysets import BANKING77_INTENTS, KEY_STYLES
from eval.collect_model_outputs import collect_outputs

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
    assert list(question.criteria) == list(SYMBOLS[:8])
    assert question.gold == SYMBOLS[2]
    assert question.criteria[question.gold] == DESCRIPTIONS["intent_2"]


def test_symbol_none_has_only_symbols_and_empty_descriptions() -> None:
    """`symbol_none` で識別子が記号だけ、説明文がすべて空になることの確認。"""
    question = make_question("symbol_none", "intent_5")
    assert list(question.criteria) == list(SYMBOLS[:8])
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
    descriptions = {f"intent_{i}": f"説明文 {i}。" for i in range(40)}
    candidates = [f"intent_{i}" for i in range(len(SYMBOLS) + 1)]
    with pytest.raises(ValueError, match="記号"):
        build_condition_question(
            "symbol_full", candidates, "intent_0", descriptions, random.Random(0)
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
    """成功した記録が無い場合に、失敗例を含む ValueError になることの確認。"""
    failed = {
        **make_record("full", True, status="error"),
        "detail": "応答の解析に失敗: KeyError('type')",
    }
    with pytest.raises(ValueError, match="KeyError"):
        summarize_condition("full", [failed])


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


CUSTOM_KEY_MAPS = {
    "snake_case": {k: k for k in DESCRIPTIONS},
    "camel_case": {k: f"camel{k.title().replace('_', '')}" for k in DESCRIPTIONS},
    "ja_short": {k: f"意図{k.split('_')[1]}" for k in DESCRIPTIONS},
}


def test_build_condition_question_applies_key_map() -> None:
    """`key_map` を渡した場合に、候補順序と空欄を保ったままキーだけが置換されることの確認。"""
    key_map = CUSTOM_KEY_MAPS["ja_short"]
    base = build_condition_question(
        "half", CANDIDATES, "intent_2", DESCRIPTIONS, random.Random(1)
    )
    mapped = build_condition_question(
        "half", CANDIDATES, "intent_2", DESCRIPTIONS, random.Random(1), key_map=key_map
    )
    assert list(mapped.criteria) == [key_map[k] for k in base.criteria]
    assert list(mapped.criteria.values()) == list(base.criteria.values())
    assert mapped.gold == key_map[base.gold]
    assert mapped.gold_empty == base.gold_empty


@pytest.mark.parametrize(
    ("bad_map", "expected"),
    [
        pytest.param(
            {k: k for k in CANDIDATES[:-1]}, "欠落", id="missing_candidate_in_key_map"
        ),
        pytest.param(
            {**{k: k for k in CANDIDATES}, "intent_0": ""},
            "空",
            id="empty_mapped_key",
        ),
        pytest.param(
            {**{k: k for k in CANDIDATES}, "intent_1": "intent_0"},
            "重複",
            id="duplicate_mapped_key",
        ),
    ],
)
def test_build_condition_question_rejects_invalid_key_map(
    bad_map: dict[str, str], expected: str
) -> None:
    """欠落・空文字・重複を含む `key_map` で ValueError になることの確認。"""
    with pytest.raises(ValueError, match=expected):
        build_condition_question(
            "none",
            CANDIDATES,
            "intent_2",
            DESCRIPTIONS,
            random.Random(1),
            key_map=bad_map,
        )


def test_build_items_across_key_styles_preserves_candidate_sets_and_blanks() -> None:
    """複数の `key_styles` で候補の並びと `half` の空欄位置が一致することの確認。"""
    items = build_diagnostic_items(
        SAMPLES[:2],
        DESCRIPTIONS,
        seeds=[0],
        conditions=["none", "half"],
        key_styles=["snake_case", "camel_case", "ja_short"],
        key_maps=CUSTOM_KEY_MAPS,
    )
    assert len(items) == 3 * 2 * 2
    assert len({item.item_id for item in items}) == len(items)

    grouped: dict[tuple[str, str], Any] = {}
    for item in items:
        assert item.meta["domain"] == "banking77"
        assert item.label in item.question["criteria"]
        grouped[
            (
                item.meta["key_style"],
                item.meta["sample_id"] + "-" + item.meta["condition"],
            )
        ] = item

    for sample_id in ("s0", "s1"):
        base_half = grouped[("snake_case", f"{sample_id}-half")]
        for style in ("camel_case", "ja_short"):
            other_half = grouped[(style, f"{sample_id}-half")]
            assert list(other_half.question["criteria"].values()) == list(
                base_half.question["criteria"].values()
            )
            assert other_half.meta["gold_empty"] == base_half.meta["gold_empty"]


def test_build_items_resolves_banking77_key_styles_without_custom_maps() -> None:
    """`key_maps` を省略した場合に Banking77-ja の 5 種類の並列キーセットが使われることの確認。"""
    subset_descriptions = {
        "activate_my_card": "説明A。",
        "card_arrival": "説明B。",
        "lost_or_stolen_card": "説明C。",
    }
    subset_samples = [
        {"sample_id": "b1", "state": "発話。", "target": "activate_my_card"}
    ]
    items = build_diagnostic_items(
        subset_samples,
        subset_descriptions,
        seeds=[0],
        conditions=["none"],
        num_candidates=2,
        key_styles=["snake_case", "camel_case", "ja_short", "abbrev", "sequential"],
    )
    labels_by_style = {item.meta["key_style"]: item.label for item in items}
    assert labels_by_style == {
        "snake_case": "activate_my_card",
        "camel_case": "activateMyCard",
        "ja_short": "カード有効化",
        "abbrev": "act_crd",
        "sequential": "cat_01",
    }


def test_summarize_records_rejects_mixed_key_styles() -> None:
    """複数の `key_style` が混ざった記録を `summarize_records` に渡すと ValueError になることの確認。"""
    records = [
        {
            **make_record("none", True),
            "meta": {"condition": "none", "key_style": "snake_case"},
        },
        {
            **make_record("none", False),
            "meta": {"condition": "none", "key_style": "camel_case"},
        },
    ]
    with pytest.raises(ValueError, match="key_style"):
        summarize_records(records)


def test_summarize_by_key_style_orders_styles_and_formats_output() -> None:
    """`summarize_by_key_style` が形式順に集計し、見出し付きで表を整形できることの確認。"""
    records = [
        {
            **make_record("none", False),
            "meta": {"condition": "none", "key_style": "ja_short"},
        },
        {
            **make_record("none", True),
            "meta": {"condition": "none", "key_style": "snake_case"},
        },
        {
            **make_record("half", True, gold_empty=False),
            "meta": {
                "condition": "half",
                "key_style": "snake_case",
                "gold_empty": False,
            },
        },
    ]
    summaries = summarize_by_key_style(records)
    assert list(summaries) == ["snake_case", "ja_short"]
    assert summaries["snake_case"]["none"].accuracy == pytest.approx(1.0)
    assert summaries["ja_short"]["none"].accuracy == pytest.approx(0.0)
    formatted = format_key_style_summaries(summaries)
    assert "[snake_case]" in formatted
    assert "[ja_short]" in formatted


def test_run_key_style_diagnostic_end_to_end_with_fake_server() -> None:
    """疑似サーバーで複数 `key_styles` の評価を end-to-end で集計できることの確認。"""
    items, records, summaries = run_key_style_diagnostic(
        make_server(),
        SAMPLES[:2],
        DESCRIPTIONS,
        seeds=[0],
        conditions=["none", "half"],
        key_styles=["snake_case", "camel_case"],
        key_maps=CUSTOM_KEY_MAPS,
    )
    assert len(items) == len(records) == 2 * 2 * 2
    assert list(summaries) == ["snake_case", "camel_case"]
    assert list(summaries["camel_case"]) == ["none", "half"]


@pytest.mark.parametrize(
    ("key_styles", "expected"),
    [
        pytest.param([], "空", id="empty_key_styles"),
        pytest.param(["snake_case", "snake_case"], "重複", id="duplicate_key_styles"),
        pytest.param(["unknown_style"], "未知", id="unknown_key_style"),
    ],
)
def test_build_items_rejects_invalid_key_styles(
    key_styles: list[str], expected: str
) -> None:
    """不正な `key_styles` で ValueError になることの確認。"""
    with pytest.raises(ValueError, match=expected):
        build_diagnostic_items(
            SAMPLES[:1],
            DESCRIPTIONS,
            seeds=[0],
            conditions=["none"],
            key_styles=key_styles,
        )


def test_parse_args_accepts_key_styles() -> None:
    """CLI 引数 `--key-styles` が解析できることの確認。"""
    default_args = parse_args([])
    assert default_args.key_styles is None
    custom_args = parse_args(
        ["--key-styles", *KEY_STYLES, "--conditions", "none", "half"]
    )
    assert custom_args.key_styles == list(KEY_STYLES)
    assert custom_args.conditions == ["none", "half"]


def test_banking77_benchmark_builds_all_five_key_styles() -> None:
    """実データの Banking77-ja 154 発話から 5 種類の並列キーセットで全質問が作れることの確認。"""
    benchmark_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "benchmarks"
        / "banking77_ja_test.jsonl"
    )
    samples, descriptions = load_samples(benchmark_path)
    items = build_diagnostic_items(
        samples,
        descriptions,
        seeds=[0],
        conditions=["none", "half"],
        key_styles=KEY_STYLES,
    )
    assert len(items) == len(KEY_STYLES) * len(samples) * 2
    assert len({item.item_id for item in items}) == len(items)


def test_symbols_cover_thirty_two_unique_identifiers() -> None:
    """記号の識別子が重複なく 32 個あることの確認。"""
    assert len(SYMBOLS) == 32
    assert len(set(SYMBOLS)) == 32
    assert SYMBOLS[:3] == ("A", "B", "C")


def test_build_condition_question_assigns_symbols_up_to_thirty_two_candidates() -> None:
    """候補数 32 でも記号の条件が質問を作れることの確認。"""
    descriptions = {f"intent_{i}": f"説明文 {i}。" for i in range(40)}
    candidates = [f"intent_{i}" for i in range(32)]
    question = build_condition_question(
        "symbol_none", candidates, "intent_9", descriptions, random.Random(0)
    )
    assert list(question.criteria) == list(SYMBOLS)
    assert question.gold == SYMBOLS[9]


def test_build_items_sweeps_candidate_counts_with_prefixed_ids() -> None:
    """候補数の並びで、候補数ごとの項目が作られ、識別子と meta に候補数が入ることの確認。"""
    descriptions = {f"intent_{i}": f"説明文 {i}。" for i in range(40)}
    samples = [{"sample_id": "s0", "state": "発話。", "target": "intent_0"}]
    items = build_diagnostic_items(
        samples,
        descriptions,
        seeds=[0],
        conditions=["full"],
        num_candidates=[8, 16, 32],
    )
    assert [item.item_id for item in items] == [
        "k8-full-0-0",
        "k16-full-0-0",
        "k32-full-0-0",
    ]
    assert [len(item.question["criteria"]) for item in items] == [8, 16, 32]
    assert [item.meta["num_candidates"] for item in items] == [8, 16, 32]


def test_build_items_keeps_ids_for_single_candidate_count() -> None:
    """候補数を整数で渡したときは、識別子の形式が従来のままであることの確認。"""
    items = build_diagnostic_items(
        SAMPLES, DESCRIPTIONS, seeds=[0], conditions=["full"], num_candidates=4
    )
    assert items[0].item_id == "full-0-0"
    assert items[0].meta["num_candidates"] == 4


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        pytest.param([], "空", id="empty"),
        pytest.param([8, 8], "重複", id="duplicated"),
    ],
)
def test_build_items_rejects_invalid_candidate_counts(
    counts: list[int], expected: str
) -> None:
    """候補数の並びが空または重複のとき失敗することの確認。"""
    with pytest.raises(ValueError, match=expected):
        build_diagnostic_items(SAMPLES, DESCRIPTIONS, num_candidates=counts)


def test_group_by_candidate_count_sorts_and_summarize_rejects_mixed() -> None:
    """記録が候補数ごとに昇順で分かれ、混在のまま集計すると失敗することの確認。"""

    def record(k: int) -> dict[str, Any]:
        return {
            "status": "ok",
            "selected": "a",
            "label": "a",
            "probabilities": [0.9, 0.1],
            "route": "accept",
            "meta": {"condition": "full", "num_candidates": k},
        }

    records = [record(16), record(8), record(16)]
    grouped = group_by_candidate_count(records)
    assert list(grouped) == [8, 16]
    assert [len(v) for v in grouped.values()] == [1, 2]
    with pytest.raises(ValueError, match="候補数"):
        summarize_records(records)
    assert summarize_records(grouped[16])["full"].count == 2


def test_group_by_candidate_count_rejects_record_without_count() -> None:
    """候補数の無い記録があると失敗することの確認。"""
    with pytest.raises(ValueError, match="num_candidates"):
        group_by_candidate_count([{"meta": {}}])


def test_parse_args_accepts_candidate_counts() -> None:
    """`--candidate-counts` が整数の並びとして読まれることの確認。"""
    args = parse_args(["--candidate-counts", "8", "16", "32"])
    assert args.candidate_counts == [8, 16, 32]
    assert parse_args([]).candidate_counts is None


def test_build_items_with_single_element_sequence_adds_prefix() -> None:
    """要素数 1 の並びでも `k<K>-` の接頭辞が付くことの確認。"""
    items = build_diagnostic_items(
        SAMPLES, DESCRIPTIONS, seeds=[0], conditions=["full"], num_candidates=[8]
    )
    assert items[0].item_id == "k8-full-0-0"


def test_group_by_candidate_count_returns_empty_for_no_records() -> None:
    """記録が無いとき、空の対応が返ることの確認。"""
    assert group_by_candidate_count([]) == {}


def test_summarize_records_rejects_mixed_presence_of_candidate_count() -> None:
    """候補数を持つ記録と持たない記録が混在すると失敗することの確認。"""
    base = {
        "status": "ok",
        "selected": "a",
        "label": "a",
        "probabilities": [0.9, 0.1],
        "route": "accept",
    }
    records = [
        {**base, "meta": {"condition": "full", "num_candidates": 8}},
        {**base, "meta": {"condition": "full"}},
    ]
    with pytest.raises(ValueError, match="混在"):
        summarize_records(records)


def test_summarize_by_key_style_rejects_mixed_candidate_counts() -> None:
    """K が混在した記録を識別子形式別に集計すると失敗することの確認。"""
    items = build_diagnostic_items(
        SAMPLES[:1],
        DESCRIPTIONS,
        seeds=[0],
        conditions=["none"],
        num_candidates=[4, 8],
        key_styles=["snake_case"],
    )
    assert [item.item_id for item in items] == [
        "k4-snake_case-none-0-0",
        "k8-snake_case-none-0-0",
    ]
    records = list(collect_outputs(make_server(), items, batch_size=1))
    with pytest.raises(ValueError, match="候補数"):
        summarize_by_key_style(records)


def _write_samples(path: Path) -> None:
    """Banking77 の意図 12 件を 1 発話ずつ持つ疑似の発話の JSONL を書き出す。"""
    rows = [
        {
            "sample_id": f"s{i}",
            "state": f"発話 {i}。",
            "target": intent,
            "intent_description": f"説明文 {i}。",
        }
        for i, intent in enumerate(list(BANKING77_INTENTS)[:12])
    ]
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def test_main_with_candidate_counts_prints_sections_and_writes_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--candidate-counts` 指定で K ごとの節が表示され、`summary.json` が K 別になることの確認。"""
    samples_path = tmp_path / "samples.jsonl"
    _write_samples(samples_path)
    monkeypatch.setattr(choice_diagnostic, "http_query_fn", lambda *_: make_server())
    output_dir = tmp_path / "out"
    choice_diagnostic.main(
        [
            "--samples", str(samples_path),
            "--seeds", "0",
            "--conditions", "none", "half",
            "--candidate-counts", "4", "8",
            "--output-dir", str(output_dir),
        ]
    )  # fmt: skip
    out = capsys.readouterr().out
    assert "[K=4]" in out
    assert "[K=8]" in out
    payload = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert list(payload) == ["K=4", "K=8"]
    assert list(payload["K=4"]) == ["none", "half"]
    assert payload["K=8"]["none"]["count"] == 12
    lines = (output_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 12 * 2 * 2


def test_main_with_candidate_counts_and_key_styles_nests_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--candidate-counts` と `--key-styles` の併用で、K、識別子形式、条件の順に入れ子になることの確認。"""
    samples_path = tmp_path / "samples.jsonl"
    _write_samples(samples_path)
    monkeypatch.setattr(choice_diagnostic, "http_query_fn", lambda *_: make_server())
    output_dir = tmp_path / "out"
    choice_diagnostic.main(
        [
            "--samples", str(samples_path),
            "--seeds", "0",
            "--conditions", "none",
            "--candidate-counts", "4", "8",
            "--key-styles", "snake_case", "camel_case",
            "--output-dir", str(output_dir),
        ]
    )  # fmt: skip
    out = capsys.readouterr().out
    assert "[K=4]" in out
    assert "[camel_case]" in out
    payload = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert list(payload) == ["K=4", "K=8"]
    assert list(payload["K=8"]) == ["snake_case", "camel_case"]
    assert list(payload["K=8"]["camel_case"]) == ["none"]
    ids = [
        json.loads(line)["id"]
        for line in (output_dir / "items.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert "k4-snake_case-none-0-0" in ids
    assert len(set(ids)) == len(ids) == 2 * 2 * 12


def test_main_without_candidate_counts_keeps_flat_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--candidate-counts` を省略したとき、`summary.json` が従来どおり条件別の平坦な形であることの確認。"""
    samples_path = tmp_path / "samples.jsonl"
    _write_samples(samples_path)
    monkeypatch.setattr(choice_diagnostic, "http_query_fn", lambda *_: make_server())
    output_dir = tmp_path / "out"
    choice_diagnostic.main(
        [
            "--samples", str(samples_path),
            "--seeds", "0",
            "--conditions", "none",
            "--num-candidates", "4",
            "--output-dir", str(output_dir),
        ]
    )  # fmt: skip
    payload = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert list(payload) == ["none"]


def test_banking77_benchmark_builds_all_conditions_for_sweep_candidate_counts() -> None:
    """実データの Banking77-ja から、全条件で K=8、16、32 の質問が重複なく作れることの確認。"""
    benchmark_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "benchmarks"
        / "banking77_ja_test.jsonl"
    )
    samples, descriptions = load_samples(benchmark_path)
    items = build_diagnostic_items(
        samples,
        descriptions,
        seeds=[0],
        conditions=CONDITIONS,
        num_candidates=SWEEP_CANDIDATE_COUNTS,
    )
    assert len(items) == len(SWEEP_CANDIDATE_COUNTS) * len(samples) * len(CONDITIONS)
    assert len({item.item_id for item in items}) == len(items)
    for item in items:
        assert len(item.question["criteria"]) == item.meta["num_candidates"]
        assert item.label in item.question["criteria"]
