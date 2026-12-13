"""Choice の診断用評価モジュールのユニットテスト。

サーバーを起動せず、質問の組み立てと、疑似の推論呼び出し関数を通した集計を検証する。
"""

import json
import random
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from eval.choice import choice_diagnostic
from eval.choice.choice_diagnostic import (
    BLANK_STYLES,
    CONDITIONS,
    SWEEP_CANDIDATE_COUNTS,
    SYMBOLS,
    PermutationSummary,
    apply_blank_style,
    build_candidates,
    build_condition_question,
    build_diagnostic_items,
    build_permutation_items,
    format_key_style_summaries,
    format_permutation_summary,
    format_summaries,
    group_by_candidate_count,
    load_samples,
    parse_args,
    run_permutation_diagnostic,
    summarize_by_key_style,
    summarize_condition,
    summarize_permutation,
    summarize_records,
)
from eval.choice.choice_keysets import BANKING77_INTENTS, KEY_STYLES
from eval.harness.collect_model_outputs import collect_outputs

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


def test_format_summaries_shows_half_rows_split_by_gold_empty() -> None:
    """`half` の表示に、正解の説明文が空の行と有る行が、件数と正解率つきで出ることの確認。"""
    records = [
        make_record("half", False, gold_empty=True),
        make_record("half", True, gold_empty=True),
        make_record("half", True, gold_empty=False),
    ]
    lines = format_summaries(summarize_records(records)).splitlines()

    empty = next(line for line in lines if "正解の説明文が空" in line)
    filled = next(line for line in lines if "正解の説明文が有る" in line)
    assert empty.split()[1:] == ["2", "50.0%"]
    assert filled.split()[1:] == ["1", "100.0%"]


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
    """実データの Banking77-ja 152 発話から 5 種類の並列キーセットで全質問が作れることの確認。"""
    benchmark_path = (
        Path(__file__).resolve().parents[2]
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
    assert choice_diagnostic.main(
        [
            "--samples",
            str(samples_path),
            "--seeds",
            "0",
            "--conditions",
            "none",
            "half",
            "--candidate-counts",
            "4",
            "8",
            "--output-dir",
            str(output_dir),
        ]
    ) == 0  # fmt: skip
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
    assert choice_diagnostic.main(
        [
            "--samples",
            str(samples_path),
            "--seeds",
            "0",
            "--conditions",
            "none",
            "--candidate-counts",
            "4",
            "8",
            "--key-styles",
            "snake_case",
            "camel_case",
            "--output-dir",
            str(output_dir),
        ]
    ) == 0  # fmt: skip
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
    assert choice_diagnostic.main(
        [
            "--samples",
            str(samples_path),
            "--seeds",
            "0",
            "--conditions",
            "none",
            "--num-candidates",
            "4",
            "--output-dir",
            str(output_dir),
        ]
    ) == 0  # fmt: skip
    payload = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert list(payload) == ["none"]


def test_banking77_benchmark_builds_all_conditions_for_sweep_candidate_counts() -> None:
    """実データの Banking77-ja から、全条件で K=8、16、32 の質問が重複なく作れることの確認。"""
    benchmark_path = (
        Path(__file__).resolve().parents[2]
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


# --- 候補の順序を入れ替えたときの確率の変動 ---


def make_permutation_record(
    base_id: str,
    permutation_index: int,
    probabilities: dict[str, float],
    *,
    label: str = "a",
    selected: str | None = None,
) -> dict[str, Any]:
    """順序入れ替えの集計用に、並びを保った記録を作る。"""
    names = list(probabilities)
    return {
        "id": f"perm{permutation_index}-{base_id}",
        "status": "ok",
        "candidates": names,
        "probabilities": [probabilities[n] for n in names],
        "selected": selected or max(probabilities, key=lambda n: probabilities[n]),
        "label": label,
        "meta": {"base_id": base_id, "permutation_index": permutation_index},
    }


def test_build_permutation_items_keeps_candidates_and_label() -> None:
    """並べ替えても、候補の集合、説明文の対応、正解が変わらないことの確認。"""
    base = build_diagnostic_items(SAMPLES, DESCRIPTIONS, seeds=[0], conditions=["half"])
    items = build_permutation_items(base, num_permutations=3)
    assert len(items) == len(base) * 3
    by_id = {item.item_id: item for item in base}
    for item in items:
        origin = by_id[item.meta["base_id"]]
        assert item.question["criteria"] == origin.question["criteria"]
        assert set(item.question["criteria"]) == set(origin.question["criteria"])
        assert item.label == origin.label
        assert item.state == origin.state
        assert item.meta["condition"] == "half"


def test_build_permutation_items_gives_distinct_orders_per_base() -> None:
    """同じ元の質問から作る並びが、互いに異なり、元の並びとも異なることの確認。"""
    base = build_diagnostic_items(SAMPLES, DESCRIPTIONS, seeds=[0], conditions=["full"])
    items = build_permutation_items(base, num_permutations=3)
    for origin in base:
        orders = [
            tuple(item.question["criteria"])
            for item in items
            if item.meta["base_id"] == origin.item_id
        ]
        assert len(set(orders)) == 3, origin.item_id
        assert tuple(origin.question["criteria"]) not in orders, origin.item_id


def test_build_permutation_items_is_deterministic() -> None:
    """同じ入力から同じ並びが作られ、`item_id` が一意であることの確認。"""
    base = build_diagnostic_items(SAMPLES, DESCRIPTIONS, seeds=[0], conditions=["full"])
    first = build_permutation_items(base, num_permutations=2)
    second = build_permutation_items(base, num_permutations=2)
    assert [list(i.question["criteria"]) for i in first] == [
        list(i.question["criteria"]) for i in second
    ]
    assert len({i.item_id for i in first}) == len(first)


@pytest.mark.parametrize(
    ("num_permutations", "num_candidates", "expected"),
    [
        pytest.param(0, 8, "num_permutations", id="permutations_zero"),
        pytest.param(1, 1, "候補", id="single_candidate"),
        pytest.param(3, 2, "並べ", id="more_than_possible_orders"),
    ],
)
def test_build_permutation_items_rejects_invalid(
    num_permutations: int, num_candidates: int, expected: str
) -> None:
    """並べ替えの数が不正、または作れる並びの数を超える場合に ValueError になることの確認。"""
    base = build_diagnostic_items(
        SAMPLES,
        DESCRIPTIONS,
        seeds=[0],
        conditions=["none"],
        num_candidates=max(num_candidates, 2),
    )
    if num_candidates < 2:
        base = [
            replace(base[0], question={**base[0].question, "criteria": {"a": None}})
        ]
    with pytest.raises(ValueError, match=expected):
        build_permutation_items(base, num_permutations=num_permutations)


def test_summarize_permutation_invariant_probabilities() -> None:
    """順序が違っても確率が候補に追従する場合に、変動が 0 になることの確認。"""
    records = [
        make_permutation_record("q", 0, {"a": 0.7, "b": 0.2, "c": 0.1}),
        make_permutation_record("q", 1, {"c": 0.1, "a": 0.7, "b": 0.2}),
    ]
    summary = summarize_permutation(records)
    assert summary.count_questions == 1
    assert summary.mean_delta == pytest.approx(0.0)
    assert summary.max_delta == pytest.approx(0.0)
    assert summary.argmax_flip_rate == 0.0
    assert summary.within_threshold_rate == 1.0
    assert summary.passed is True


def test_summarize_permutation_averages_over_all_candidates() -> None:
    """平均が、全質問・全候補の差の平均であり、最大が質問内の最大差の最大であることの確認。"""
    records = [
        make_permutation_record("q", 0, {"a": 0.70, "b": 0.20, "c": 0.10}),
        make_permutation_record("q", 1, {"c": 0.12, "a": 0.64, "b": 0.24}),
        make_permutation_record("r", 0, {"a": 0.5, "b": 0.5}),
        make_permutation_record("r", 1, {"b": 0.5, "a": 0.5}),
    ]
    summary = summarize_permutation(records)
    assert summary.count_questions == 2
    assert summary.mean_delta == pytest.approx((0.06 + 0.04 + 0.02) / 5)
    assert summary.max_delta == pytest.approx(0.06)
    assert summary.within_threshold_rate == 0.5
    assert summary.passed is False


def test_summarize_permutation_compares_each_permutation_with_original() -> None:
    """入れ替えた並びが複数あるとき、それぞれを元の並びと比べることの確認。"""
    records = [
        make_permutation_record("q", 0, {"a": 0.6, "b": 0.4}),
        make_permutation_record("q", 1, {"b": 0.4, "a": 0.6}),
        make_permutation_record("q", 2, {"b": 0.3, "a": 0.7}),
    ]
    summary = summarize_permutation(records)
    # 差は、並び 1 が (0, 0)、並び 2 が (0.1, 0.1)。入れ替えた並び同士は比べない。
    assert summary.mean_delta == pytest.approx(0.2 / 4)
    assert summary.max_delta == pytest.approx(0.1)


def test_summarize_permutation_passes_on_mean_even_if_max_is_large() -> None:
    """一部の候補だけ大きく動いても、平均が許容値以下なら合格になることの確認。"""
    names = [f"c{i}" for i in range(20)]
    base = {n: 0.05 for n in names}
    moved = {**base, "c0": 0.10, "c1": 0.0}
    records = [
        make_permutation_record("q", 0, base),
        make_permutation_record("q", 1, moved),
    ]
    summary = summarize_permutation(records)
    assert summary.max_delta == pytest.approx(0.05)
    assert summary.mean_delta == pytest.approx(0.10 / 20)
    assert summary.passed is True


def test_summarize_permutation_uses_given_tolerance() -> None:
    """許容値の引数が、合否の判定に使われることの確認。"""
    records = [
        make_permutation_record("q", 0, {"a": 0.6, "b": 0.4}),
        make_permutation_record("q", 1, {"b": 0.38, "a": 0.62}),
    ]
    assert summarize_permutation(records, tolerance=0.01).passed is False
    assert summarize_permutation(records, tolerance=0.05).passed is True


def test_summarize_permutation_counts_argmax_flip() -> None:
    """並びによって選んだ候補が変わる質問が、反転として数えられることの確認。"""
    records = [
        make_permutation_record("q", 0, {"a": 0.55, "b": 0.45}),
        make_permutation_record("q", 1, {"b": 0.56, "a": 0.44}),
    ]
    summary = summarize_permutation(records)
    assert summary.argmax_flip_rate == 1.0
    assert summary.accuracy_range == pytest.approx(1.0)


def test_summarize_permutation_skips_incomplete_groups_and_failures() -> None:
    """失敗した記録を含む質問は集計から外し、`failed` に数えることの確認。"""
    failed = {
        **make_permutation_record("q", 1, {"a": 0.5, "b": 0.5}),
        "status": "error",
    }
    records = [
        make_permutation_record("q", 0, {"a": 0.5, "b": 0.5}),
        failed,
        make_permutation_record("r", 0, {"a": 0.9, "b": 0.1}),
        make_permutation_record("r", 1, {"b": 0.1, "a": 0.9}),
    ]
    summary = summarize_permutation(records)
    assert summary.count_questions == 1
    assert summary.failed_questions == 1


def test_summarize_permutation_skips_group_without_original() -> None:
    """元の並びの記録が無い質問を、集計から外すことの確認。"""
    records = [
        make_permutation_record("q", 1, {"a": 0.5, "b": 0.5}),
        make_permutation_record("q", 2, {"b": 0.5, "a": 0.5}),
        make_permutation_record("r", 0, {"a": 0.9, "b": 0.1}),
        make_permutation_record("r", 1, {"b": 0.1, "a": 0.9}),
    ]
    summary = summarize_permutation(records)
    assert summary.count_questions == 1
    assert summary.failed_questions == 1


def test_summarize_permutation_raises_without_usable_groups() -> None:
    """集計できる質問が無い場合に ValueError になることの確認。"""
    with pytest.raises(ValueError, match="並べ替え"):
        summarize_permutation([make_permutation_record("q", 0, {"a": 1.0})])


def test_run_permutation_diagnostic_with_fake_server() -> None:
    """順序に依らない疑似サーバーで、変動 0 と合格が出ることの確認。"""

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        answers: dict[str, Any] = {}
        for key, question in payload["questions"].items():
            names = sorted(question["criteria"])
            answers[key] = {
                "type": "choice",
                "choice": names[0],
                "probabilities": {n: 1.0 / len(names) for n in names},
                "gating": {"route": "fallback", "is_ood": False},
            }
        return 200, {"answers": answers}

    _, records, summary = run_permutation_diagnostic(
        query, SAMPLES, DESCRIPTIONS, seeds=[0], conditions=["full"], num_permutations=2
    )
    assert len(records) == len(SAMPLES) * 3
    assert summary.max_delta == pytest.approx(0.0)
    assert summary.passed is True


def test_parse_args_accepts_permutations() -> None:
    """`--permutations` が整数として解析され、省略時は `None` になることの確認。"""
    assert parse_args(["--permutations", "4"]).permutations == 4
    assert parse_args([]).permutations is None


# --- 順序入れ替えの診断: 異常入力、結合、表示、CLI ---


def make_position_biased_server(failing_marker: str | None = None) -> Any:
    """先頭の候補に確率を寄せる疑似サーバーを作る。`failing_marker` を含む発話は 500 を返す。"""

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        if failing_marker is not None and failing_marker in json.dumps(
            payload, ensure_ascii=False
        ):
            return 500, {"error": {"code": "internal", "message": "失敗"}}
        answers: dict[str, Any] = {}
        for key, question in payload["questions"].items():
            names = list(question["criteria"])
            rest = 0.4 / (len(names) - 1)
            answers[key] = {
                "type": "choice",
                "choice": names[0],
                "probabilities": {
                    name: (0.6 if index == 0 else rest)
                    for index, name in enumerate(names)
                },
                "gating": {"route": "fallback", "is_ood": False},
            }
        return 200, {"answers": answers}

    return query


def test_summarize_permutation_raises_for_records_without_permutation_meta() -> None:
    """並べ替えの情報を持たない記録を渡したときに、専用の ValueError になることの確認。"""
    record = make_record("full", True)
    with pytest.raises(ValueError, match="base_id"):
        summarize_permutation([record])


def test_summarize_permutation_raises_for_duplicated_original() -> None:
    """同じ質問に元の並びの記録が複数ある場合に ValueError になることの確認。"""
    records = [
        make_permutation_record("q", 0, {"a": 0.5, "b": 0.5}),
        make_permutation_record("q", 0, {"a": 0.5, "b": 0.5}),
    ]
    with pytest.raises(ValueError, match="元の並び"):
        summarize_permutation(records)


def test_build_permutation_items_rejects_duplicated_item_id() -> None:
    """元の質問の `item_id` が重複している場合に ValueError になることの確認。"""
    base = build_diagnostic_items(SAMPLES, DESCRIPTIONS, seeds=[0], conditions=["full"])
    with pytest.raises(ValueError, match="重複"):
        build_permutation_items([base[0], base[0]], num_permutations=1)


def test_run_permutation_diagnostic_detects_position_bias() -> None:
    """位置に依存するサーバーで、不合格、変動の大きさ、選択の反転が出ることの確認。"""
    _, _, summary = run_permutation_diagnostic(
        make_position_biased_server(),
        SAMPLES,
        DESCRIPTIONS,
        seeds=[0],
        conditions=["full"],
        num_candidates=4,
        num_permutations=2,
    )
    assert summary.passed is False
    assert summary.mean_delta > summary.tolerance
    assert summary.argmax_flip_rate > 0.0
    assert summary.within_threshold_rate < 1.0


def test_run_permutation_diagnostic_passes_tolerance_through() -> None:
    """`tolerance` を大きくすると、同じ記録でも合格になることの確認。"""
    kwargs: dict[str, Any] = {
        "seeds": [0],
        "conditions": ["full"],
        "num_candidates": 4,
        "num_permutations": 2,
    }
    strict = run_permutation_diagnostic(
        make_position_biased_server(), SAMPLES, DESCRIPTIONS, **kwargs
    )[2]
    loose = run_permutation_diagnostic(
        make_position_biased_server(), SAMPLES, DESCRIPTIONS, tolerance=1.0, **kwargs
    )[2]
    assert strict.passed is False
    assert loose.passed is True
    assert loose.tolerance == 1.0


def test_run_permutation_diagnostic_counts_failed_questions() -> None:
    """推論に失敗した質問が、集計から外れて `failed_questions` に数えられることの確認。"""
    _, _, summary = run_permutation_diagnostic(
        make_position_biased_server(failing_marker="発話 0。"),
        SAMPLES,
        DESCRIPTIONS,
        seeds=[0],
        conditions=["full"],
        num_candidates=4,
        num_permutations=1,
    )
    assert summary.failed_questions == 1
    assert summary.count_questions == len(SAMPLES) - 1


def test_run_permutation_diagnostic_with_candidate_counts_and_key_styles() -> None:
    """候補数の並びと識別子形式を渡しても、質問が衝突せず全件が集計されることの確認。"""
    items, records, summary = run_permutation_diagnostic(
        make_position_biased_server(),
        SAMPLES,
        DESCRIPTIONS,
        seeds=[0],
        conditions=["none"],
        num_candidates=[4, 6],
        num_permutations=1,
        key_styles=["snake_case"],
    )
    assert len({item.item_id for item in items}) == len(items) == len(SAMPLES) * 2 * 2
    assert len(records) == len(items)
    assert summary.count_questions == len(SAMPLES) * 2


@pytest.mark.parametrize(
    ("passed", "expected", "unexpected"),
    [
        pytest.param(True, "合格", "不合格", id="passed"),
        pytest.param(False, "不合格", None, id="failed"),
    ],
)
def test_format_permutation_summary_shows_verdict(
    passed: bool, expected: str, unexpected: str | None
) -> None:
    """合否の表示が切り替わり、平均と最大が百分率で出ることの確認。"""
    summary = PermutationSummary(
        count_questions=10,
        failed_questions=2,
        tolerance=0.0065,
        mean_delta=0.0042,
        max_delta=0.05,
        within_threshold_rate=0.9,
        argmax_flip_rate=0.1,
        accuracy_range=0.02,
        passed=passed,
    )
    text = format_permutation_summary(summary)
    assert expected in text
    if unexpected is not None:
        assert unexpected not in text
    assert "0.420%" in text
    assert "5.000%" in text
    assert "質問数 10" in text
    assert "90.0%" in text


def test_main_with_permutations_prints_summary_and_saves_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--permutations` 指定で集計が表示され、3 種類の保存物が作られることの確認。"""
    samples_path = tmp_path / "samples.jsonl"
    _write_samples(samples_path)
    monkeypatch.setattr(
        choice_diagnostic, "http_query_fn", lambda *_: make_position_biased_server()
    )
    output_dir = tmp_path / "out"
    assert choice_diagnostic.main(
        [
            "--samples",
            str(samples_path),
            "--seeds",
            "0",
            "--conditions",
            "none",
            "--num-candidates",
            "4",
            "--permutations",
            "2",
            "--output-dir",
            str(output_dir),
        ]
    ) == 0  # fmt: skip
    out = capsys.readouterr().out
    assert "不合格" in out
    payload = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert payload["count_questions"] == 12
    assert payload["passed"] is False
    items = (output_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
    records = (output_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(items) == len(records) == 12 * 3
    first_meta = json.loads(items[0])["meta"]
    assert first_meta["base_id"] == "none-0-0"
    assert first_meta["permutation_index"] == 0


def test_main_with_permutations_refuses_existing_output_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """保存先が既に存在する場合に、推論せず終了することの確認。"""
    samples_path = tmp_path / "samples.jsonl"
    _write_samples(samples_path)
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    with pytest.raises(SystemExit) as raised:
        choice_diagnostic.main(
            ["--samples", str(samples_path), "--permutations", "1",
             "--output-dir", str(output_dir)]
        )  # fmt: skip
    assert raised.value.code == 2


# --- 空欄の候補の書き方 ---

BANKING77_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "benchmarks"
    / "banking77_ja_test.jsonl"
)


@pytest.mark.parametrize(
    ("blank_style", "identifier", "description", "expected"),
    [
        pytest.param("identifier", "activate_my_card", None, None, id="identifier_null"),
        pytest.param("identifier", "activate_my_card", "", "", id="identifier_empty"),
        pytest.param("identifier", "card_lost", "紛失。", "紛失。", id="identifier_filled"),
        pytest.param("split", "activate_my_card", None, "activate my card", id="split_snake"),
        pytest.param("split", "activateMyCard", None, "activate my card", id="split_camel"),
        pytest.param("split", "act_crd", None, "act crd", id="split_abbrev"),
        pytest.param("split", "cat_01", None, "cat 01", id="split_sequential"),
        pytest.param("split", "Refund", None, "refund", id="split_capitalized_word"),
        pytest.param("split", "refund", None, None, id="split_unchanged_word"),
        pytest.param("split", "refund", "", "", id="split_unchanged_keeps_empty"),
        pytest.param(
            "split", "refund", " 　\t", " 　\t",
            id="split_unchanged_keeps_whitespace",
        ),
        pytest.param("split", "カード有効化", None, None, id="split_japanese"),
        pytest.param("split", "A", None, None, id="split_symbolic_letter"),
        pytest.param("split", "10", None, None, id="split_symbolic_number"),
        pytest.param("split", "card_lost", "", "card lost", id="split_empty"),
        pytest.param("split", "card_lost", " \u3000\t", "card lost", id="split_whitespace"),
        pytest.param("split", "card_lost", "\x1c", "\x1c", id="split_non_rust_whitespace"),
        pytest.param("split", "card_lost", "紛失。", "紛失。", id="split_filled"),
        pytest.param("split", "card_lost", "card_lost", "card_lost", id="split_filled_with_key"),
        pytest.param(
            "placeholder", "activate_my_card", None, "activate_my_card (説明なし)",
            id="placeholder_snake",
        ),
        pytest.param(
            "placeholder", "カード有効化", None, "カード有効化 (説明なし)",
            id="placeholder_japanese",
        ),
        pytest.param("placeholder", "A", None, "A (説明なし)", id="placeholder_symbolic"),
        pytest.param(
            "placeholder", "card_lost", "", "card_lost (説明なし)",
            id="placeholder_empty",
        ),
        pytest.param(
            "placeholder", "card_lost", " \u3000", "card_lost (説明なし)",
            id="placeholder_whitespace",
        ),
        pytest.param(
            "placeholder", "card_lost", "\x1c", "\x1c", id="placeholder_non_rust_whitespace"
        ),
        pytest.param("placeholder", "card_lost", "紛失。", "紛失。", id="placeholder_filled"),
    ],
)  # fmt: skip
def test_apply_blank_style_rewrites_only_target_descriptions(
    blank_style: str, identifier: str, description: str | None, expected: str | None
) -> None:
    """書き方ごとに、対象の空欄だけが書き換わることの確認。"""
    result = apply_blank_style({identifier: description}, blank_style)
    assert result == {identifier: expected}


@pytest.mark.parametrize("blank_style", ["identifier", "split", "placeholder"])
def test_apply_blank_style_keeps_order_and_input(blank_style: str) -> None:
    """候補の順序が変わらず、入力の対応が書き換わらないことの確認。"""
    criteria: dict[str, str | None] = {"b_key": None, "a_key": "説明。", "c_key": None}
    original = dict(criteria)
    result = apply_blank_style(criteria, blank_style)
    assert list(result) == ["b_key", "a_key", "c_key"]
    assert result["a_key"] == "説明。"
    assert criteria == original
    assert result is not criteria


@pytest.mark.parametrize("blank_style", ["identifier", "split", "placeholder"])
def test_apply_blank_style_accepts_empty_criteria(blank_style: str) -> None:
    """候補が無い場合に、空の対応を返すことの確認。"""
    assert apply_blank_style({}, blank_style) == {}


@pytest.mark.parametrize(
    "criteria",
    [{}, {"card_lost": None}, {"card_lost": "説明。"}],
    ids=["empty", "blank", "filled"],
)
def test_apply_blank_style_rejects_unknown_style(
    criteria: dict[str, str | None],
) -> None:
    """未知の書き方は、候補の内容によらず ValueError になることの確認。"""
    with pytest.raises(ValueError, match="書き方"):
        apply_blank_style(criteria, "mystery")


def test_blank_styles_lists_current_split_and_placeholder() -> None:
    """書き方の一覧と順序の確認。"""
    assert BLANK_STYLES == ("identifier", "split", "placeholder")


def test_build_items_default_blank_style_keeps_items_unchanged() -> None:
    """既定の書き方を明示しても、省略した場合と同じ項目になり、`meta` が増えないことの確認。"""
    omitted = build_diagnostic_items(SAMPLES, DESCRIPTIONS, seeds=[0])
    explicit = build_diagnostic_items(
        SAMPLES, DESCRIPTIONS, seeds=[0], blank_style="identifier"
    )
    assert explicit == omitted
    assert all("blank_style" not in item.meta for item in omitted)


@pytest.mark.parametrize("blank_style", ["split", "placeholder"])
def test_build_items_blank_style_keeps_ids_labels_and_gold_empty(
    blank_style: str,
) -> None:
    """書き方を変えても、識別子、State、正解、候補の順序、空欄の記録が変わらないことの確認。"""
    base = build_diagnostic_items(SAMPLES, DESCRIPTIONS, seeds=[0, 1])
    styled = build_diagnostic_items(
        SAMPLES, DESCRIPTIONS, seeds=[0, 1], blank_style=blank_style
    )
    assert len(styled) == len(base)
    for before, after in zip(base, styled, strict=True):
        assert (after.item_id, after.state, after.label) == (
            before.item_id,
            before.state,
            before.label,
        )
        assert list(after.question["criteria"]) == list(before.question["criteria"])
        assert after.question["instructions"] == before.question["instructions"]
        assert after.meta == {**before.meta, "blank_style": blank_style}
    assert any(item.meta.get("gold_empty") is True for item in styled)


@pytest.mark.parametrize(
    ("blank_style", "render"),
    [
        pytest.param("split", lambda key: key.replace("_", " "), id="split"),
        pytest.param("placeholder", lambda key: f"{key} (説明なし)", id="placeholder"),
    ],
)
def test_build_items_half_rewrites_only_blank_candidates(
    blank_style: str, render: Callable[[str], str]
) -> None:
    """`half` で、空欄だった候補だけが書き換わることの確認。"""
    base = build_diagnostic_items(SAMPLES, DESCRIPTIONS, [0], ["half"])
    styled = build_diagnostic_items(
        SAMPLES, DESCRIPTIONS, [0], ["half"], blank_style=blank_style
    )
    for before, after in zip(base, styled, strict=True):
        for key, description in before.question["criteria"].items():
            expected = render(key) if description is None else description
            assert after.question["criteria"][key] == expected


@pytest.mark.parametrize("condition", ["full", "symbol_full", "symbol_none"])
def test_build_items_split_keeps_questions_without_target_blanks(
    condition: str,
) -> None:
    """分割の対象になる空欄が無い条件では、`split` でも質問が変わらないことの確認。"""
    base = build_diagnostic_items(SAMPLES, DESCRIPTIONS, [0], [condition])
    styled = build_diagnostic_items(
        SAMPLES, DESCRIPTIONS, [0], [condition], blank_style="split"
    )
    assert [item.question for item in styled] == [item.question for item in base]


def test_build_items_rejects_unknown_blank_style() -> None:
    """未知の書き方で、項目を作らずに ValueError になることの確認。"""
    with pytest.raises(ValueError, match="書き方"):
        build_diagnostic_items([], DESCRIPTIONS, blank_style="mystery")


def test_banking77_split_rewrites_ascii_key_styles_only() -> None:
    """実データで、英語の識別子の 4 形式は全候補が分割され、日本語の短い名前は変わらないことの確認。"""
    samples, descriptions = load_samples(BANKING77_PATH)
    styled = build_diagnostic_items(
        samples,
        descriptions,
        seeds=[0],
        conditions=["none"],
        key_styles=KEY_STYLES,
        blank_style="split",
    )
    by_style: dict[str, list[dict[str, str | None]]] = {}
    for item in styled:
        by_style.setdefault(item.meta["key_style"], []).append(
            item.question["criteria"]
        )
    assert set(by_style) == set(KEY_STYLES)
    for style in ("snake_case", "camel_case", "abbrev", "sequential"):
        for criteria in by_style[style]:
            assert all(
                value is not None and value != key and value == value.lower()
                for key, value in criteria.items()
            ), style
    assert all(
        value is None
        for criteria in by_style["ja_short"]
        for value in criteria.values()
    )
    # 同じ意図の `snake_case` と `camel_case` は、分割すると同じ説明文になる。
    assert [list(c.values()) for c in by_style["snake_case"]] == [
        list(c.values()) for c in by_style["camel_case"]
    ]


def test_run_permutation_diagnostic_applies_blank_style_to_all_orders() -> None:
    """元の並びと入れ替えた並びの両方に、指定した書き方が適用されることの確認。"""
    items, _, _ = run_permutation_diagnostic(
        make_server(),
        SAMPLES,
        DESCRIPTIONS,
        seeds=[0],
        conditions=["none"],
        num_candidates=4,
        num_permutations=2,
        blank_style="split",
    )
    assert len(items) == len(SAMPLES) * 3
    for item in items:
        assert item.meta["blank_style"] == "split"
        assert all(
            value == key.replace("_", " ")
            for key, value in item.question["criteria"].items()
        )


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        pytest.param([], "identifier", id="default"),
        pytest.param(["--blank-style", "identifier"], "identifier", id="identifier"),
        pytest.param(["--blank-style", "split"], "split", id="split"),
        pytest.param(["--blank-style", "placeholder"], "placeholder", id="placeholder"),
    ],
)
def test_parse_args_accepts_blank_style(argv: list[str], expected: str) -> None:
    """`--blank-style` の既定値と指定値の確認。"""
    assert parse_args(argv).blank_style == expected


def test_parse_args_rejects_unknown_blank_style(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """未知の書き方を指定した場合に、選択肢の誤りとして終了することの確認。"""
    with pytest.raises(SystemExit) as raised:
        parse_args(["--blank-style", "mystery"])
    assert raised.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("style_args", "recorded_style", "render"),
    [
        pytest.param([], None, lambda _key: None, id="default"),
        pytest.param(
            ["--blank-style", "split"],
            "split",
            lambda key: key.replace("_", " "),
            id="split",
        ),
        pytest.param(
            ["--blank-style", "placeholder"],
            "placeholder",
            lambda key: f"{key} (説明なし)",
            id="placeholder",
        ),
    ],
)
@pytest.mark.parametrize(
    "extra_args",
    [
        pytest.param([], id="single"),
        pytest.param(["--permutations", "2"], id="permutations"),
    ],
)
def test_main_applies_blank_style_to_saved_and_sent_questions(
    extra_args: list[str],
    style_args: list[str],
    recorded_style: str | None,
    render: Callable[[str], str | None],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--blank-style` の指定と省略が、送る質問と保存する質問の両方に反映されることの確認。"""
    samples_path = tmp_path / "samples.jsonl"
    _write_samples(samples_path)
    server = make_server()
    sent: list[dict[str, str | None]] = []

    def recording_query(payload: dict[str, Any]) -> tuple[int, Any]:
        sent.extend(question["criteria"] for question in payload["questions"].values())
        return server(payload)

    monkeypatch.setattr(choice_diagnostic, "http_query_fn", lambda *_: recording_query)
    output_dir = tmp_path / "out"
    assert choice_diagnostic.main(
        [
            "--samples",
            str(samples_path),
            "--seeds",
            "0",
            "--conditions",
            "none",
            "--num-candidates",
            "4",
            "--output-dir",
            str(output_dir),
            *style_args,
            *extra_args,
        ]
    ) == 0  # fmt: skip
    lines = (output_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    assert rows
    assert sent == [row["question"]["criteria"] for row in rows]
    for row in rows:
        assert row["meta"].get("blank_style") == recorded_style
        criteria = row["question"]["criteria"]
        assert criteria == {key: render(key) for key in criteria}


# --- 受け皿の意図の除外 ---


def _write_samples_with_catch_all(path: Path) -> None:
    """通常の意図 12 件と受け皿の意図を、1 発話ずつ持つ疑似の発話の JSONL を書き出す。"""
    intents = [*list(BANKING77_INTENTS)[:12], "other_or_unsupported"]
    rows = [
        {
            "sample_id": f"s{i}",
            "state": f"発話 {i}。",
            "target": intent,
            "intent_description": f"説明文 {i}。",
        }
        for i, intent in enumerate(intents)
    ]
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def test_load_samples_excludes_catch_all_intent_by_default(tmp_path: Path) -> None:
    """既定では、受け皿の意図の発話と説明文を読み込まないことの確認。"""
    path = tmp_path / "samples.jsonl"
    _write_samples_with_catch_all(path)
    samples, descriptions = load_samples(path)
    assert [s["sample_id"] for s in samples] == [f"s{i}" for i in range(12)]
    assert list(descriptions) == list(BANKING77_INTENTS)[:12]


def test_load_samples_keeps_catch_all_intent_when_requested(tmp_path: Path) -> None:
    """指定がある場合は、受け皿の意図も読み込むことの確認。"""
    path = tmp_path / "samples.jsonl"
    _write_samples_with_catch_all(path)
    samples, descriptions = load_samples(path, include_catch_all=True)
    assert len(samples) == len(descriptions) == 13
    assert samples[-1]["target"] == "other_or_unsupported"


@pytest.mark.parametrize(
    ("include_catch_all", "num_samples", "num_intents"),
    [(False, 152, 76), (True, 154, 77)],
)
def test_load_samples_counts_of_bundled_banking77(
    include_catch_all: bool, num_samples: int, num_intents: int
) -> None:
    """同梱の Banking77-ja の発話数と意図数が、指定の有無で決まることの確認。"""
    samples, descriptions = load_samples(
        BANKING77_PATH, include_catch_all=include_catch_all
    )
    assert (len(samples), len(descriptions)) == (num_samples, num_intents)


@pytest.mark.parametrize(
    ("options", "expected"), [([], False), (["--include-catch-all"], True)]
)
@pytest.mark.parametrize("mode", [[], ["--permutations", "1"]])
def test_main_includes_catch_all_intent_only_when_requested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: list[str],
    expected: bool,
    mode: list[str],
) -> None:
    """`--include-catch-all` の指定がある場合だけ、受け皿の意図の発話と候補が加わることの確認。"""
    samples_path = tmp_path / "samples.jsonl"
    _write_samples_with_catch_all(samples_path)
    monkeypatch.setattr(choice_diagnostic, "http_query_fn", lambda *_: make_server())
    output_dir = tmp_path / "out"
    assert choice_diagnostic.main(
        [
            "--samples",
            str(samples_path),
            "--seeds",
            "0",
            "--conditions",
            "full",
            "--output-dir",
            str(output_dir),
            *mode,
            *options,
        ]
    ) == 0  # fmt: skip
    lines = (output_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
    items = [json.loads(line) for line in lines]
    candidates = [set(item["question"]["criteria"]) for item in items]
    assert any("other_or_unsupported" in c for c in candidates) is expected
    # 順序の入れ替えを測る場合は、1 発話につき元の並びと入れ替えた並びの 2 件になる。
    assert len(items) == (12 + int(expected)) * (2 if mode else 1)
    assert any(item["meta"]["sample_id"] == "s12" for item in items) is expected
