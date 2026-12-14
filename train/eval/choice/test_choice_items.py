"""`eval.choice.choice_items` のテスト。

サーバーを起動せず、発話の読み込みと、条件ごとの質問の組み立てを確かめる。
"""

import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from eval.choice.choice_items import (
    BLANK_STYLES,
    CONDITIONS,
    DEFAULT_SAMPLES_PATH,
    SYMBOLS,
    apply_blank_style,
    build_candidates,
    build_condition_question,
    build_diagnostic_items,
    load_samples,
)
from eval.choice.choice_keysets import BANKING77_INTENTS, KEY_STYLES

BANKING77_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "benchmarks"
    / "banking77_ja_test.jsonl"
)

DESCRIPTIONS = {f"intent_{i}": f"説明文 {i}。" for i in range(12)}


SAMPLES = [
    {"sample_id": f"s{i}", "state": f"発話 {i}。", "target": f"intent_{i}"}
    for i in range(6)
]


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


def test_build_items_with_single_element_sequence_adds_prefix() -> None:
    """要素数 1 の並びでも `k<K>-` の接頭辞が付くことの確認。"""
    items = build_diagnostic_items(
        SAMPLES, DESCRIPTIONS, seeds=[0], conditions=["full"], num_candidates=[8]
    )
    assert items[0].item_id == "k8-full-0-0"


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


def test_default_samples_path_does_not_depend_on_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """既定の発話のファイルは、実行したディレクトリによらず、見つかる。"""
    monkeypatch.chdir(tmp_path)

    assert DEFAULT_SAMPLES_PATH.is_absolute()
    assert DEFAULT_SAMPLES_PATH.is_file()
