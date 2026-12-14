"""Choice 並列キーセットモジュールのユニットテスト。

5 種類の識別子表記形式 (`snake_case`, `camel_case`, `ja_short`, `abbrev`, `sequential`)
の変換規則、77 意図との 1 対 1 対応、および境界・異常系を検証する。
"""

import json
import re
from pathlib import Path

import pytest

from eval.choice.choice_keysets import (
    BANKING77_ABBREV_KEYS,
    BANKING77_INTENTS,
    BANKING77_JA_SHORT_KEYS,
    KEY_STYLES,
    build_banking77_key_maps,
    build_sequential_key_map,
    get_banking77_key_map,
    to_camel_case,
    validate_key_map,
)

BENCHMARK_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "benchmarks"
    / "banking77_ja_test.jsonl"
)


@pytest.mark.parametrize(
    ("snake_key", "expected"),
    [
        pytest.param("activate_my_card", "activateMyCard", id="multi_word"),
        pytest.param("age_limit", "ageLimit", id="two_words"),
        pytest.param("other", "other", id="single_word"),
        pytest.param("top_up_by_card_charge", "topUpByCardCharge", id="many_words"),
    ],
)
def test_to_camel_case_converts_valid_keys(snake_key: str, expected: str) -> None:
    """`snake_case` 識別子が `camelCase` に変換されることの確認。"""
    assert to_camel_case(snake_key) == expected


@pytest.mark.parametrize(
    "invalid_key",
    [
        pytest.param("", id="empty"),
        pytest.param("   ", id="whitespace"),
        pytest.param("_leading", id="leading_underscore"),
        pytest.param("trailing_", id="trailing_underscore"),
        pytest.param("double__underscore", id="double_underscore"),
        pytest.param("has space", id="space_inside"),
    ],
)
def test_to_camel_case_rejects_invalid_keys(invalid_key: str) -> None:
    """不正な `snake_case` 識別子で ValueError になることの確認。"""
    with pytest.raises(ValueError):
        to_camel_case(invalid_key)


def test_build_sequential_key_map_pads_to_at_least_two_digits() -> None:
    """9 件以下の場合は 2 桁、100 件以上の場合は 3 桁でゼロ埋めされることの確認。"""
    small = build_sequential_key_map(["a", "b", "c"])
    assert small == {"a": "cat_01", "b": "cat_02", "c": "cat_03"}

    hundred = build_sequential_key_map([f"k{i}" for i in range(100)])
    assert hundred["k0"] == "cat_001"
    assert hundred["k99"] == "cat_100"


@pytest.mark.parametrize(
    ("intents", "prefix"),
    [
        pytest.param([], "cat_", id="empty_intents"),
        pytest.param(["a", "a"], "cat_", id="duplicate_intents"),
        pytest.param(["a", " "], "cat_", id="blank_intent"),
        pytest.param(["a", "b"], "", id="empty_prefix"),
        pytest.param(["a", "b"], "  ", id="blank_prefix"),
    ],
)
def test_build_sequential_key_map_rejects_invalid_input(
    intents: list[str], prefix: str
) -> None:
    """空・重複・不正接頭辞で ValueError になることの確認。"""
    with pytest.raises(ValueError):
        build_sequential_key_map(intents, prefix=prefix)


def test_validate_key_map_accepts_bijection() -> None:
    """1 対 1 対応の辞書が検証を通過することの確認。"""
    validate_key_map({"a": "x", "b": "y"}, ["a", "b"])


@pytest.mark.parametrize(
    ("key_map", "expected_intents"),
    [
        pytest.param({"a": "x"}, ["a", "b"], id="missing_intent"),
        pytest.param({"a": "x", "b": "y", "c": "z"}, ["a", "b"], id="extra_intent"),
        pytest.param({"a": "x", "b": ""}, ["a", "b"], id="empty_mapped_value"),
        pytest.param({"a": "x", "b": "   "}, ["a", "b"], id="blank_mapped_value"),
        pytest.param({"a": "x", "b": "x"}, ["a", "b"], id="duplicate_mapped_value"),
        pytest.param({"a": "x", "b": " x "}, ["a", "b"], id="duplicate_after_strip"),
        pytest.param({"a": "x"}, ["a", "a"], id="duplicate_expected_intents"),
    ],
)
def test_validate_key_map_rejects_broken_bijection(
    key_map: dict[str, str], expected_intents: list[str]
) -> None:
    """欠落・余剰・空値・重複値で ValueError になることの確認。"""
    with pytest.raises(ValueError):
        validate_key_map(key_map, expected_intents)


def test_banking77_intents_match_benchmark_jsonl() -> None:
    """定義された 77 意図が Banking77-ja ベンチマーク JSONL と完全一致することの確認。"""
    with BENCHMARK_PATH.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    benchmark_intents = list(dict.fromkeys(row["target"] for row in rows))
    assert len(BANKING77_INTENTS) == 77
    assert list(BANKING77_INTENTS) == benchmark_intents


def test_all_five_key_styles_are_valid_bijections() -> None:
    """5 種類の並列キーセットがすべて 77 意図と 1 対 1 対応することの確認。"""
    key_maps = build_banking77_key_maps()
    assert list(key_maps) == list(KEY_STYLES)
    for style, key_map in key_maps.items():
        validate_key_map(key_map, BANKING77_INTENTS)
        assert len(key_map) == 77, f"{style} の件数が 77 ではありません。"


def test_style_specific_formats() -> None:
    """各表記形式の文字列が想定された書式に従うことの確認。"""
    key_maps = build_banking77_key_maps()

    # snake_case: 原典と一致し、小文字 ASCII とアンダースコアのみ。
    assert key_maps["snake_case"] == {k: k for k in BANKING77_INTENTS}

    # camel_case: 空白・アンダースコアを含まず、先頭小文字の英数字のみ。
    for key in key_maps["camel_case"].values():
        assert re.fullmatch(r"[a-z][A-Za-z0-9]*", key), key
    assert key_maps["camel_case"]["activate_my_card"] == "activateMyCard"

    # ja_short: ASCII のみのキーや句点を含む文ではなく、短い日本語表現であること。
    for key in key_maps["ja_short"].values():
        assert not key.isascii(), key
        assert "。" not in key, key
    assert key_maps["ja_short"]["activate_my_card"] == "カード有効化"

    # abbrev: 小文字 ASCII とアンダースコアから成り、元の snake_case より短いか同等で、区別可能であること。
    for orig, abbr in key_maps["abbrev"].items():
        assert re.fullmatch(r"[a-z0-9_]+", abbr), abbr
        assert abbr != orig, orig
    assert key_maps["abbrev"]["activate_my_card"] == "act_crd"
    assert key_maps["abbrev"]["lost_or_stolen_card"] == "lost_crd"

    # sequential: cat_01〜cat_77 であること。
    assert list(key_maps["sequential"].values()) == [
        f"cat_{i:02d}" for i in range(1, 78)
    ]


def test_get_banking77_key_map_supports_subset_with_canonical_sequential_ids() -> None:
    """部分集合を渡した場合でも、`sequential` が基準の通し番号を保つことの確認。"""
    subset = ["other_or_unsupported", "activate_my_card"]
    seq_map = get_banking77_key_map("sequential", subset)
    assert seq_map == {
        "other_or_unsupported": "cat_77",
        "activate_my_card": "cat_01",
    }


@pytest.mark.parametrize(
    ("style", "intents"),
    [
        pytest.param("unknown_style", BANKING77_INTENTS, id="unknown_style"),
        pytest.param("snake_case", [], id="empty_intents"),
        pytest.param(
            "camel_case",
            ["activate_my_card", "activate_my_card"],
            id="duplicate_intents",
        ),
        pytest.param("ja_short", ["unknown_intent"], id="unknown_intent"),
    ],
)
def test_get_banking77_key_map_rejects_invalid_args(
    style: str, intents: list[str]
) -> None:
    """不正な表記形式または意図一覧で ValueError になることの確認。"""
    with pytest.raises(ValueError):
        get_banking77_key_map(style, intents)


@pytest.mark.parametrize(
    "styles",
    [
        pytest.param([], id="empty_styles"),
        pytest.param(["snake_case", "snake_case"], id="duplicate_styles"),
        pytest.param(["snake_case", "mystery"], id="unknown_style"),
    ],
)
def test_build_banking77_key_maps_rejects_invalid_styles(styles: list[str]) -> None:
    """不正な表記形式リストで ValueError になることの確認。"""
    with pytest.raises(ValueError):
        build_banking77_key_maps(styles)


def test_static_dictionaries_cover_exact_77_intents() -> None:
    """静的定義辞書が過不足なく 77 意図と一致することの確認。"""
    assert set(BANKING77_JA_SHORT_KEYS) == set(BANKING77_INTENTS)
    assert set(BANKING77_ABBREV_KEYS) == set(BANKING77_INTENTS)
