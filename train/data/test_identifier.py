"""候補の識別子を語に区切るモジュールのユニットテスト。

候補ごとの入力と期待値の対応表は `identifier_split_cases.json`、
質問の全候補を見て決める場合の対応表は `identifier_collision_cases.json` から読む。
"""

import json
from pathlib import Path
from typing import Any

import pytest

from data.identifier import (
    has_description,
    is_symbolic_identifier,
    resolve_choice_criteria,
    resolve_choice_description,
    split_identifier,
)

CASES_PATH = Path(__file__).with_name("identifier_split_cases.json")
CASES: list[dict[str, Any]] = json.loads(CASES_PATH.read_text(encoding="utf-8"))

COLLISION_CASES_PATH = Path(__file__).with_name("identifier_collision_cases.json")
COLLISION_CASES: list[dict[str, Any]] = json.loads(
    COLLISION_CASES_PATH.read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_resolve_choice_description_matches_case_table(case: dict[str, Any]) -> None:
    """対応表の識別子と説明文から、期待した文字列が決まることを確かめる。"""
    actual = resolve_choice_description(case["identifier"], case["description"])
    assert actual == case["expected"]


@pytest.mark.parametrize(
    "case", COLLISION_CASES, ids=[case["name"] for case in COLLISION_CASES]
)
def test_resolve_choice_criteria_matches_case_table(case: dict[str, Any]) -> None:
    """対応表の全候補から、衝突を考慮した文字列が候補の順に決まることを確かめる。"""
    criteria = {
        candidate["identifier"]: candidate["description"]
        for candidate in case["candidates"]
    }
    original = dict(criteria)

    actual = resolve_choice_criteria(criteria)

    expected = [
        (candidate["identifier"], candidate["expected"])
        for candidate in case["candidates"]
    ]
    assert list(actual.items()) == expected
    assert criteria == original


@pytest.mark.parametrize(
    "identifier",
    [
        "A",
        "b",
        "q1",
        "1",
        "10",
        "123",
        "-",
        "",
        "___",
        " A ",
        "\u3000A\u3000",
        "\tab\n",
    ],
    ids=ascii,
)
def test_is_symbolic_identifier_accepts_symbolic(identifier: str) -> None:
    """短い識別子と、英字を含まない識別子を、記号的と判定することを確かめる。"""
    assert is_symbolic_identifier(identifier) is True


@pytest.mark.parametrize(
    "identifier",
    [
        "activate_my_card",
        "tech_support",
        "yes",
        "abc",
        "a_b",
        "高",
        "解約",
        "緊急度1",
        "é",
        "\x1cab",
    ],
    ids=ascii,
)
def test_is_symbolic_identifier_rejects_meaningful(identifier: str) -> None:
    """3 文字以上の英字を含む識別子と ASCII 以外の識別子を、記号的でないと判定することを確かめる。

    `\\x1cab` は、U+001C を空白として除くと 2 文字になるが、空白には含めないため 3 文字である。
    """
    assert is_symbolic_identifier(identifier) is False


@pytest.mark.parametrize(
    ("identifier", "expected"),
    [
        ("A", "a"),
        ("q1", "q 1"),
        ("1_000", "1 000"),
        ("ID", "id"),
        ("", ""),
        ("___", ""),
        (" \t-. ", ""),
    ],
    ids=ascii,
)
def test_split_identifier_applies_rule_regardless_of_target(
    identifier: str, expected: str
) -> None:
    """記号的な識別子や区切りだけの識別子にも、同じ規則で区切ることを確かめる。"""
    assert split_identifier(identifier) == expected


@pytest.mark.parametrize(
    "identifier",
    ["カード", "PIN_ロック", "café", "ＡＴＭ", "\u3000card", "card\u00a0lost"],
    ids=ascii,
)
def test_split_identifier_rejects_non_ascii(identifier: str) -> None:
    """ASCII 以外の文字を含む識別子を拒否することを確かめる。"""
    with pytest.raises(ValueError, match="ASCII"):
        split_identifier(identifier)


@pytest.mark.parametrize(
    "identifier",
    list(
        dict.fromkeys(
            case["identifier"] for case in CASES if case["identifier"].isascii()
        )
    ),
    ids=ascii,
)
def test_split_identifier_is_idempotent(identifier: str) -> None:
    """対応表の ASCII の識別子で、区切った結果を再び区切っても変わらないことを確かめる。"""
    once = split_identifier(identifier)
    assert split_identifier(once) == once


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("カードの有効化", True),
        ("a", True),
        (" a ", True),
        (None, False),
        ("", False),
        (" ", False),
        ("\t\n\r", False),
        ("\u3000", False),
        ("\u00a0\u2003", False),
        ("\x1c", True),
        ("\u200b", True),
    ],
    ids=[
        "japanese",
        "single_char",
        "padded",
        "none",
        "empty",
        "space",
        "ascii_whitespace",
        "ideographic_space",
        "unicode_whitespace",
        "control_char_is_not_whitespace",
        "zero_width_space_is_not_whitespace",
    ],
)
def test_has_description_follows_identifier_fallback_rule(
    description: str | None, expected: bool
) -> None:
    """説明文の有無が、識別子を入力に使う条件の否定と一致することを確かめる。

    空白は Rust の `char::is_whitespace` と同じ範囲で、U+001C と U+200B は空白に含まれない。
    """
    assert has_description(description) is expected
    # 識別子を入力に使わない (説明文をそのまま使う) ことと同値になる。
    resolved = resolve_choice_description("lost_card", description)
    assert (resolved == description) is expected
