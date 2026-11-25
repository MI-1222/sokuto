"""`criteria` のオブジェクトと配列を JSON 文字列に直すモジュールのユニットテスト。

入力と期待値の対応表は `criteria_json_cases.json` から読む。
"""

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from data.criteria_json import serialize_criteria_json

CASES_PATH = Path(__file__).with_name("criteria_json_cases.json")
CASES: list[dict[str, str]] = json.loads(CASES_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_serialize_criteria_json_matches_case_table(case: dict[str, str]) -> None:
    """対応表の入力から、期待した JSON 文字列ができることを確かめる。"""
    value = json.loads(case["input_json"])
    original = copy.deepcopy(value)

    actual = serialize_criteria_json(value)

    assert actual == case["expected"]
    assert value == original


@pytest.mark.parametrize(
    "value",
    ["低い", 1, 1.5, True, None, ("低い",)],
    ids=["str", "int", "float", "bool", "none", "tuple"],
)
def test_serialize_criteria_json_rejects_non_container_top_level(value: Any) -> None:
    """最上位がオブジェクトでも配列でもない値は拒否することを確かめる。"""
    with pytest.raises(TypeError):
        serialize_criteria_json(value)


@pytest.mark.parametrize(
    "value",
    [
        [1.0],
        {"a": 1e-05},
        {"a": [{"b": float("nan")}]},
        [float("inf")],
        {1: "a"},
        {"a": {None: 1}},
        {True: 1},
        [("a",)],
        {"a": {"b"}},
        [b"a"],
    ],
    ids=[
        "float",
        "small_float",
        "nested_nan",
        "infinity",
        "int_key",
        "nested_none_key",
        "bool_key",
        "nested_tuple",
        "nested_set",
        "bytes",
    ],
)
def test_serialize_criteria_json_rejects_unsupported_types(value: Any) -> None:
    """推論側と同じ文字列にできない型の値とキーは拒否することを確かめる。"""
    with pytest.raises(TypeError):
        serialize_criteria_json(value)


@pytest.mark.parametrize(
    "value",
    [
        [2**64],
        {"a": -(2**63) - 1},
        ["\ud800"],
        {"\udfff": 1},
    ],
    ids=["above_u64", "below_i64", "surrogate_value", "surrogate_key"],
)
def test_serialize_criteria_json_rejects_out_of_range_values(value: Any) -> None:
    """範囲外の整数と、単独のサロゲートを持つ文字列は拒否することを確かめる。"""
    with pytest.raises(ValueError):
        serialize_criteria_json(value)
