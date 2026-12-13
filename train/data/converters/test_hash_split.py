"""ID のハッシュによる振り分け (`data/converters/hash_split.py`) のテスト。"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from data.converters.base import BaseDatasetConverter
from data.converters.compliance_ja import ComplianceJAConverter
from data.converters.hash_split import keep_in_split
from data.converters.jbe_qa import JBEQAConverter
from data.converters.legal_rikai import LegalRikaiConverter

# CRC-32 を 100 で割った余り。検証の側は 20 未満である。
HELD_OUT_KEYS: dict[str, int] = {"gamma": 9, "doc_366": 19}
TRAIN_KEYS: dict[str, int] = {"doc_89": 20, "x": 23, "beta": 31, "y": 49}


@pytest.mark.parametrize("key", list(HELD_OUT_KEYS))
def test_keep_in_split_puts_buckets_below_20_on_held_out_side(key: str) -> None:
    """余りが 20 未満 (境界の 19 を含む) の ID は、validation と test に入り、train には入らない。"""
    assert keep_in_split(key, "validation") is True
    assert keep_in_split(key, "test") is True
    assert keep_in_split(key, "train") is False


@pytest.mark.parametrize("key", list(TRAIN_KEYS))
def test_keep_in_split_puts_buckets_from_20_on_train_side(key: str) -> None:
    """余りが 20 以上 (境界の 20 を含む) の ID は、train に入り、validation と test には入らない。"""
    assert keep_in_split(key, "train") is True
    assert keep_in_split(key, "validation") is False
    assert keep_in_split(key, "test") is False


def test_validation_and_test_share_the_held_out_side() -> None:
    """どの ID も、validation と test は同じ側になり、train とは重ならない。"""
    for index in range(200):
        key = f"doc_{index}"
        held_out = keep_in_split(key, "validation")
        assert keep_in_split(key, "test") is held_out
        assert keep_in_split(key, "train") is not held_out


def test_keep_in_split_holds_out_about_a_fifth() -> None:
    """多数の ID のうち、検証の側に入る割合はおよそ 20% である。"""
    keys = [f"doc_{index}" for index in range(5000)]
    held_out = sum(keep_in_split(key, "validation") for key in keys)

    assert held_out / len(keys) == pytest.approx(0.20, abs=0.02)


def test_keep_in_split_encodes_non_ascii_ids_as_utf8() -> None:
    """日本語を含む ID は UTF-8 で符号化する。

    `判例_013` の余りは、UTF-8 なら 0 (検証の側)、CP932 なら 32 (train) である。
    """
    assert keep_in_split("判例_013", "validation") is True
    assert keep_in_split("判例_013", "train") is False


def _jbe_qa(path: Path | None) -> BaseDatasetConverter:
    return JBEQAConverter(file_path=path)


def _compliance(path: Path | None) -> BaseDatasetConverter:
    return ComplianceJAConverter(file_path=path)


def _legal(path: Path | None) -> BaseDatasetConverter:
    return LegalRikaiConverter(file_path=path)


def _builtin_template(converter: BaseDatasetConverter) -> dict[str, Any]:
    """組み込みのデータの先頭のレコードを返す。"""
    if isinstance(converter, JBEQAConverter):
        return dict(converter._load_raw_records()[0])
    assert isinstance(converter, ComplianceJAConverter | LegalRikaiConverter)
    return dict(converter._load_documents()[0])


@pytest.mark.parametrize(
    ("make_converter", "id_field"),
    [(_jbe_qa, "case_id"), (_compliance, "doc_id"), (_legal, "doc_id")],
    ids=["jbe_qa", "compliance_ja", "legal_rikai"],
)
@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        (
            [*HELD_OUT_KEYS, *TRAIN_KEYS],
            {"train": set(TRAIN_KEYS), "validation": set(HELD_OUT_KEYS)},
        ),
        (
            ["gamma", "doc_366", "doc_89", "x", "beta"],
            {
                "train": {"gamma", "doc_366", "doc_89", "x", "beta"},
                "validation": {"gamma", "doc_366", "doc_89", "x", "beta"},
            },
        ),
    ],
    ids=["six_records_are_split", "five_records_go_to_both"],
)
def test_local_converters_split_records_by_id(
    make_converter: Callable[[Path | None], BaseDatasetConverter],
    id_field: str,
    keys: list[str],
    expected: dict[str, set[str]],
    tmp_path: Path,
) -> None:
    """ローカルのファイルの変換器は、6 件以上なら ID で振り分け、5 件以下なら全件を両方に入れる。"""
    template = _builtin_template(make_converter(None))
    path = tmp_path / "records.jsonl"
    path.write_text(
        "".join(
            json.dumps({**template, id_field: key}, ensure_ascii=False) + "\n"
            for key in keys
        ),
        encoding="utf-8",
    )
    converter = make_converter(path)

    for split, expected_keys in expected.items():
        state_ids = {
            sample.metadata["state_id"] for sample in converter.convert_split(split)
        }
        assert state_ids == expected_keys
