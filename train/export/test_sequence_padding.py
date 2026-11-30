"""系列長をそろえる定数と関数のテスト。"""

import pytest

from export.sequence_padding import (
    PADDING_TOKEN_ID,
    SEQUENCE_LENGTH_MULTIPLE,
    padded_sequence_length,
)


def test_padding_constants_have_expected_values() -> None:
    """倍数とトークン ID は、ランタイムの定義を写した 4 と 3 である。"""
    assert SEQUENCE_LENGTH_MULTIPLE == 4
    assert PADDING_TOKEN_ID == 3


@pytest.mark.parametrize(
    ("length", "expected"),
    [(0, 0), (1, 4), (3, 4), (4, 4), (5, 8), (509, 512), (512, 512), (8189, 8192)],
    ids=[
        "empty",
        "one",
        "below",
        "aligned",
        "above",
        "long",
        "long-aligned",
        "max",
    ],
)
def test_padded_sequence_length_rounds_up(length: int, expected: int) -> None:
    """系列長は、4 の倍数に切り上がる。"""
    assert padded_sequence_length(length) == expected


def test_padded_sequence_length_rejects_negative() -> None:
    """負の系列長は受け付けない。"""
    with pytest.raises(ValueError, match="系列長"):
        padded_sequence_length(-1)
