"""終了コードの決まり (`common/exit_codes.py`) のテスト。"""

from collections.abc import Callable
from typing import NoReturn

import pytest

from common.exit_codes import (
    EXIT_FAILURE,
    EXIT_USAGE,
    CommandExit,
    UsageError,
    exit_failure,
    exit_usage_error,
)


@pytest.mark.parametrize(
    ("raise_with", "code"),
    [(exit_usage_error, EXIT_USAGE), (exit_failure, EXIT_FAILURE)],
    ids=["usage", "failure"],
)
def test_exit_helpers_print_reason_and_raise_command_exit(
    capsys: pytest.CaptureFixture[str],
    raise_with: Callable[[str], NoReturn],
    code: int,
) -> None:
    """理由の文を標準エラーに書き、その文と終了コードを持つ `CommandExit` を送出する。"""
    with pytest.raises(CommandExit) as raised:
        raise_with("保存先が既に存在します。")

    assert raised.value.code == code
    assert str(raised.value) == "保存先が既に存在します。"
    assert capsys.readouterr().err == "エラー: 保存先が既に存在します。\n"


def test_command_exit_is_system_exit_and_usage_error_is_value_error() -> None:
    """`CommandExit` は `SystemExit` として、`UsageError` は `ValueError` として捕まえられる。"""
    assert issubclass(CommandExit, SystemExit)
    assert issubclass(UsageError, ValueError)
