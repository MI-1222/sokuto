"""評価のコマンドのモジュールの、引数の受け取りのテスト。"""

import pytest

from testing.cli import assert_main_reads_argv

CLI_MODULES: tuple[str, ...] = (
    "eval.system.verify_system_criteria",
    "eval.system.verify_long_context_criteria",
)
"""確かめるコマンドのモジュール。"""


@pytest.mark.parametrize("module", CLI_MODULES)
def test_cli_main_reads_argv(module: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """`main` は、渡した引数の列を解析し、省略すると `sys.argv[1:]` を解析する。"""
    assert_main_reads_argv(module, monkeypatch)
