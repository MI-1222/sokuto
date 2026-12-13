"""較正のコマンドのモジュールの、ログの設定と引数の受け取りのテスト。"""

import pytest

from testing.cli import (
    assert_import_leaves_root_logger_unconfigured,
    assert_main_configures_logging_and_reads_argv,
    assert_main_reads_argv,
)

LOGGING_CLI_MODULES: tuple[str, ...] = ("calibration.run_eval",)
"""ログの設定も確かめるコマンドのモジュール。"""

CLI_MODULES: tuple[str, ...] = (*LOGGING_CLI_MODULES, "calibration.eval_exit_criteria")
"""引数の受け取りを確かめるコマンドのモジュール。"""

LOG_FORMAT = "[%(asctime)s] %(levelname)s - %(name)s: %(message)s"
"""較正の評価のコマンドが使うログの形式。"""


@pytest.mark.parametrize("module", LOGGING_CLI_MODULES)
def test_cli_module_import_leaves_root_logger_unconfigured(
    module: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """読み込んだだけでは、ルートのロガーの設定を変えない。"""
    assert_import_leaves_root_logger_unconfigured(module, monkeypatch)


@pytest.mark.parametrize("module", LOGGING_CLI_MODULES)
def test_cli_main_configures_logging_and_reads_argv(
    module: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`main` は、引数を解析する前に、ログの出力を設定する。"""
    assert_main_configures_logging_and_reads_argv(
        module, LOG_FORMAT, None, monkeypatch, capsys
    )


@pytest.mark.parametrize("module", CLI_MODULES)
def test_cli_main_reads_argv(module: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """`main` は、渡した引数の列を解析し、省略すると `sys.argv[1:]` を解析する。"""
    assert_main_reads_argv(module, monkeypatch)
