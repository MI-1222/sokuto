"""学習のコマンドのモジュールの、ログの設定と引数の受け取りのテスト。"""

import pytest

import main as main_entry
from testing.cli import (
    assert_import_leaves_root_logger_unconfigured,
    assert_main_configures_logging_and_reads_argv,
)
from training import run_sft

CLI_MODULES: tuple[str, ...] = (
    "training.run_sft",
    "training.run_hierarchical_sft",
    "training.run_rlcd",
)
"""確かめるコマンドのモジュール。"""

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
"""学習のコマンドが使うログの形式。"""

LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
"""学習のコマンドが使うログの時刻の書式。"""


@pytest.mark.parametrize("module", CLI_MODULES)
def test_cli_module_import_leaves_root_logger_unconfigured(
    module: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """読み込んだだけでは、ルートのロガーの設定を変えない。"""
    assert_import_leaves_root_logger_unconfigured(module, monkeypatch)


@pytest.mark.parametrize("module", CLI_MODULES)
def test_cli_main_configures_logging_and_reads_argv(
    module: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`main` は、引数を解析する前に、ログの出力を設定する。"""
    assert_main_configures_logging_and_reads_argv(
        module, LOG_FORMAT, LOG_DATE_FORMAT, monkeypatch, capsys
    )


def test_main_entry_delegates_to_run_sft_main(monkeypatch: pytest.MonkeyPatch) -> None:
    """`train/main.py` の `main` は、受け取った引数の列で `run_sft.main` を呼ぶ。"""
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(run_sft, "main", lambda *args: calls.append(args))

    main_entry.main(["--epochs", "1"])
    main_entry.main()

    assert calls == [(["--epochs", "1"],), (None,)]
